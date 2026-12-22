"""Serving-side decoding: padded batches with a KV cache, and speculative decoding from MTP heads.

`generate_batch` runs variable-length prompts in one left-padded batch. Padded keys are masked
and every row uses its own positions, so a row's tokens equal `LLMModel.generate` on that row
alone. `generate_speculative` drafts with the model's own `mtp` heads and checks all drafts with
one target forward (Leviathan et al. 2023): the output distribution is the target's, whatever
the heads propose. Neither needs new parameters; both reject what they do not implement.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from minillm.models.model import LayerCache, LLMModel


def sync(device: torch.device) -> None:
    """Wait for queued kernels, so a wall-clock reading measures finished work."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def sampling_probs(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    """(..., V) logits -> probabilities, with `LLMModel.generate`'s temperature and top-k rule.

    temperature <= 0 is greedy: the one-hot argmax. Ties at the k-th logit stay in (as there).
    """
    if temperature <= 0.0:
        return F.one_hot(logits.argmax(dim=-1), logits.size(-1)).float()
    logits = logits.float() / max(temperature, 1e-5)
    if top_k is not None and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return F.softmax(logits, dim=-1)


def _draw(probs: torch.Tensor, generator: torch.Generator | None, greedy: bool) -> int:
    if greedy:
        return int(probs.argmax())
    return int(torch.multinomial(probs, 1, generator=generator))


def _generator(seed: int | None, device: torch.device) -> torch.Generator | None:
    return None if seed is None else torch.Generator(device=device).manual_seed(seed)


def _check_dense(model: LLMModel, what: str) -> None:
    cfg = model.config
    if cfg.attn_type != "dense":
        raise ValueError(f"{what} needs dense attention, got attn_type={cfg.attn_type!r}")
    if cfg.ngram_buckets:
        raise ValueError(f"{what} does not support n-gram embeddings (they hash neighbour ids)")
    if not cfg.causal:
        raise ValueError(f"{what} needs causal attention")


def _ids(tokens: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor([tokens], dtype=torch.long, device=device)


# --------------------------------------------------------------------------------------------
# Batched variable-length generation
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchStats:
    """Token and time accounting of one `generate_batch` call.

    prompt_tokens: real prompt tokens, pads excluded. prefill_columns: positions the prefill
    forward processed, pads included (batch x longest window). generated_tokens: tokens emitted
    across rows, an EOS included, pads never. first_step_tokens: those sampled from the prefill
    forward (one per row). decode_steps: forwards after the prefill; recomputes: those that
    re-ran the cropped windows from scratch (context rollover, like `LLMModel.generate`).
    ttft_seconds: start to the first sampled tokens on the host, device synced.
    total_seconds: start to the last token.
    """

    batch_size: int
    prompt_tokens: int
    prefill_columns: int
    generated_tokens: int
    first_step_tokens: int
    decode_steps: int
    recomputes: int
    ttft_seconds: float
    total_seconds: float

    @property
    def decode_tokens(self) -> int:
        return self.generated_tokens - self.first_step_tokens

    @property
    def decode_seconds(self) -> float:
        return self.total_seconds - self.ttft_seconds

    @property
    def decode_tokens_per_second(self) -> float | None:
        """Tokens emitted after the first step / time after the first step; None if none."""
        if self.decode_tokens <= 0 or self.decode_seconds <= 0:
            return None
        return self.decode_tokens / self.decode_seconds

    @property
    def prefill_tokens_per_second(self) -> float | None:
        """Real prompt tokens / time to first token (pads excluded from the numerator)."""
        return self.prompt_tokens / self.ttft_seconds if self.ttft_seconds > 0 else None


@dataclass(frozen=True)
class BatchResult:
    sequences: list[list[int]]  # prompt + generated, cut after the row's first EOS; no pads
    stats: BatchStats


def left_pad(
    windows: list[list[int] | None], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-align rows: ids (B, W), real-token mask (B, W) and per-row positions (B, W).

    A None window is an all-padding row. Pad positions are clamped to 0; they are masked anyway.
    """
    width = max(len(w) for w in windows if w)
    idx = torch.full((len(windows), width), pad_id, dtype=torch.long)
    mask = torch.zeros(len(windows), width, dtype=torch.bool)
    for r, w in enumerate(windows):
        if w:
            idx[r, width - len(w) :] = torch.tensor(w, dtype=torch.long)
            mask[r, width - len(w) :] = True
    pos = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
    return idx.to(device), mask.to(device), pos.to(device)


@torch.no_grad()
def generate_batch(
    model: LLMModel,
    prompts: list[list[int]],
    max_new_tokens: int,
    *,
    pad_id: int,
    eos_id: int | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int | None = None,
) -> BatchResult:
    """Generate for variable-length prompts in one left-padded batch with a KV cache.

    Each row equals `LLMModel.generate` on that prompt alone (greedy: the same tokens): padded
    keys are masked, positions count real tokens only, and a row stops after its first EOS
    (kept in the output) while the others go on. The output rows hold the original prompt and the
    generated tokens, never pads; `pad_id` is only filler (any valid id, masked wherever it sits).
    Once any live row outgrows `context_length` the whole batch recomputes its cropped windows
    every step, as `generate` does for a single sequence. Needs dense attention, no n-gram
    embedding (rows with csa/gdn/differential attention are rejected, not approximated).
    `seed` makes sampling reproducible. Rows are never regrouped by length.
    """
    _check_dense(model, "generate_batch")
    cfg = model.config
    if not prompts or any(not p for p in prompts):
        raise ValueError("prompts must be a non-empty list of non-empty token lists")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    ids = [t for p in prompts for t in p]
    if not 0 <= pad_id < cfg.vocab_size or min(ids) < 0 or max(ids) >= cfg.vocab_size:
        raise ValueError(f"token ids and pad_id must be in [0, vocab_size={cfg.vocab_size})")

    model.eval()
    device = next(model.parameters()).device
    ctx, b = cfg.context_length, len(prompts)
    rows = [list(p) for p in prompts]
    active = [True] * b
    generator = _generator(seed, device)
    cache: list[LayerCache] | None = None
    mask = torch.zeros(b, 0, dtype=torch.bool, device=device)
    generated = first_step = prefill_columns = decode_steps = recomputes = 0
    ttft = 0.0
    sync(device)
    start = time.perf_counter()

    for step in range(max_new_tokens):
        live = [r for r in range(b) if active[r]]
        rolled = any(len(rows[r]) > ctx for r in live)
        if rolled or cache is None:  # prefill, or crop-recompute exactly like `generate`
            windows = [rows[r][-ctx:] if active[r] else None for r in range(b)]
            idx, mask, pos = left_pad(windows, pad_id, device)
            cache = None if rolled else model.new_cache()
            logits = model(idx, cache=cache, attention_mask=mask, position_ids=pos)[0][:, -1]
            if step == 0:
                prefill_columns = idx.numel()
            else:
                recomputes += 1
        else:  # one new token per row; finished rows feed a masked pad
            new = [[rows[r][-1] if active[r] else pad_id] for r in range(b)]
            pos = torch.tensor([[len(rows[r]) - 1 if active[r] else 0] for r in range(b)])
            fresh = torch.tensor([[active[r]] for r in range(b)])
            mask = torch.cat((mask, fresh.to(device)), dim=1)
            logits = model(
                torch.tensor(new, device=device),
                cache=cache,
                attention_mask=mask,
                position_ids=pos.to(device),
            )[0][:, -1]
        if step > 0:
            decode_steps += 1

        if temperature <= 0.0:
            picked = logits.argmax(dim=-1)
        else:
            probs = sampling_probs(logits, temperature, top_k)
            picked = torch.multinomial(probs, 1, generator=generator)[:, 0]
        for r, token in zip(live, picked[live].tolist(), strict=True):  # tolist syncs the device
            rows[r].append(token)
            generated += 1
            if eos_id is not None and token == eos_id:
                active[r] = False
        if step == 0:
            sync(device)
            ttft, first_step = time.perf_counter() - start, len(live)
        if not any(active):
            break

    sync(device)
    total = time.perf_counter() - start
    stats = BatchStats(
        batch_size=b,
        prompt_tokens=sum(len(p) for p in prompts),
        prefill_columns=prefill_columns,
        generated_tokens=generated,
        first_step_tokens=first_step,
        decode_steps=decode_steps,
        recomputes=recomputes,
        ttft_seconds=ttft,
        total_seconds=total if max_new_tokens else 0.0,
    )
    return BatchResult(rows, stats)


# --------------------------------------------------------------------------------------------
# Speculative decoding from the model's own MTP heads
# --------------------------------------------------------------------------------------------


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised max(p - q, 0) and its mass, the probability that a draft ~ q is rejected."""
    residual = (p - q).clamp_min(0.0)
    mass = residual.sum()
    return (residual / mass if mass > 0 else residual), mass


def verify_draft(
    p: torch.Tensor,
    q: torch.Tensor,
    token: int,
    generator: torch.Generator | None = None,
    greedy: bool = False,
) -> tuple[bool, int]:
    """Speculative sampling step for one draft `token` ~ q against the target p (1-D, same V).

    Accept with probability min(1, p/q); on rejection draw from normalised max(p - q, 0).
    The returned token is then distributed exactly as p. Returns (accepted, token).
    """
    p_y, q_y = float(p[token]), float(q[token])
    if q_y <= 0.0:
        raise ValueError("a draft token must have positive draft probability")
    if p_y >= q_y:
        return True, token
    if p_y > 0.0 and not greedy:
        u = float(torch.rand((), generator=generator, device=p.device))
        if u < p_y / q_y:
            return True, token
    residual, mass = residual_distribution(p, q)
    if float(mass) <= 0.0:
        # p <= q everywhere forces p == q, so the rejection probability is exactly 0: reaching
        # here is rounding noise, and the draft (distributed as p) is the right output.
        return True, token
    return False, _draw(residual, generator, greedy)


@dataclass(frozen=True)
class SpeculativeStats:
    """Accounting of one `generate_speculative` call.

    The first token and every correction/bonus token are sampled from the target: they are in
    `target_tokens`, never in `accepted`, so `generated_tokens == accepted + target_tokens`.
    drafted: tokens the MTP heads proposed; accepted: proposals kept; rejected: proposals the
    target replaced (proposals after the first rejection of a round are dropped unjudged).
    target_forwards: every target call (prefill, one per verified block, one per plain step).
    draft_forwards: MTP-module calls, catch-up included. plain_steps: steps where no draft fit
    (last token, or the context is full), done as ordinary target steps.
    """

    generated_tokens: int
    target_forwards: int
    verify_forwards: int
    plain_steps: int
    draft_forwards: int
    drafted: int
    accepted: int
    rejected: int
    target_tokens: int
    ttft_seconds: float
    total_seconds: float

    @property
    def acceptance_rate(self) -> float | None:
        """accepted / drafted; None when nothing was drafted."""
        return self.accepted / self.drafted if self.drafted else None

    @property
    def judged_acceptance_rate(self) -> float | None:
        """accepted / (accepted + rejected): per-judged-draft accept probability."""
        judged = self.accepted + self.rejected
        return self.accepted / judged if judged else None

    @property
    def tokens_per_target_forward(self) -> float:
        return self.generated_tokens / self.target_forwards if self.target_forwards else 0.0

    @property
    def tokens_per_second(self) -> float | None:
        return self.generated_tokens / self.total_seconds if self.total_seconds > 0 else None


@dataclass(frozen=True)
class SpeculativeResult:
    sequence: list[int]  # prompt + generated, cut after the first EOS
    stats: SpeculativeStats


@dataclass
class _Run:
    model: LLMModel
    depth: int
    temperature: float
    top_k: int | None
    generator: torch.Generator | None
    eos_id: int | None
    tokens: list[int]  # committed; the last one is not yet in the target cache
    cache: list[LayerCache]  # target K/V of tokens[:-1]
    mtp_cache: list[LayerCache]  # per head: its block's K/V of the committed positions
    # pending[d]: outputs of depth d (0 = target hidden) not yet read by head d + 1. Rows are
    # consecutive positions starting at the length of head d + 1's cache.
    pending: list[torch.Tensor | None]
    device: torch.device
    n_prompt: int
    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(
            (
                "target_forwards",
                "verify_forwards",
                "plain_steps",
                "draft_forwards",
                "drafted",
                "accepted",
                "rejected",
                "target_tokens",
            ),
            0,
        )
    )

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0

    def probs(self, logits: torch.Tensor) -> torch.Tensor:
        return sampling_probs(logits, self.temperature, self.top_k)

    def emit(self, token: int, kind: str) -> bool:
        """Commit one token; True once the sequence is finished (EOS)."""
        self.tokens.append(token)
        self.counts[kind] += 1
        return self.eos_id is not None and token == self.eos_id

    def target_hidden(self) -> torch.Tensor:
        """Target hidden states of the newest tokens, with `LLMModel.generate`'s step rule."""
        ctx = self.model.config.context_length
        self.counts["target_forwards"] += 1
        if len(self.tokens) > ctx:  # window slides: crop and recompute, no cache
            return self.model.hidden_states(_ids(self.tokens[-ctx:], self.device))
        feed = self.tokens[-1:] if self.cache[0] else self.tokens
        return self.model.hidden_states(_ids(feed, self.device), self.cache)


def _cache_len(layer: LayerCache) -> int:
    return int(layer["k"].size(2)) if layer else 0


def _trim(layers: list[LayerCache], n: int) -> None:
    """Drop cached positions >= n from dense caches (rejected draft tokens)."""
    for layer in layers:
        if layer:
            layer["k"], layer["v"] = layer["k"][:, :, :n], layer["v"][:, :, :n]


def _catch_up(run: _Run) -> None:
    """Advance every head's cache over the committed tokens.

    Head d at position j reads the depth d-1 output at j and the embedding of token j + d (as in
    `LLMModel._aux_losses`), so after tokens[:n + 1] it holds positions 0 .. n - d: the positions
    whose token j + d is committed. Each head's block sees exactly the causal prefix it saw in
    training; depth d reads depth d-1's outputs, so heads run in order.
    """
    model, tokens = run.model, run.tokens
    n = len(tokens) - 1
    for d in range(1, run.depth + 1):
        have, want = _cache_len(run.mtp_cache[d - 1]), max(0, n - d + 1)
        if want > have:
            rows = run.pending[d - 1]
            assert rows is not None and rows.size(1) >= want - have
            emb = model.wte(_ids(tokens[have + d : want + d], run.device))
            out = model.mtp[d - 1](rows[:, : want - have], emb, run.mtp_cache[d - 1])
            run.counts["draft_forwards"] += 1
            run.pending[d - 1] = rows[:, want - have :]
            prev = run.pending[d]
            run.pending[d] = out if prev is None else torch.cat((prev, out), dim=1)
    last = run.pending[run.depth]
    if last is not None:  # None while the history is too short for the deepest head
        run.pending[run.depth] = last[:, -1:]  # nobody reads deeper rows: keep the tip only


def _draft(run: _Run, k: int) -> tuple[list[int], list[torch.Tensor]]:
    """Propose k tokens with heads 1..k: (tokens, the draft probabilities each was drawn from).

    Head 1 reads the committed output at the newest position. Head d > 1 also reads the d - 1
    uncommitted positions n - d + 2 .. n, built from the earlier proposals; their K/V is dropped
    again afterwards, so the head caches only ever hold committed positions between rounds.
    """
    model = run.model
    drafts: list[int] = []
    probs: list[torch.Tensor] = []
    lengths = [_cache_len(c) for c in run.mtp_cache]
    tentative: torch.Tensor | None = None
    for d in range(1, k + 1):
        if d == 1:
            tip = run.pending[1]
            assert tip is not None
        else:
            lag = run.pending[d - 1]
            assert lag is not None
            rows = lag if tentative is None else torch.cat((lag, tentative), dim=1)
            emb = model.wte(_ids(drafts, run.device))
            tentative = model.mtp[d - 1](rows, emb, run.mtp_cache[d - 1])
            run.counts["draft_forwards"] += 1
            tip = tentative[:, -1:]
        q = run.probs(model.output_logits(model.ln_f(tip))[0, -1])
        probs.append(q)
        drafts.append(_draw(q, run.generator, run.greedy))
    for cache, length in zip(run.mtp_cache, lengths, strict=True):
        _trim([cache], length)
    return drafts, probs


def _speculate(run: _Run, k: int) -> bool:
    """One round: draft k, verify them with one target forward, commit accepted + 1 target token."""
    model, c = run.model, run.counts
    n = len(run.tokens) - 1
    _catch_up(run)
    drafts, qs = _draft(run, k)
    c["drafted"] += k

    h = model.hidden_states(_ids([run.tokens[-1], *drafts], run.device), run.cache)
    c["target_forwards"] += 1
    c["verify_forwards"] += 1
    ps = run.probs(model.output_logits(h)[0])  # row i: distribution after the i-th chunk token

    emitted: list[tuple[int, str]] = []
    for i, y in enumerate(drafts):
        ok, token = verify_draft(ps[i], qs[i], y, run.generator, run.greedy)
        emitted.append((token, "accepted" if ok else "rejected"))
        if not ok:
            break
    else:  # every draft kept: the last row gives one more target token
        emitted.append((_draw(ps[k], run.generator, run.greedy), "target_tokens"))
    done = False
    for token, kind in emitted:
        done = run.emit(token, kind)
        if kind == "rejected":
            c["target_tokens"] += 1  # the correction is a target-distribution sample
        if done:
            return True
    # Committed: x_n and the accepted drafts. The final token stays pending, outside the cache.
    kept = len(emitted)
    _trim(run.cache, n + kept)
    run.pending[0] = h[:, :kept]
    return False


def _plain(run: _Run) -> bool:
    """One ordinary target step (no draft fits): the same rule as `LLMModel.generate`."""
    run.counts["plain_steps"] += 1
    h = run.target_hidden()
    logits = run.model.output_logits(h[0, -1])
    return run.emit(_draw(run.probs(logits), run.generator, run.greedy), "target_tokens")


@torch.no_grad()
def generate_speculative(
    model: LLMModel,
    prompt: list[int],
    max_new_tokens: int,
    *,
    eos_id: int | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int | None = None,
    depth: int | None = None,
) -> SpeculativeResult:
    """Speculative decoding of one prompt, drafting with the model's trained `mtp` heads.

    Per round the first drafted token comes from head 1 on the newest committed token, head d
    from head d-1's output and the draft before it (up to `depth` heads, default all). The target
    checks all drafts with ONE forward over [newest token, drafts]; draft i is accepted with
    probability min(1, p/q), the first rejection resamples from normalised max(p - q, 0), and
    when all are accepted one more token is drawn from the target's last row. Target and draft
    use the same temperature/top-k, so tokens are distributed exactly as `generate`'s; with
    temperature <= 0 they are identical to its greedy tokens, context rollover included.
    Rejected target positions are trimmed from the dense K/V caches.

    Limits: a single prompt (rows would accept different lengths, which needs ragged caches);
    dense attention, no n-gram embedding; a model with `mtp_depth > 0`. Once the context is full
    (the window slides) or one token is left, steps are ordinary target steps (`plain_steps`).
    Heads are drafted only up to what the history allows (head d needs d - 1 earlier positions).
    """
    _check_dense(model, "generate_speculative")
    heads = len(model.mtp)
    if heads == 0:
        raise ValueError("generate_speculative needs a model trained with mtp_depth > 0")
    used = heads if depth is None else depth
    if not 1 <= used <= heads:
        raise ValueError(f"depth must be in [1, {heads}], got {depth}")
    cfg = model.config
    if not prompt or min(prompt) < 0 or max(prompt) >= cfg.vocab_size:
        raise ValueError("prompt must be a non-empty list of ids in [0, vocab_size)")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")

    model.eval()
    device = next(model.parameters()).device
    run = _Run(
        model=model,
        depth=used,
        temperature=temperature,
        top_k=top_k,
        generator=_generator(seed, device),
        eos_id=eos_id,
        tokens=list(prompt),
        cache=model.new_cache(),
        mtp_cache=[{} for _ in range(used)],
        pending=[None] * (used + 1),
        device=device,
        n_prompt=len(prompt),
    )
    ctx = cfg.context_length
    ttft = 0.0
    sync(device)
    start = time.perf_counter()
    done = max_new_tokens == 0
    if not done:  # the first token has nothing to be drafted from: the target samples it
        h = run.target_hidden()
        run.pending[0] = h
        logits = model.output_logits(h[0, -1])
        done = run.emit(_draw(run.probs(logits), run.generator, run.greedy), "target_tokens")
        sync(device)
        ttft = time.perf_counter() - start
    while not done and len(run.tokens) - run.n_prompt < max_new_tokens:
        left = max_new_tokens - (len(run.tokens) - run.n_prompt)
        n = len(run.tokens) - 1
        # k <= left - 1 keeps the round inside the budget; n + 1 is the history head d needs;
        # ctx - n - 1 keeps the verify chunk (n + 1 + k tokens) inside the context, where
        # block verification equals the one-token steps of `generate`. All three only shrink.
        k = min(run.depth, n + 1, left - 1, ctx - n - 1)
        done = _speculate(run, k) if k >= 1 else _plain(run)
    sync(device)
    total = time.perf_counter() - start

    stats = SpeculativeStats(
        generated_tokens=len(run.tokens) - run.n_prompt,
        ttft_seconds=ttft,
        total_seconds=total,
        **run.counts,
    )
    return SpeculativeResult(run.tokens, stats)


# --------------------------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchRow:
    """Median over repeats of `generate_batch` at one batch size (see `BatchStats`).

    Prompt rates count real prompt tokens only; pads are reported separately as
    `padded_prompt_tokens` (prefill positions processed). `end_to_end_tokens_per_second` is
    (real prompt + generated tokens) / total time.
    """

    batch_size: int
    prompt_tokens: int
    padded_prompt_tokens: int
    generated_tokens: int
    ttft_seconds: float
    total_seconds: float
    prefill_tokens_per_second: float | None
    decode_tokens_per_second: float | None
    end_to_end_tokens_per_second: float


def _median(values: list[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return statistics.median(kept) if kept else None


def benchmark_batches(
    model: LLMModel,
    prompts: list[list[int]],
    *,
    max_new_tokens: int,
    pad_id: int,
    batch_sizes: tuple[int, ...] = (1, 8, 32),
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
    warmup: int = 1,
    repeats: int = 3,
) -> list[BenchRow]:
    """Time `generate_batch` at each batch size; row i of a batch is `prompts[i % len(prompts)]`.

    No EOS, so every row generates exactly `max_new_tokens`. Wall time is synced on CUDA/MPS.
    `warmup` untimed calls (2 new tokens) precede each size.
    """
    if repeats < 1 or not prompts:
        raise ValueError("need repeats >= 1 and at least one prompt")
    rows = []
    for size in batch_sizes:
        batch = [prompts[i % len(prompts)] for i in range(size)]
        for _ in range(warmup):
            generate_batch(model, batch, 2, pad_id=pad_id, temperature=temperature, seed=seed)
        runs = [
            generate_batch(
                model,
                batch,
                max_new_tokens,
                pad_id=pad_id,
                temperature=temperature,
                top_k=top_k,
                seed=seed,
            ).stats
            for _ in range(repeats)
        ]
        first = runs[0]
        total = statistics.median(s.total_seconds for s in runs)
        rows.append(
            BenchRow(
                batch_size=size,
                prompt_tokens=first.prompt_tokens,
                padded_prompt_tokens=first.prefill_columns,
                generated_tokens=first.generated_tokens,
                ttft_seconds=statistics.median(s.ttft_seconds for s in runs),
                total_seconds=total,
                prefill_tokens_per_second=_median([s.prefill_tokens_per_second for s in runs]),
                decode_tokens_per_second=_median([s.decode_tokens_per_second for s in runs]),
                end_to_end_tokens_per_second=(first.prompt_tokens + first.generated_tokens) / total
                if total > 0
                else 0.0,
            )
        )
    return rows


@dataclass(frozen=True)
class SpeculativeBenchmark:
    """Plain `generate` vs `generate_speculative` for one prompt and one generated-token budget.

    Both generate exactly `generated_tokens` (no EOS); seconds are medians of synced wall time
    including every draft, catch-up and verify forward. `plain_over_speculative` is their
    measured ratio (> 1: speculative was faster); nothing is assumed. `tokens_match` compares the
    last plain and speculative sequences and is only meaningful at temperature <= 0.
    """

    generated_tokens: int
    plain_seconds: float
    speculative_seconds: float
    plain_over_speculative: float
    tokens_match: bool
    stats: SpeculativeStats  # of the last speculative run


def benchmark_speculative(
    model: LLMModel,
    prompt: list[int],
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
    depth: int | None = None,
    repeats: int = 3,
) -> SpeculativeBenchmark:
    if repeats < 1 or max_new_tokens < 1:
        raise ValueError("need repeats >= 1 and max_new_tokens >= 1")
    device = next(model.parameters()).device
    idx = _ids(prompt, device)

    def run_plain() -> tuple[float, list[int]]:
        torch.manual_seed(seed)
        sync(device)
        t0 = time.perf_counter()
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
        sync(device)
        return time.perf_counter() - t0, out[0].tolist()

    def run_spec() -> SpeculativeResult:
        return generate_speculative(
            model,
            prompt,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
            depth=depth,
        )

    run_plain(), run_spec()  # warm-up
    plain = [run_plain() for _ in range(repeats)]
    spec = [run_spec() for _ in range(repeats)]
    plain_s = statistics.median(t for t, _ in plain)
    spec_s = statistics.median(r.stats.total_seconds for r in spec)
    return SpeculativeBenchmark(
        generated_tokens=spec[-1].stats.generated_tokens,
        plain_seconds=plain_s,
        speculative_seconds=spec_s,
        plain_over_speculative=plain_s / spec_s if spec_s > 0 else float("inf"),
        tokens_match=plain[-1][1] == spec[-1].sequence,
        stats=spec[-1].stats,
    )
