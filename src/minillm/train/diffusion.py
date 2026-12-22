"""Masked diffusion language model (MDLM / LLaDA style) on top of a bidirectional `LLMModel`.

Training. A masking rate t is drawn per sequence, every token is replaced by `mask_id`
independently with probability t, and the model predicts the original token at each masked
position (same position, no next-token shift). The loss is the negative evidence lower bound of
the linear schedule alpha_t = 1 - t (Sahoo et al., MDLM, arXiv 2406.07524; LLaDA, arXiv
2502.09992, eq. 3):

    L = E_t E_{x_t} [ (1 / t) * sum_{i masked} -log p(x_0^i | x_t) ] / L_seq,   t ~ U(t_min, 1)

The 1/t is the MDLM weight -alpha'_t / (1 - alpha_t); it makes the Bernoulli mask an unbiased
estimator of the per-token cross-entropy at masking rate t. Quadrature approximation: the
integral over t in (0, 1) is replaced by U(t_min, 1) with t_min = 1e-3, because the weighted
estimator's variance diverges at t -> 0. The truncated part of the integral is bounded by
t_min times the largest per-token loss, and we do not rescale by (1 - t_min). The value is a
bound on negative log-likelihood in nats per token, not an exact likelihood.

The model must be built with `causal=False` (bidirectional attention). Only the masked
cross-entropy is optimised: auxiliary terms (MTP, MoE balance) are not added.

Sampling. Start from all-mask, run `steps` full bidirectional passes (no KV cache), and each
pass reveal a fixed share of the still-masked positions chosen at random, sampling each from
its model distribution with `mask_id` excluded, so no mask token survives. `steps < length`
trades quality for fewer passes.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from minillm.data.bpe import BPETokenizer
from minillm.train.train import configure_optimizers, get_device, get_lr_multiplier, save_checkpoint

if TYPE_CHECKING:
    from minillm.models.model import LLMModel

T_MIN = 1e-3


def _check(model: nn.Module, mask_id: int) -> Any:
    config: Any = model.config
    if getattr(config, "causal", True):
        raise ValueError("diffusion needs a bidirectional model: build it with causal=False")
    if not 0 <= mask_id < config.vocab_size:
        raise ValueError(f"mask_id {mask_id} is outside the vocabulary of {config.vocab_size}")
    return config


def masked_loss(
    model: nn.Module,
    clean_ids: torch.Tensor,
    mask_id: int,
    t: float | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Differentiable NELBO estimate for `clean_ids` (B, L), nats per token.

    `t` is the masking rate: a float, a (B,) tensor, or None to draw one per sequence from
    U(T_MIN, 1). Masks are independent Bernoulli(t) per token; nothing is forced, so a draw may
    mask nothing, and the loss is then exactly zero but still attached to the logits (zero
    gradient, no NaN). `generator` (on the same device as `clean_ids`) fixes t and the masks.
    """
    _check(model, mask_id)
    if (clean_ids == mask_id).any():
        raise ValueError("clean_ids already contain mask_id")
    b, length = clean_ids.shape
    device = clean_ids.device
    if t is None:
        t = T_MIN + (1.0 - T_MIN) * torch.rand(b, generator=generator, device=device)
    rate = torch.as_tensor(t, dtype=torch.float32, device=device).expand(b)
    if bool((rate <= 0).any() or (rate > 1).any()):
        raise ValueError("masking rate t must be in (0, 1]")
    masked = torch.rand(b, length, generator=generator, device=device) < rate[:, None]
    noisy = torch.where(masked, torch.full_like(clean_ids, mask_id), clean_ids)
    logits, _ = model(noisy)
    ce = F.cross_entropy(logits.float().flatten(0, 1), clean_ids.flatten(), reduction="none")
    weighted = ce.view(b, length) * masked / rate[:, None]
    return weighted.sum() / (b * length)


@torch.no_grad()
def sample_diffusion(
    model: nn.Module,
    length: int,
    mask_id: int,
    steps: int,
    batch_size: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    prefix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate `batch_size` sequences of exactly `length` tokens, none equal to `mask_id`.

    `prefix` (P,) or (batch_size, P) tokens are clean conditioning: they fill the first P
    positions, are visible to every pass and are never resampled. The remaining positions are
    revealed over `steps` passes, `n * (steps - 1 - s) // steps` still masked after pass s, so
    the last pass finishes (a pass that reveals nothing is skipped). Randomness (reveal order
    and tokens) comes from one generator seeded with `seed`; `temperature <= 0` is greedy.
    """
    config = _check(model, mask_id)
    if steps < 1 or not 1 <= length <= config.context_length:
        raise ValueError(f"need steps >= 1 and 1 <= length <= {config.context_length}")
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.full((batch_size, length), mask_id, dtype=torch.long, device=device)
    if prefix is not None:
        prefix = prefix.to(device=device, dtype=torch.long).reshape(-1, prefix.size(-1))
        if prefix.size(-1) > length or bool((prefix == mask_id).any()):
            raise ValueError("prefix must be shorter than length and free of mask_id")
        x[:, : prefix.size(-1)] = prefix
    n = int((x[0] == mask_id).sum())
    remaining = n
    was_training = model.training
    model.eval()
    try:
        for s in range(steps):
            target = n * (steps - 1 - s) // steps
            k = remaining - target
            if k == 0:
                continue
            logits, _ = model(x)
            # random reveal order among masked positions; revealed ones score -1 and never win
            score = torch.rand(x.shape, generator=gen, device=device).masked_fill(x != mask_id, -1)
            pos = score.topk(k, dim=1).indices  # (B, k)
            vocab = logits.size(-1)
            picked = logits.gather(1, pos.unsqueeze(-1).expand(-1, -1, vocab)).float()
            picked[..., mask_id] = float("-inf")
            if temperature > 0:
                probs = F.softmax(picked / temperature, dim=-1).view(-1, vocab)
                tokens = torch.multinomial(probs, 1, generator=gen).view(batch_size, k)
            else:
                tokens = picked.argmax(dim=-1)
            x.scatter_(1, pos, tokens)
            remaining = target
    finally:
        model.train(was_training)
    return x


@torch.no_grad()
def score_text_bound(
    model: nn.Module,
    tokenizer: BPETokenizer,
    text: str,
    context_length: int,
    batch_size: int,
    device: torch.device,
    mask_id: int,
    draws: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Upper bound on the bits per UTF-8 byte of `text` from the masked-diffusion NELBO.

    Tokens, bytes and windows are those of `leaderboard.score_text` (every text token once, in
    non-overlapping windows of at most `context_length`, a shorter last window), so the byte
    denominator is identical. Differences, none of which can be removed: the bound is not the
    likelihood (`bpb` is at least the true bits per byte of the same model's implied
    distribution, by an unknown slack); the autoregressive score conditions the first token of
    every window on EOS, the bound has no start token; and the bound is a Monte Carlo estimate.
    The estimate of the integral over t in (0, 1] uses `draws` stratified masking rates per
    window, (k + u) / draws with u uniform, so it is unbiased; its noise shrinks with `draws`
    and with the number of windows, and repeating with another `seed` measures it.
    """
    if not text or context_length < 1 or batch_size < 1 or draws < 1:
        raise ValueError("nonempty text, positive context length, batch size and draws required")
    _check(model, mask_id)
    raw = text.encode("utf-8")
    ids = tokenizer.encode(text)
    gen = torch.Generator(device=device).manual_seed(seed)
    total = 0.0
    was_training = model.training
    model.eval()
    try:
        windows = [ids[i : i + context_length] for i in range(0, len(ids), context_length)]
        for n in sorted({len(w) for w in windows}):  # equal-length windows share a batch
            same = [w for w in windows if len(w) == n]
            for i in range(0, len(same), batch_size):
                x = torch.tensor(same[i : i + batch_size], device=device)
                for k in range(draws):
                    u = torch.rand(x.size(0), generator=gen, device=device)
                    t = ((k + u) / draws).clamp(min=1e-6)
                    masked = torch.rand(x.shape, generator=gen, device=device) < t[:, None]
                    logits, _ = model(torch.where(masked, torch.full_like(x, mask_id), x))
                    ce = F.cross_entropy(logits.float().transpose(1, 2), x, reduction="none")
                    total += float((ce * masked / t[:, None]).sum()) / draws
    finally:
        model.train(was_training)
    return {
        "bpb": total / (math.log(2) * len(raw)),
        "nll": total,
        "tokens": len(ids),
        "bytes": len(raw),
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "context_length": context_length,
        "boundary": "mdlm-nelbo-v1",
        "draws": draws,
        "seed": seed,
    }


@torch.no_grad()
def diffusion_val_loss(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    mask_id: int,
    device: torch.device,
    max_batches: int = 20,
    seed: int = 1,
) -> float:
    """Mean `masked_loss` over the first batches with a fixed seed: same t and masks every call."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    total, count = 0.0, 0
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        total += float(masked_loss(model, x.to(device), mask_id, generator=gen))
        count += 1
    model.train(was_training)
    return total / max(count, 1)


def train_diffusion(
    model: LLMModel,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    mask_id: int,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    max_steps: int = 1000,
    warmup_steps: int = 100,
    learning_rate: float = 6e-4,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_interval: int = 100,
    eval_batches: int = 20,
    checkpoint_dir: str | Path = "runs/minillm-diffusion",
    device: torch.device | None = None,
    bf16: bool = False,
    optim: str = "adamw",
    min_lr_ratio: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Masked-diffusion pretraining; `train_loader` yields (x, y) windows and only `x` is used.

    Same schedule, optimizers and result keys as `minillm.train.train.train` (one micro-batch per
    step), with mask draws from a generator seeded by `seed`, so a run is reproducible. Without
    `val_loader` the final model is saved; with it, the best fixed-seed validation loss (a
    bound in nats per token) is. The checkpoint holds the model config (`causal=False`), the
    weights and `objective="masked_diffusion"`, `mask_id`: `load_model` rebuilds it as is.
    """
    _check(model, mask_id)
    device = device or get_device()
    model.to(device)
    model.train()
    optimizer = configure_optimizers(
        model, weight_decay=weight_decay, learning_rate=learning_rate, optim=optim
    )
    ckpt_path = Path(checkpoint_dir) / "ckpt.pt"
    extra: dict[str, Any] = {"objective": "masked_diffusion", "mask_id": mask_id}
    gen = torch.Generator(device=device).manual_seed(seed)
    initial_val = (
        diffusion_val_loss(model, val_loader, mask_id, device, eval_batches)
        if val_loader is not None
        else None
    )
    history: list[dict[str, float]] = []
    best, saved = float("inf"), False
    data_iter = iter(train_loader)
    for step in range(max_steps):
        lr = learning_rate * get_lr_multiplier(step, warmup_steps, max_steps, min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        try:
            x, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, _ = next(data_iter)
        amp: AbstractContextManager[Any] = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
        )
        optimizer.zero_grad(set_to_none=True)
        with amp:
            loss = masked_loss(model, x.to(device), mask_id, generator=gen)
        loss.backward()  # type: ignore[no-untyped-call]
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        if step % eval_interval == 0 or step == max_steps - 1:
            val = (
                diffusion_val_loss(model, val_loader, mask_id, device, eval_batches)
                if val_loader is not None
                else loss.item()
            )
            history.append(
                {"step": float(step), "train_loss": loss.item(), "val_loss": val, "lr": lr}
            )
            if val_loader is not None and val < best:
                best, saved = val, True
                save_checkpoint(ckpt_path, model, optimizer, step, val, extra)
    if not saved:  # no val_loader, or val never improved on inf (NaN): keep the final model
        best = history[-1]["val_loss"] if history else float("nan")
        save_checkpoint(ckpt_path, model, optimizer, max_steps - 1, best, extra)
    return {
        "history": history,
        "initial_val_loss": initial_val,
        "final_val_loss": best,
        "checkpoint_path": str(ckpt_path),
    }
