"""Padded batch generation and MTP speculative decoding (src/minillm/inference.py)."""

from typing import Any

import pytest
import torch

from minillm.models.model import LLMConfig, LLMModel
from minillm.serving.inference import (
    benchmark_batches,
    benchmark_speculative,
    generate_batch,
    generate_speculative,
    residual_distribution,
    sampling_probs,
    sync,
    verify_draft,
)

BASE: dict[str, Any] = dict(
    vocab_size=32, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64
)
MODERN: dict[str, Any] = dict(
    pos_encoding="rope", norm="rmsnorm", mlp_type="swiglu", num_kv_heads=2, bias=False
)
VARIANTS: dict[str, dict[str, Any]] = {
    "gpt2": {},
    "rope": dict(pos_encoding="rope"),
    "modern-gqa": MODERN,
    "sdpa": dict(use_sdpa=True),
    "hc-gated": dict(hc_streams=2, residual_type="gated"),
    "attnres": dict(residual_type="attnres"),
    "loop": dict(loop_count=2),
    "moe": dict(n_experts=4, moe_top_k=2),
}
PROMPTS = [[3, 5, 1], [7], [2, 4, 6, 8, 9, 10, 11], [0, 1, 0, 1, 2]]  # id 0 is also the pad id


def model_for(extra: dict[str, Any], seed: int = 0, **base: Any) -> LLMModel:
    """Small model with sharpened weights, so greedy argmaxes are not decided by float noise."""
    torch.manual_seed(seed)
    model = LLMModel(LLMConfig(**{**BASE, **base, **extra})).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.mul_(6.0)
    return model


def reference(model: LLMModel, prompt: list[int], n: int, eos: int | None = None) -> list[int]:
    out = model.generate(torch.tensor([prompt]), n, temperature=0.0, eos_token_id=eos)
    return [int(t) for t in out[0]]


# ---------------------------------------------------------------------------- forward masks


@pytest.mark.parametrize("extra", VARIANTS.values(), ids=VARIANTS.keys())
def test_left_padding_masks_keys_and_shifts_positions(extra: dict[str, Any]) -> None:
    model = model_for(extra)
    row = torch.tensor([[3, 5, 1, 9]])
    mask = torch.tensor([[False, False, True, True, True, True]])
    pos = torch.tensor([[0, 0, 0, 1, 2, 3]])
    want = model(row)[0]
    for pad in (0, 17, 31):
        idx = torch.cat((torch.full((1, 2), pad), row), dim=1)
        logits = model(idx, attention_mask=mask, position_ids=pos)[0]
        torch.testing.assert_close(logits[:, 2:], want, atol=1e-5, rtol=1e-4)
        assert torch.isfinite(logits).all()  # a fully masked pad query still attends to itself


@pytest.mark.parametrize("extra", [{}, MODERN], ids=["gpt2", "modern-gqa"])
def test_all_true_mask_and_default_positions_match_the_unpadded_path(
    extra: dict[str, Any],
) -> None:
    model = model_for(extra)
    idx = torch.randint(0, 32, (3, 9))
    want = model(idx)[0]
    mask = torch.ones(3, 9, dtype=torch.bool)
    pos = torch.arange(9).expand(3, 9)
    torch.testing.assert_close(model(idx, attention_mask=mask)[0], want, atol=1e-5, rtol=1e-4)
    got = model(idx, attention_mask=mask, position_ids=pos)[0]
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("extra", [{}, dict(pos_encoding="rope")], ids=["learned", "rope"])
def test_position_ids_change_the_output(extra: dict[str, Any]) -> None:
    model = model_for(extra)
    idx = torch.randint(0, 32, (1, 6))
    # a uniform shift is invisible to rope (relative angles), so leave gaps in the positions
    gapped = model(idx, position_ids=torch.tensor([[0, 1, 2, 5, 6, 7]]))[0]
    assert not torch.allclose(model(idx)[0], gapped, atol=1e-4)


def test_mask_shape_and_dtype_are_checked() -> None:
    model = model_for({})
    idx = torch.randint(0, 32, (2, 4))
    with pytest.raises(ValueError, match="attention_mask"):
        model(idx, attention_mask=torch.ones(2, 5, dtype=torch.bool))
    with pytest.raises(ValueError, match="attention_mask"):
        model(idx, attention_mask=torch.ones(2, 4))  # not bool
    with pytest.raises(ValueError, match="position_ids"):
        model(idx, position_ids=torch.zeros(2, 3, dtype=torch.long))


UNSUPPORTED = {
    "csa": dict(attn_type="csa"),
    "gdn": dict(attn_type="gdn"),
    "differential": dict(attn_type="differential"),
    "ngram": dict(ngram_buckets=32),
}


@pytest.mark.parametrize("extra", UNSUPPORTED.values(), ids=UNSUPPORTED.keys())
def test_unsupported_models_reject_padding_instead_of_approximating(extra: dict[str, Any]) -> None:
    model = model_for(extra)
    idx = torch.randint(0, 32, (2, 4))
    with pytest.raises(ValueError):
        model(idx, attention_mask=torch.ones(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError):
        generate_batch(model, [[1, 2], [3]], 2, pad_id=0)


# ---------------------------------------------------------------------------- generate_batch


@pytest.mark.parametrize("extra", VARIANTS.values(), ids=VARIANTS.keys())
def test_batch_rows_equal_independent_generate(extra: dict[str, Any]) -> None:
    model = model_for(extra)
    out = generate_batch(model, PROMPTS, 6, pad_id=0, temperature=0.0)
    for prompt, row in zip(PROMPTS, out.sequences, strict=True):
        assert row[: len(prompt)] == prompt  # the original prompt, pad-id tokens included
        assert row == reference(model, prompt, 6)


@pytest.mark.parametrize(
    "extra", [{}, dict(pos_encoding="rope"), MODERN], ids=["gpt2", "rope", "modern"]
)
def test_context_rollover_matches_crop_recompute_generate(extra: dict[str, Any]) -> None:
    model = model_for(extra, context_length=12)
    prompts = [[1, 2, 3, 4], list(range(1, 10)), list(range(12)), [(3 * i) % 32 for i in range(14)]]
    out = generate_batch(model, prompts, 9, pad_id=31, temperature=0.0)
    for prompt, row in zip(prompts, out.sequences, strict=True):
        assert row == reference(model, prompt, 9)
    assert out.stats.recomputes > 0


def test_keys_may_outgrow_context_while_live_rows_fit() -> None:
    """A finished long row keeps its columns: the cache gets wider than context_length."""
    long, short = list(range(1, 11)), [1, 2, 3]
    for seed in range(20):  # find a seed where the short row never emits the long row's token
        model = model_for({}, seed, context_length=12)
        eos = reference(model, long, 1)[-1]
        if eos not in reference(model, short, 8)[len(short) :]:
            break
    else:
        pytest.fail("no seed keeps the short row away from the eos token")
    out = generate_batch(model, [long, short], 8, pad_id=0, eos_id=eos, temperature=0.0)
    assert [len(r) for r in out.sequences] == [len(long) + 1, len(short) + 8]
    assert out.stats.recomputes == 0  # 10 + 7 columns > 12, yet no row has outgrown the context
    assert out.sequences[1] == reference(model, short, 8, eos)
    assert out.sequences[0] == reference(model, long, 8, eos)


@pytest.mark.parametrize("extra", [{}, MODERN], ids=["gpt2", "modern"])
def test_rows_stop_at_eos_and_the_others_continue(extra: dict[str, Any]) -> None:
    model = model_for(extra)
    free = reference(model, PROMPTS[0], 8)
    eos = free[len(PROMPTS[0]) + 1]  # the second token row 0 generates
    out = generate_batch(model, PROMPTS, 8, pad_id=0, eos_id=eos, temperature=0.0)
    for prompt, row in zip(PROMPTS, out.sequences, strict=True):
        assert row == reference(model, prompt, 8, eos)
    assert len(out.sequences[0]) <= len(PROMPTS[0]) + 2 and out.sequences[0][-1] == eos
    assert out.stats.generated_tokens == sum(
        len(r) - len(p) for p, r in zip(PROMPTS, out.sequences, strict=True)
    )


def test_all_rows_finishing_ends_the_loop() -> None:
    model = model_for({})
    eos = reference(model, [3, 5], 1)[-1]  # the first token of this prompt
    out = generate_batch(model, [[3, 5], [3, 5]], 8, pad_id=1, eos_id=eos, temperature=0.0)
    assert out.stats.generated_tokens == 2 and out.stats.decode_steps == 0


def test_stats_define_tokens_and_times_exactly() -> None:
    model = model_for({})
    out = generate_batch(model, [[1, 2], [3, 4, 5, 6, 7]], 3, pad_id=0, temperature=0.0)
    s = out.stats
    assert (s.batch_size, s.prompt_tokens, s.prefill_columns) == (2, 7, 10)  # pads only in columns
    assert (s.generated_tokens, s.first_step_tokens, s.decode_tokens) == (6, 2, 4)
    assert (s.decode_steps, s.recomputes) == (2, 0)
    assert 0 < s.ttft_seconds <= s.total_seconds
    assert s.decode_tokens_per_second == pytest.approx(4 / (s.total_seconds - s.ttft_seconds))
    assert s.prefill_tokens_per_second == pytest.approx(7 / s.ttft_seconds)


def test_zero_new_tokens_returns_the_prompts() -> None:
    out = generate_batch(model_for({}), [[1], [2, 3]], 0, pad_id=0)
    assert out.sequences == [[1], [2, 3]] and out.stats.generated_tokens == 0
    assert out.stats.decode_tokens_per_second is None


def test_seeded_sampling_is_reproducible_and_top_k_one_is_greedy() -> None:
    model = model_for({})
    a = generate_batch(model, PROMPTS, 6, pad_id=0, temperature=1.0, seed=7)
    b = generate_batch(model, PROMPTS, 6, pad_id=0, temperature=1.0, seed=7)
    assert a.sequences == b.sequences
    greedy = generate_batch(model, PROMPTS, 6, pad_id=0, temperature=0.0)
    one = generate_batch(model, PROMPTS, 6, pad_id=0, temperature=1.0, top_k=1, seed=3)
    assert one.sequences == greedy.sequences


@pytest.mark.parametrize(
    "prompts, pad",
    [([], 0), ([[]], 0), ([[1], [99]], 0), ([[1]], 32), ([[1]], -1)],
)
def test_bad_inputs_are_rejected(prompts: list[list[int]], pad: int) -> None:
    with pytest.raises(ValueError):
        generate_batch(model_for({}), prompts, 2, pad_id=pad)


def test_sync_waits_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: calls.append(device))
    sync(torch.device("cpu"))
    assert calls == []
    sync(torch.device("cuda"))
    assert calls == [torch.device("cuda")]


def test_benchmark_rows_count_real_tokens_and_report_pads_separately() -> None:
    model = model_for({})
    rows = benchmark_batches(model, PROMPTS, max_new_tokens=3, pad_id=0, warmup=0, repeats=2)
    assert [r.batch_size for r in rows] == [1, 8, 32]
    for r in rows:
        used = [PROMPTS[i % len(PROMPTS)] for i in range(r.batch_size)]
        assert r.prompt_tokens == sum(map(len, used))
        assert r.padded_prompt_tokens == r.batch_size * max(map(len, used))
        assert r.generated_tokens == 3 * r.batch_size
        assert r.ttft_seconds > 0 and r.decode_tokens_per_second and r.prefill_tokens_per_second
        assert r.end_to_end_tokens_per_second == pytest.approx(
            (r.prompt_tokens + r.generated_tokens) / r.total_seconds
        )
    assert rows[0].padded_prompt_tokens == rows[0].prompt_tokens  # batch 1: nothing padded


# ---------------------------------------------------------------------- speculative sampling


def test_residual_decomposition_reproduces_the_target_exactly() -> None:
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        p = torch.softmax(torch.randn(7, generator=g) * 2, dim=0)
        p[torch.randint(0, 7, (2,), generator=g)] = 0.0
        p = p / p.sum()
        q = torch.softmax(torch.randn(7, generator=g) * 2, dim=0)
        residual, reject = residual_distribution(p, q)
        accepted = q * torch.minimum(torch.ones(()), p / q)
        assert reject.item() == pytest.approx(1 - accepted.sum().item(), abs=1e-6)
        torch.testing.assert_close(accepted + reject * residual, p, atol=1e-6, rtol=1e-5)


def test_zero_residual_support_means_the_draft_is_always_kept() -> None:
    p = torch.tensor([0.5, 0.25, 0.25, 0.0])
    residual, mass = residual_distribution(p, p)
    assert mass.item() == 0.0 and residual.sum().item() == 0.0
    g = torch.Generator().manual_seed(0)
    for y in range(3):
        assert verify_draft(p, p, y, g) == (True, y)
    # p <= q everywhere except rounding: still accepted, never an arbitrary replacement
    q = p.clone()
    q[0] = 0.5000001
    assert verify_draft(p, q, 0, g)[0]


def test_disjoint_support_always_rejects_and_resamples_from_the_target() -> None:
    p = torch.tensor([0.0, 0.0, 0.6, 0.4])
    q = torch.tensor([0.5, 0.5, 0.0, 0.0])
    g = torch.Generator().manual_seed(0)
    seen = {verify_draft(p, q, 0, g) for _ in range(50)}
    assert {ok for ok, _ in seen} == {False} and {t for _, t in seen} <= {2, 3}
    with pytest.raises(ValueError, match="positive draft probability"):
        verify_draft(p, q, 2, g)


def test_greedy_verification_is_argmax_equality() -> None:
    p, q = torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 0.0, 0.0])
    assert verify_draft(p, q, 0, greedy=True) == (False, 1)
    assert verify_draft(p, p, 1, greedy=True) == (True, 1)


def test_sampling_probs_matches_generate_rule() -> None:
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]])
    assert sampling_probs(logits, 0.0, None).tolist() == [[0.0, 1.0, 0.0, 0.0]]
    p = sampling_probs(logits, 0.5, 2)
    assert p[0, 0].item() == 0.0 and p[0, 3].item() == 0.0
    torch.testing.assert_close(p[0, 1:3], torch.softmax(torch.tensor([6.0, 4.0]), 0))


# --------------------------------------------------------------------- speculative decoding

SPEC = dict(vocab_size=4, mtp_depth=2)  # tiny vocabulary: drafts hit often enough to be kept
SPEC_VARIANTS = {"gpt2": {}, "rope": dict(pos_encoding="rope"), "modern-gqa": MODERN}


def spec_model(extra: dict[str, Any] | None = None, seed: int = 0, **base: Any) -> LLMModel:
    return model_for({**SPEC, **(extra or {})}, seed, **base)


@pytest.mark.parametrize("extra", SPEC_VARIANTS.values(), ids=SPEC_VARIANTS.keys())
@pytest.mark.parametrize("n_prompt", [1, 2, 5, 12, 15, 16, 20])  # context is 16: every boundary
def test_greedy_speculative_equals_generate_at_every_context_boundary(
    extra: dict[str, Any], n_prompt: int
) -> None:
    model = spec_model(extra)
    prompt = [(2 * i + 1) % 4 for i in range(n_prompt)]
    out = generate_speculative(model, prompt, 24, temperature=0.0)
    assert out.sequence == reference(model, prompt, 24)
    s = out.stats
    assert s.generated_tokens == 24 == s.accepted + s.target_tokens
    assert s.generated_tokens == s.target_forwards + s.accepted  # one forward per round


def test_depth_one_and_early_eos_match_generate() -> None:
    model = spec_model()
    prompt = [1, 3, 2]
    free = reference(model, prompt, 12)
    out = generate_speculative(model, prompt, 12, temperature=0.0, depth=1)
    assert out.sequence == free
    eos = free[len(prompt) + 3]
    out = generate_speculative(model, prompt, 12, eos_id=eos, temperature=0.0)
    assert out.sequence == reference(model, prompt, 12, eos)
    assert out.sequence[-1] == eos and len(out.sequence) <= len(prompt) + 4


def test_acceptance_counts_only_drafts_and_the_first_token_is_the_targets() -> None:
    model = spec_model()
    one = generate_speculative(model, [1, 2], 1, temperature=1.0, seed=0).stats
    assert (one.drafted, one.accepted, one.rejected) == (0, 0, 0)
    assert (one.target_tokens, one.target_forwards) == (1, 1) and one.acceptance_rate is None

    total = {"drafted": 0, "accepted": 0, "rejected": 0, "draft_forwards": 0}
    for seed in range(12):
        s = generate_speculative(model, [1, 2, 3], 10, temperature=1.0, seed=seed).stats
        assert s.generated_tokens == 10 == s.accepted + s.target_tokens
        assert s.target_forwards == 1 + s.verify_forwards + s.plain_steps
        assert s.accepted + s.rejected <= s.drafted
        for key in total:
            total[key] += getattr(s, key)
    assert total["accepted"] > 0 and total["rejected"] > 0 and total["draft_forwards"] > 0
    assert total["drafted"] >= total["accepted"] + total["rejected"]


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 7])
def test_budget_is_exact_and_never_overshot(budget: int) -> None:
    out = generate_speculative(spec_model(), [1, 2], budget, temperature=1.0, seed=budget)
    assert len(out.sequence) == 2 + budget and out.stats.generated_tokens == budget


@pytest.mark.parametrize("temperature, top_k", [(1.0, None), (0.7, 2)])
def test_speculative_tokens_follow_the_target_distribution(
    temperature: float, top_k: int | None
) -> None:
    """Marginal of each of 4 generated tokens vs the target's exact distribution (all 4^4 paths)."""
    model = spec_model(seed=1)
    prompt, n_new, runs = [1, 2], 4, 1000
    paths = torch.cartesian_prod(*[torch.arange(4)] * n_new)  # (256, 4)
    batch = torch.cat((torch.tensor([prompt]).expand(len(paths), -1), paths[:, :-1]), dim=1)
    with torch.no_grad():
        logits = model(batch)[0][:, len(prompt) - 1 :]  # next-token rows of every prefix
    probs = sampling_probs(logits, temperature, top_k)
    path_prob = probs.gather(-1, paths[..., None])[..., 0].prod(dim=-1)  # (256,)
    counts = torch.zeros(n_new, 4)
    for seed in range(runs):
        out = generate_speculative(
            model, prompt, n_new, temperature=temperature, top_k=top_k, seed=seed
        )
        for i, t in enumerate(out.sequence[len(prompt) :]):
            counts[i, t] += 1
    for i in range(n_new):
        exact = torch.stack([path_prob[paths[:, i] == t].sum() for t in range(4)])
        sigma = (exact * (1 - exact) / runs).sqrt()
        assert ((counts[i] / runs - exact).abs() <= 5 * sigma + 0.005).all(), (i, counts[i], exact)


def test_mtp_block_cache_equals_the_training_forward() -> None:
    """Heads read their causal prefix: chunked cached calls equal one full call."""
    for extra in ({}, dict(pos_encoding="rope")):
        model = spec_model(extra)
        head = model.mtp[0]
        h, emb = torch.randn(1, 7, 32), torch.randn(1, 7, 32)
        with torch.no_grad():
            full = head(h, emb)
            cache: dict[str, torch.Tensor] = {}
            parts = [head(h[:, a:b], emb[:, a:b], cache) for a, b in ((0, 3), (3, 4), (4, 7))]
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-4)
        assert cache["k"].size(2) == 7


@pytest.mark.parametrize(
    "model, kwargs",
    [
        (model_for({}), {}),  # no MTP heads
        (model_for(dict(attn_type="csa", mtp_depth=1)), {}),
        (model_for(dict(ngram_buckets=32, mtp_depth=1)), {}),
        (spec_model(), dict(depth=3)),
        (spec_model(), dict(depth=0)),
    ],
    ids=["no-mtp", "csa", "ngram", "depth-too-big", "depth-zero"],
)
def test_speculative_rejects_what_it_does_not_implement(
    model: LLMModel, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        generate_speculative(model, [1, 2], 4, **kwargs)


def test_speculative_rejects_bad_prompts() -> None:
    model = spec_model()
    for prompt in ([], [4]):
        with pytest.raises(ValueError):
            generate_speculative(model, prompt, 3)


def test_benchmark_speculative_reports_measured_latency_for_an_equal_budget() -> None:
    model = spec_model()
    res = benchmark_speculative(model, [1, 2, 3], 10, temperature=0.0, repeats=2)
    assert res.generated_tokens == 10 and res.tokens_match
    assert res.plain_seconds > 0 and res.speculative_seconds > 0
    assert res.plain_over_speculative == pytest.approx(res.plain_seconds / res.speculative_seconds)
