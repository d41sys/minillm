"""Differential attention: manual two-softmax reference, causality, cache, parameter parity."""

import itertools
import math
from typing import Any

import pytest
import torch

from minillm.models.differential import DifferentialAttention
from minillm.models.model import CausalSelfAttention, LayerCache, LLMConfig

BASE: dict[str, Any] = dict(
    vocab_size=64, context_length=16, d_model=16, num_layers=2, num_heads=4, d_ff=32
)
VARIANTS: dict[str, dict[str, Any]] = {
    "learned": {},
    "rope": {"pos_encoding": "rope"},
    "sdpa": {"use_sdpa": True},
    "rope-sdpa": {"pos_encoding": "rope", "use_sdpa": True},
}


def make(layer_idx: int | None = None, seed: int = 0, **extra: Any) -> DifferentialAttention:
    torch.manual_seed(seed)
    return DifferentialAttention(LLMConfig(**{**BASE, **extra}), layer_idx).eval()


def reference(m: DifferentialAttention, x: torch.Tensor) -> torch.Tensor:
    """Per head: separate causal softmaxes, subtract, then RMS-norm. No rope, no cache."""
    _, t, c = x.shape
    e = m.head_dim
    qkv = m.c_attn(x)
    q, k, v = (qkv[..., i * c : (i + 1) * c] for i in range(3))
    lam = (
        (m.lambda_q1 * m.lambda_k1).sum().exp()
        - (m.lambda_q2 * m.lambda_k2).sum().exp()
        + m.lambda_init
    )
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool))
    heads = []
    for h in range(m.heads):
        sl1, sl2 = slice(2 * h * e, (2 * h + 1) * e), slice((2 * h + 1) * e, (2 * h + 2) * e)
        maps = []
        for sl in (sl1, sl2):
            s = q[..., sl] @ k[..., sl].transpose(-2, -1) / math.sqrt(e)
            maps.append(s.masked_fill(~causal, float("-inf")).softmax(dim=-1))
        o = (maps[0] - lam * maps[1]) @ v[..., 2 * h * e : (2 * h + 2) * e]
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * m.subln.weight
        heads.append(o * (1 - m.lambda_init))
    return m.c_proj(torch.cat(heads, dim=-1))


@pytest.mark.parametrize("layer_idx", [None, 0, 5])
def test_matches_two_separate_softmax_reference(layer_idx: int | None) -> None:
    m = make(layer_idx).double()
    with torch.no_grad():  # move lambda away from its init so a placement bug cannot cancel
        for p in (m.lambda_q1, m.lambda_k1, m.lambda_q2, m.lambda_k2):
            p.add_(torch.randn_like(p) * 0.5)
        x = torch.randn(2, 9, 16, dtype=torch.double)
        torch.testing.assert_close(m(x), reference(m, x))


def test_lambda_init_schedule() -> None:
    assert make().lambda_init == pytest.approx(0.8)
    assert make(0).lambda_init == pytest.approx(0.2)
    assert make(3).lambda_init == pytest.approx(0.8 - 0.6 * math.exp(-0.9))
    assert make(100).lambda_init == pytest.approx(0.8, abs=1e-6)


def test_matches_dense_parameter_count_plus_lambdas_and_norm() -> None:
    cfg = LLMConfig(**BASE)
    dense = sum(p.numel() for p in CausalSelfAttention(cfg).parameters())
    extra = 4 * make().head_dim + 2 * make().head_dim  # lambda vectors, sub-norm weight
    assert sum(p.numel() for p in make().parameters()) == dense + extra
    assert make()(torch.randn(2, 5, 16)).shape == (2, 5, 16)


@pytest.mark.parametrize("extra", VARIANTS.values(), ids=VARIANTS.keys())
def test_future_tokens_do_not_change_earlier_outputs(extra: dict[str, Any]) -> None:
    m = make(**extra)
    x = torch.randn(2, 12, 16)
    base = m(x)
    for j in (1, 6, 11):
        y = x.clone()
        y[:, j:] += torch.randn(2, 12 - j, 16)
        out = m(y)
        torch.testing.assert_close(out[:, :j], base[:, :j])
        assert not torch.allclose(out[:, j], base[:, j])


@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_bidirectional_sees_the_future_and_rejects_cache(pos: str) -> None:
    m = make(causal=False, pos_encoding=pos)
    x = torch.randn(1, 8, 16)
    y = x.clone()
    y[:, 5:] += 1.0
    assert not torch.allclose(m(x)[:, :5], m(y)[:, :5])
    with pytest.raises(ValueError, match="causal"):
        m(x, {})


@pytest.mark.parametrize("extra", VARIANTS.values(), ids=VARIANTS.keys())
def test_every_prefill_cut_then_single_steps_matches_full(extra: dict[str, Any]) -> None:
    m = make(**extra)
    x = torch.randn(3, 12, 16)
    with torch.no_grad():
        full = m(x)
        for cut in range(1, 12):
            cache: LayerCache = {}
            parts = [m(x[:, :cut], cache)] + [m(x[:, i : i + 1], cache) for i in range(cut, 12)]
            torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-4)
    assert cache["k"].shape == (3, 2, 12, 8) and cache["v"].shape == (3, 2, 12, 8)


@pytest.mark.parametrize("extra", VARIANTS.values(), ids=VARIANTS.keys())
@pytest.mark.parametrize("cuts", [[5], [2, 4, 9], [3, 7, 8]])
def test_multi_token_chunks_match_full(extra: dict[str, Any], cuts: list[int]) -> None:
    m = make(**extra)
    x = torch.randn(2, 12, 16)
    edges = [0, *cuts, 12]
    with torch.no_grad():
        cache: LayerCache = {}
        got = torch.cat([m(x[:, a:b], cache) for a, b in itertools.pairwise(edges)], dim=1)
        torch.testing.assert_close(got, m(x), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_sdpa_path_equals_manual_path(pos: str) -> None:
    manual, fused = make(pos_encoding=pos), make(pos_encoding=pos, use_sdpa=True)
    x = torch.randn(2, 10, 16)
    with torch.no_grad():
        torch.testing.assert_close(fused(x), manual(x), atol=1e-5, rtol=1e-4)


def test_rejections() -> None:
    with pytest.raises(ValueError, match="even"):
        make(num_heads=1, d_model=16)
    with pytest.raises(ValueError, match="grouped"):
        make(num_kv_heads=2)
