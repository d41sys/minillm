"""Gated DeltaNet attention: manual recurrence, chunk/checkpoint equivalence, causality, cache."""

import itertools
from typing import Any

import pytest
import torch

from minillm.models import linear_attention
from minillm.models.linear_attention import GatedDeltaAttention, delta_scan
from minillm.models.model import LayerCache, LLMConfig

BASE: dict[str, Any] = dict(
    vocab_size=64, context_length=16, d_model=16, num_layers=2, num_heads=2, d_ff=32
)


def make(seed: int = 0, chunk_size: int = 64, **extra: Any) -> GatedDeltaAttention:
    torch.manual_seed(seed)
    return GatedDeltaAttention(LLMConfig(**{**BASE, **extra}), chunk_size=chunk_size).eval()


def test_scan_matches_both_forms_of_the_gated_delta_rule() -> None:
    g = torch.Generator().manual_seed(1)
    b, h, t, e = 2, 3, 7, 4
    q, k, v = (torch.randn(b, h, t, e, generator=g, dtype=torch.float64) for _ in range(3))
    k = torch.nn.functional.normalize(k, dim=-1)
    alpha = torch.rand(b, h, t, generator=g, dtype=torch.float64)
    beta = torch.rand(b, h, t, generator=g, dtype=torch.float64)
    out, last = delta_scan(q, k, v, alpha, beta, torch.zeros(b, h, e, e, dtype=torch.float64))

    state = torch.zeros(b, h, e, e, dtype=torch.float64)  # (d_v, d_k)
    eye = torch.eye(e, dtype=torch.float64)
    for j in range(t):
        kj, vj = k[:, :, j], v[:, :, j]
        a, bt = alpha[:, :, j, None, None], beta[:, :, j, None, None]
        # S_t = alpha S (I - beta k k^T) + beta v k^T: alpha does NOT scale the new write
        state = a * state @ (eye - bt * kj.unsqueeze(-1) * kj.unsqueeze(-2))
        state = state + bt * vj.unsqueeze(-1) * kj.unsqueeze(-2)
        torch.testing.assert_close(out[:, :, j], (state @ q[:, :, j].unsqueeze(-1)).squeeze(-1))
    torch.testing.assert_close(last, state)


def test_scan_hand_computed_scalar_state() -> None:
    one = lambda x: torch.tensor(x, dtype=torch.float64).view(1, 1, -1, 1)  # noqa: E731
    q, k, v = one([1.0, 1.0]), one([1.0, 1.0]), one([3.0, 5.0])
    alpha, beta = torch.tensor([[[0.5, 0.5]]]).double(), torch.tensor([[[0.5, 0.25]]]).double()
    out, state = delta_scan(q, k, v, alpha, beta, torch.zeros(1, 1, 1, 1, dtype=torch.float64))
    s0 = 0.5 * 3.0  # beta_0 v_0
    s1 = 0.5 * s0 + 0.25 * (5.0 - 0.5 * s0)  # alpha S + beta (v - alpha S k)
    torch.testing.assert_close(out.flatten(), torch.tensor([s0, s1], dtype=torch.float64))
    assert state.item() == pytest.approx(s1)


def test_decay_and_write_gates_are_in_range_at_init() -> None:
    m = make(num_heads=4, d_model=32)
    decay = -m.A_log.exp() * torch.nn.functional.softplus(m.dt_bias)
    alpha = decay.exp()
    assert bool(((alpha > 0) & (alpha < 1)).all())
    assert alpha.max() > 0.99 and alpha.min() < 0.5  # heads span short to long memory


def test_future_tokens_do_not_change_earlier_outputs() -> None:
    m = make()
    x = torch.randn(2, 12, 16)
    base = m(x)
    for j in (1, 5, 11):
        y = x.clone()
        y[:, j:] += torch.randn(2, 12 - j, 16)
        out = m(y)
        torch.testing.assert_close(out[:, :j], base[:, :j])
        assert not torch.allclose(out[:, j], base[:, j])


def test_current_token_is_read_after_it_is_written() -> None:
    m = make()
    x = torch.randn(1, 6, 16)
    y = x.clone()
    y[:, 3] += 1.0
    assert not torch.allclose(m(x)[:, 3], m(y)[:, 3])


@pytest.mark.parametrize("chunk", [1, 3, 5, 12, 100])
def test_chunked_scan_matches_unchunked_values_and_gradients(
    chunk: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(2)
    x0 = torch.randn(2, 12, 16)

    def run(m: GatedDeltaAttention) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = x0.clone().requires_grad_(True)
        out = m.train()(x)
        out.sin().sum().backward()
        assert x.grad is not None
        return out.detach(), [x.grad, *(p.grad for p in m.parameters() if p.grad is not None)]

    with monkeypatch.context() as mp:  # reference: one scan, no checkpoint, no chunk boundary
        mp.setattr(linear_attention, "checkpoint", lambda f, *a, **kw: f(*a))
        ref_out, ref_grads = run(make(chunk_size=100))
    out, grads = run(make(chunk_size=chunk))
    torch.testing.assert_close(out, ref_out, atol=1e-6, rtol=1e-5)
    assert len(grads) == len(ref_grads)
    for g, r in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(g, r, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("chunk", [1, 4, 64])
def test_every_prefill_cut_then_single_steps_matches_full(chunk: int) -> None:
    m = make(chunk_size=chunk)
    x = torch.randn(3, 12, 16)
    with torch.no_grad():
        full = m(x)
        for cut in range(1, 12):
            cache: LayerCache = {}
            parts = [m(x[:, :cut], cache)]
            parts += [m(x[:, i : i + 1], cache) for i in range(cut, 12)]
            torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-4)
    assert cache["position"].item() == 12 and cache["position"].device.type == "cpu"
    assert cache["S"].shape == (3, 2, 8, 8) and cache["S"].dtype == torch.float32


@pytest.mark.parametrize("cuts", [[5], [2, 4, 9], [3, 7, 8]])
def test_multi_token_chunks_match_full(cuts: list[int]) -> None:
    m = make(chunk_size=2)
    x = torch.randn(2, 12, 16)
    edges = [0, *cuts, 12]
    with torch.no_grad():
        cache: LayerCache = {}
        got = torch.cat([m(x[:, a:b], cache) for a, b in itertools.pairwise(edges)], dim=1)
        torch.testing.assert_close(got, m(x), atol=1e-5, rtol=1e-4)


def test_cache_state_is_constant_size() -> None:
    m = make()
    cache: LayerCache = {}
    with torch.no_grad():
        m(torch.randn(1, 3, 16), cache)
        small = cache["S"].shape
        m(torch.randn(1, 9, 16), cache)
    assert cache["S"].shape == small and "k" not in cache


def test_float32_state_under_bfloat16_autocast() -> None:
    m = make()
    cache: LayerCache = {}
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(torch.randn(1, 5, 16), cache)
    assert cache["S"].dtype == torch.float32 and bool(torch.isfinite(out.float()).all())


def test_shape_and_rejections() -> None:
    assert make()(torch.randn(2, 5, 16)).shape == (2, 5, 16)
    with pytest.raises(ValueError, match="causal"):
        make(causal=False)
    with pytest.raises(ValueError, match="grouped"):
        make(num_kv_heads=1)
    with pytest.raises(ValueError, match="chunk_size"):
        make(chunk_size=0)
