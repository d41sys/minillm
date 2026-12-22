"""Gated Residual (simplified Qwen3.8) and Attention Residuals (Kimi): shapes, init, gradients."""

import pytest
import torch
from torch import nn

from minillm.models.residual import AttentionResidual, GatedResidual, rms_normalize

B, T, N, D = 2, 5, 3, 16


def gmax(p: torch.Tensor) -> float:
    assert p.grad is not None
    return float(p.grad.abs().max())


def streams() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(B, T, N, D)


def test_gated_rejects_bad_construction_and_stream_shapes() -> None:
    with pytest.raises(ValueError, match="streams >= 2"):
        GatedResidual(D, 1)
    gated = GatedResidual(D, N)
    ok = nn.Identity()
    with pytest.raises(ValueError, match="streams must be"):
        gated(torch.zeros(B, T, N + 1, D), ok)
    with pytest.raises(ValueError, match="streams must be"):
        gated(torch.zeros(B, T, N, D + 1), ok)
    with pytest.raises(ValueError, match="streams must be"):
        gated(torch.zeros(B, T, D), ok)
    with pytest.raises(ValueError, match="fn must return"):
        gated(torch.zeros(B, T, N, D), lambda h: h[..., : D - 1])


def test_gated_starts_as_a_plain_residual_on_the_normalised_read() -> None:
    gated = GatedResidual(D, N)
    x = streams()
    x = x[:, :, :1].expand(-1, -1, N, -1).contiguous()  # equal streams
    seen: list[torch.Tensor] = []

    def fn(h: torch.Tensor) -> torch.Tensor:
        seen.append(h)
        return 2.0 * h

    out = gated(x, fn)
    assert out.shape == x.shape
    torch.testing.assert_close(seen[0], rms_normalize(x)[:, :, 0])
    torch.testing.assert_close(out, x + 2.0 * seen[0].unsqueeze(2))


def test_gated_is_token_local() -> None:
    torch.manual_seed(1)
    gated = GatedResidual(D, N)
    nn.init.normal_(gated.up.weight, std=0.5)
    x = streams()
    y = x.clone()
    y[:, 3:] = torch.randn_like(y[:, 3:])
    fn = nn.Linear(D, D)
    torch.testing.assert_close(gated(x, fn)[:, :3], gated(y, fn)[:, :3])


def test_gated_zero_init_keeps_branch_and_gate_gradients_alive() -> None:
    torch.manual_seed(2)
    gated = GatedResidual(D, N)
    fn = nn.Linear(D, D)
    x = streams().requires_grad_()
    gated(x, fn).square().sum().backward()
    assert gmax(fn.weight) > 0 and gmax(x) > 0
    assert gmax(gated.up.weight) > 0 and gmax(gated.up.bias) > 0
    assert gmax(gated.down.weight) == 0  # W_u is zero, so W_d is silent for now
    nn.init.normal_(gated.up.weight, std=0.5)  # once W_u moves, W_d gets gradient too
    gated.zero_grad()
    gated(x, fn).square().sum().backward()
    assert gmax(gated.down.weight) > 0


def test_gated_gates_change_the_output_and_bf16_is_finite() -> None:
    torch.manual_seed(3)
    gated = GatedResidual(D, N)
    fn = nn.Linear(D, D)
    x = streams()
    base = gated(x, fn)
    nn.init.normal_(gated.up.weight, std=0.5)
    assert not torch.allclose(gated(x, fn), base)
    gated, fn = gated.to(torch.bfloat16), fn.to(torch.bfloat16)
    out = gated(x.to(torch.bfloat16) * 1000, fn)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


def test_attnres_zero_query_is_the_uniform_mean() -> None:
    torch.manual_seed(0)
    attn = AttentionResidual(D)
    hist = [torch.randn(B, T, D) for _ in range(4)]
    torch.testing.assert_close(attn(hist), torch.stack(hist).mean(dim=0))
    torch.testing.assert_close(attn(hist[:1]), hist[0])


def test_attnres_matches_the_formula_with_normalised_keys_and_raw_values() -> None:
    torch.manual_seed(1)
    attn = AttentionResidual(D)
    with torch.no_grad():
        attn.query.normal_()
    hist = [torch.randn(B, T, D) * s for s in (0.1, 1.0, 50.0)]
    keys = torch.stack([v / v.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() for v in hist])
    alpha = torch.softmax(keys @ attn.query, dim=0)
    want = (alpha.unsqueeze(-1) * torch.stack(hist)).sum(dim=0)
    torch.testing.assert_close(attn(hist), want)
    # keys are scale-free: rescaling an entry changes only its (raw) value, not its weight
    scaled = [hist[0], hist[1] * 7.0, hist[2]]
    alpha2 = torch.softmax(
        torch.stack([v / v.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() for v in scaled])
        @ attn.query,
        dim=0,
    )
    torch.testing.assert_close(alpha2, alpha, rtol=1e-4, atol=1e-5)


def test_attnres_gradients_reach_query_and_every_history_entry() -> None:
    torch.manual_seed(2)
    attn = AttentionResidual(D)
    hist = [torch.randn(B, T, D, requires_grad=True) for _ in range(3)]
    (attn(hist) * torch.randn(B, T, D)).sum().backward()
    assert gmax(attn.query) > 0  # zero init, still live
    assert all(gmax(h) > 0 for h in hist)


def test_attnres_validates_history_and_is_stable_in_bf16() -> None:
    attn = AttentionResidual(D)
    with pytest.raises(ValueError, match="at least"):
        attn([])
    with pytest.raises(ValueError, match="share one shape"):
        attn([torch.zeros(B, T, D), torch.zeros(B, T + 1, D)])
    with pytest.raises(ValueError, match=r"\(B, T, 16\)"):
        attn([torch.zeros(B, T, D + 1)])
    with torch.no_grad():
        attn.query.normal_()
    hist = [(torch.randn(B, T, D) * 1e3).to(torch.bfloat16) for _ in range(5)]
    out = attn.to(torch.bfloat16)(hist)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
