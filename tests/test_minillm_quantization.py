from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minillm.models.model import LLMConfig, LLMModel
from minillm.train.quantization import (
    QuantLinear,
    quant_stats,
    quantize_activation,
    quantize_linears,
)


def make(**kw: object) -> LLMModel:
    base = {"vocab_size": 50, "context_length": 16, "d_model": 32, "num_layers": 2, "num_heads": 4}
    torch.manual_seed(0)
    return LLMModel(LLMConfig(**{**base, **kw}))  # type: ignore[arg-type]


def quantized_layer(w: torch.Tensor, mode: str, bits: int = 0) -> QuantLinear:
    layer = QuantLinear(w.size(1), w.size(0), bias=False, mode=mode, activation_bits=bits)
    with torch.no_grad():
        layer.weight.copy_(w)
    return layer


def test_ternary_values_use_one_mean_abs_scale_per_matrix() -> None:
    w = torch.tensor([[1.0, -1.0, 0.1, 0.0], [2.0, -0.2, 0.6, -3.0]])
    g = 7.9 / 8  # mean(|W|), BitNet b1.58 eq. 3
    expected = torch.tensor([[g, -g, 0.0, 0.0], [g, 0.0, g, -g]])  # eq. 1 and 2, times gamma
    assert torch.allclose(quantized_layer(w, "ternary").quantized_weight(), expected)


def test_int_modes_are_per_output_channel_symmetric() -> None:
    torch.manual_seed(0)
    w = torch.randn(6, 16)
    w[0] *= 100.0  # a huge row must not change the grid of the others
    for mode, qmax in (("int8", 127), ("int4", 7)):
        wq = quantized_layer(w, mode).quantized_weight()
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
        levels = wq / scale
        assert torch.allclose(levels, levels.round(), atol=1e-4)  # on the integer grid
        assert levels.abs().max() <= qmax + 1e-4
        assert torch.allclose(levels.abs().amax(dim=1), torch.full((6,), float(qmax)), atol=1e-4)
        assert ((wq - w).abs() <= scale / 2 + 1e-3).all()  # nearest grid point
        rest = quantized_layer(w[1:], mode).quantized_weight()
        assert torch.equal(wq[1:], rest)  # rows are independent


def test_forward_uses_quantized_weight_and_8bit_activations_per_token() -> None:
    torch.manual_seed(0)
    w, x = torch.randn(5, 8), torch.randn(3, 4, 8)
    layer = quantized_layer(w, "int8", bits=8)
    scale = x.abs().amax(dim=-1, keepdim=True) / 127
    xq = (x / scale).round().clamp(-127, 127) * scale
    expected = xq @ layer.quantized_weight().T
    assert torch.allclose(layer(x), expected, atol=1e-5)
    only_w = quantized_layer(w, "int8")
    assert torch.allclose(only_w(x), x @ only_w.quantized_weight().T, atol=1e-5)
    act_only = quantized_layer(w, "none", bits=8)
    assert torch.equal(act_only.quantized_weight(), w)
    assert torch.allclose(act_only(x), xq @ w.T, atol=1e-5)


@pytest.mark.parametrize("mode", ["ternary", "int8", "int4"])
def test_straight_through_gradients_reach_the_float_weight(mode: str) -> None:
    torch.manual_seed(1)
    layer = quantized_layer(torch.randn(5, 8) * 0.1, mode, bits=8)
    x = torch.randn(3, 8, requires_grad=True)
    layer(x).sum().backward()
    # d(sum(y))/dW = ones^T x as if the quantizer were the identity, even where W~ is 0
    xq = quantize_activation(x.detach(), 8)  # the layer multiplies the quantized input
    assert torch.allclose(layer.weight.grad, torch.ones(3, 5).T @ xq, atol=1e-5)
    # input gradient: identity through the activation quantizer, quantized weight on the path
    assert torch.allclose(x.grad, torch.ones(3, 5) @ layer.quantized_weight(), atol=1e-5)
    assert layer.weight.dtype == torch.float32


def test_conversion_reuses_parameters_and_keeps_head_tie_and_schema() -> None:
    model = make()
    names = [n for n, _ in model.named_parameters()]
    keys = list(model.state_dict().keys())
    params = {n: p for n, p in model.named_parameters()}
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ids = torch.randint(0, 50, (2, 8))
    assert quantize_linears(model, "ternary") is model
    assert [n for n, _ in model.named_parameters()] == names
    assert list(model.state_dict().keys()) == keys
    for n, p in model.named_parameters():
        assert p is params[n]  # same Parameter objects: no copies, optimizer state stays valid
    quant = [m for m in model.modules() if isinstance(m, QuantLinear)]
    assert len(quant) == 4 * model.config.num_layers  # c_attn, attn c_proj, c_fc, mlp c_proj
    assert not isinstance(model.lm_head, QuantLinear)
    assert model.lm_head.weight is model.wte.weight
    model(ids)[0].sum().backward()
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])  # the forward pass never rewrote the latent weights
    assert all(m.weight.grad is not None and m.weight.grad.abs().sum() > 0 for m in quant)


def test_routing_and_mixing_linears_stay_float() -> None:
    model = make(hc_streams=2, n_experts=2, moe_top_k=1)
    quantize_linears(model, "int8")
    for name, module in model.named_modules():
        if name.endswith(("router", "dyn")):
            assert type(module) is nn.Linear
    assert any(isinstance(m, QuantLinear) for m in model.modules())
    assert model(torch.randint(0, 50, (1, 4)))[0].isfinite().all()


def test_output_error_orders_with_bit_width() -> None:
    model = make().eval()
    ids = torch.randint(0, 50, (4, 12))
    with torch.no_grad():
        ref = model(ids)[0]
        errors = {}
        for mode in ("int8", "int4", "ternary"):
            q = make().eval()
            quantize_linears(q, mode)
            errors[mode] = ((q(ids)[0] - ref).norm() / ref.norm()).item()
        act = make().eval()
        quantize_linears(act, "none", activation_bits=8)
        act_err = ((act(ids)[0] - ref).norm() / ref.norm()).item()
    assert 0.0 < errors["int8"] < 0.05
    assert errors["int8"] < errors["int4"] < errors["ternary"]
    assert 0.0 < act_err < 0.05


def test_state_dict_round_trip_and_float_checkpoint_compatibility(tmp_path: Path) -> None:
    float_model = make()
    quant = make()
    quantize_linears(quant, "ternary", activation_bits=8)
    assert list(quant.state_dict()) == list(float_model.state_dict())
    path = tmp_path / "q.pt"
    torch.save(quant.state_dict(), path)
    ids = torch.randint(0, 50, (2, 6))

    fresh = make()
    quantize_linears(fresh, "ternary", activation_bits=8)
    fresh.load_state_dict(torch.load(path, weights_only=True))  # strict: identical schema
    assert torch.equal(fresh(ids)[0], quant(ids)[0])

    # a float model loads the quantized checkpoint, and a quantized one a float checkpoint
    float_model.load_state_dict(torch.load(path, weights_only=True))
    other = make()
    quantize_linears(other, "int4")
    other.load_state_dict(make().state_dict())


def test_reconfigure_noop_and_validation() -> None:
    model = make()
    assert quantize_linears(model, "none") is model
    assert not any(isinstance(m, QuantLinear) for m in model.modules())
    quantize_linears(model, "ternary")
    quantize_linears(model, "int8", activation_bits=8)  # re-configures, no double wrapping
    quant = [m for m in model.modules() if isinstance(m, QuantLinear)]
    assert len(quant) == 4 * model.config.num_layers
    assert all(m.mode == "int8" and m.activation_bits == 8 for m in quant)
    with pytest.raises(ValueError, match="weight_quant"):
        quantize_linears(model, "int2")
    with pytest.raises(ValueError, match="activation_bits"):
        quantize_linears(model, "int8", activation_bits=4)
    with pytest.raises(ValueError, match="blocks"):
        quantize_linears(nn.Sequential(nn.Linear(2, 2)), "int8")


def test_quant_stats_counts_zeros_and_bits() -> None:
    model = make()
    quantize_linears(model, "ternary")
    stats = quant_stats(model)
    quant = [m for m in model.modules() if isinstance(m, QuantLinear)]
    n = sum(m.weight.numel() for m in quant)
    zeros = sum(int((m.quantized_weight() == 0).sum()) for m in quant)
    total = sum(p.numel() for p in model.parameters())
    assert stats["quantized_params"] == n
    assert stats["zero_fraction"] == zeros / n and 0.2 < zeros / n < 0.6  # Gaussian absmean
    assert stats["bits"] == pytest.approx(n * 1.5849625007211562 + 32 * (total - n))
