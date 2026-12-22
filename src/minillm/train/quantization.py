"""Quantization-aware training by fake quantization: BitNet b1.58 ternary, int8 and int4 weights.

`QuantLinear` keeps the fp32 "latent" weight as its only Parameter. The forward pass sees the
quantized weight; the backward pass treats the quantizer as the identity (straight-through
estimator, STE), so gradients and optimizer state live on the latent weights. Nothing here is
packed or faster than float: only quality (loss), the share of zeros and size in bits can be
measured, never speed or memory.

Sources. Ternary: BitNet b1.58 section 2, equations 1 to 3 (arXiv 2402.17764): one absmean
scale per weight matrix, gamma = mean(|W|), W~ = clip(round(W / (gamma + eps)), -1, 1), and the
forward weight is gamma * W~. Activations: the same section scales them to [-Q_b, Q_b] per token
(absmax, no zero point). int8/int4 are the usual symmetric per-output-channel absmax quantizers
(range +-127 / +-7, so zero is exact and the grid is symmetric). Differences from the paper:
BitLinear also normalises its input (SubLN); this module does not, so it adds no parameters and
the state_dict keys of the converted model are unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHT_MODES = ("none", "ternary", "int8", "int4")
KV_QUANT_MODES = ("none", "fp8", "nvfp4")
_QMAX = {"int8": 127, "int4": 7}
# Effective bits per weight: ternary carries log2(3) bits, the others use their integer grid.
_BITS = {"ternary": math.log2(3), "int8": 8.0, "int4": 4.0}
_EPS = 1e-5
# NVFP4 (E2M1) non-negative representable grid; max representable value is 6.0, block size 16.
_NVFP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_MAX = 6.0
_NVFP4_BLOCK = 16
# FP8 E4M3 finite max value; symmetric per-block/per-token fake quantization grid.
_FP8_E4M3_MAX = 448.0
# Linears that steer or mix rather than carry features stay float: MoE gate, mHC `dyn`, the head,
# and QSA indexers / gated PLE projections.
KEEP_FLOAT = ("lm_head", "router", "dyn", "qsa_indexer", "ngram")


class _STE(torch.autograd.Function):
    """Forward `fn(x)`, backward identity: exact quantized values, gradient to the latent."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
        return fn(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad, None


def quantize_weight(w: torch.Tensor, mode: str) -> torch.Tensor:
    """Quantize then dequantize `w` (out, in); no gradient. `mode` is ternary, int8 or int4."""
    if mode == "ternary":
        gamma = w.abs().mean()  # one scale per matrix
        return (w / (gamma + _EPS)).round().clamp(-1, 1) * gamma
    qmax = _QMAX[mode]
    scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(_EPS)  # per output channel
    return (w / scale).round().clamp(-qmax, qmax) * scale


def quantize_activation(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric absmax fake quantization per token (last dim), no gradient."""
    qmax = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(_EPS)
    out: torch.Tensor = (x / scale).round().clamp(-qmax, qmax) * scale
    return out


def check_kv_mode(mode: str) -> None:
    if mode not in KV_QUANT_MODES:
        raise ValueError(f"kv_cache_quant must be one of {KV_QUANT_MODES}, got {mode!r}")


def quantize_nvfp4(x: torch.Tensor, block_size: int = _NVFP4_BLOCK) -> torch.Tensor:
    """Block-scaled NVFP4 (E2M1) fake quantization along the last dimension, no gradient.

    Divides the last dimension into blocks of `block_size` (default 16, padding if needed),
    scales each block by `amax / 6.0`, snaps magnitudes to the exact E2M1 levels
    {0, 0.5, 1, 1.5, 2, 3, 4, 6}, restores sign and block scale, and casts back to `x.dtype`.
    """
    orig_dtype = x.dtype
    xf = x.float()
    d = xf.shape[-1]
    pad = (-d) % block_size
    if pad:
        xf = F.pad(xf, (0, pad))
    blocks = xf.reshape(*xf.shape[:-1], -1, block_size)
    scale = (blocks.abs().amax(dim=-1, keepdim=True) / _NVFP4_MAX).clamp_min(_EPS)
    normed = (blocks / scale).clamp(-_NVFP4_MAX, _NVFP4_MAX)
    mag = normed.abs()
    levels = xf.new_tensor(_NVFP4_LEVELS)
    idx = (mag.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    q = levels[idx] * normed.sign()
    out: torch.Tensor = (q * scale).flatten(-2)
    if pad:
        out = out[..., :d]
    return out.to(orig_dtype)


def quantize_fp8(x: torch.Tensor) -> torch.Tensor:
    """Symmetric E4M3-style FP8 fake quantization along the last dimension, no gradient.

    Uses `torch.float8_e4m3fn` round-trip when supported on the tensor's device/build, otherwise
    falls back to a symmetric 8-bit dynamic-scale grid (`qmax=127`).
    """
    orig_dtype = x.dtype
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / _FP8_E4M3_MAX).clamp_min(_EPS)
    scaled = (xf / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        try:
            q = scaled.to(torch.float8_e4m3fn).float() * scale
            return q.to(orig_dtype)
        except (RuntimeError, NotImplementedError):
            pass
    # Fallback symmetric 8-bit grid on backends without float8_e4m3fn cast support.
    s8 = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(_EPS)
    return ((xf / s8).round().clamp(-127, 127) * s8).to(orig_dtype)


def fake_quantize_kv(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply straight-through (STE) KV-cache fake quantization (`none`, `fp8`, or `nvfp4`)."""
    if mode == "none":
        return x
    if mode == "nvfp4":
        out: torch.Tensor = _STE.apply(x, quantize_nvfp4)
        return out
    if mode == "fp8":
        out_fp8: torch.Tensor = _STE.apply(x, quantize_fp8)
        return out_fp8
    raise ValueError(f"kv_cache_quant must be one of {KV_QUANT_MODES}, got {mode!r}")


class QuantLinear(nn.Linear):
    """`nn.Linear` whose forward uses fake-quantized weights and optionally 8-bit activations.

    Same Parameters (`weight`, `bias`) and state_dict keys as `nn.Linear`; the bias stays float.
    `mode="none"` leaves the weight float (activation quantization only).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mode: str = "ternary",
        activation_bits: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        check_mode(mode, activation_bits)
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.mode = mode
        self.activation_bits = activation_bits

    def quantized_weight(self) -> torch.Tensor:
        """The weight the forward pass uses (dequantized values, detached)."""
        w = self.weight.detach()
        return w if self.mode == "none" else quantize_weight(w, self.mode)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.mode == "none" else _STE.apply(self.weight, self._quant_weight)
        x = input
        if self.activation_bits:
            x = _STE.apply(x, self._quant_activation)
        return F.linear(x, w, self.bias)

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        return quantize_weight(w, self.mode)

    def _quant_activation(self, x: torch.Tensor) -> torch.Tensor:
        return quantize_activation(x, self.activation_bits)

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str, activation_bits: int = 0) -> QuantLinear:
        """Wrap `linear`'s own Parameters (no copy): the new module is allocated on `meta`."""
        with torch.device("meta"):
            q = cls(
                linear.in_features, linear.out_features, linear.bias is not None, mode,
                activation_bits,
            )  # fmt: skip
        q.weight = linear.weight
        if linear.bias is not None:
            q.bias = linear.bias
        q.train(linear.training)
        return q


def check_mode(mode: str, activation_bits: int) -> None:
    if mode not in WEIGHT_MODES:
        raise ValueError(f"weight_quant must be one of {WEIGHT_MODES}, got {mode!r}")
    if activation_bits not in (0, 8):
        raise ValueError(f"activation_bits must be 0 or 8, got {activation_bits!r}")


def quantize_linears(
    model: nn.Module, mode: str, activation_bits: int = 0, keep_float: tuple[str, ...] = KEEP_FLOAT
) -> nn.Module:
    """Replace each `nn.Linear` under `model.blocks` by a `QuantLinear`, in place; return `model`.

    The Parameters are reused (same objects, same state_dict names), so an optimizer built before
    or after sees the same tensors and a float checkpoint loads. Not converted: the embedding and
    any Linear whose weight is shared with one (the tied head), and Linears whose qualified name
    contains an entry of `keep_float`. `mode="none"` with `activation_bits=0` is a no-op.
    Calling it again re-configures existing QuantLinears.
    """
    check_mode(mode, activation_bits)
    if mode == "none" and activation_bits == 0:
        return model
    shared = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    found = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not name.startswith("blocks."):
            continue
        if id(module.weight) in shared or any(key in name for key in keep_float):
            continue
        found += 1
        if isinstance(module, QuantLinear):
            module.mode, module.activation_bits = mode, activation_bits
            continue
        parent, _, leaf = name.rpartition(".")
        quant = QuantLinear.from_linear(module, mode, activation_bits)
        setattr(model.get_submodule(parent), leaf, quant)
    if not found:
        raise ValueError("no nn.Linear under model.blocks to quantize")
    return model


@torch.no_grad()
def quant_stats(model: nn.Module) -> dict[str, float]:
    """Weights covered by QuantLinear: count, share of exact zeros after quantization, and size.

    `bits` is the idealised packed size of those weights (log2 3 per ternary weight), plus the
    float32 size of everything else, so two models compare at equal parameters but unequal bits.
    """
    layers = [m for m in model.modules() if isinstance(m, QuantLinear) and m.mode != "none"]
    quantized = {id(m.weight) for m in layers}
    zeros = sum(int((m.quantized_weight() == 0).sum()) for m in layers)
    count = sum(m.weight.numel() for m in layers)
    bits = sum(m.weight.numel() * _BITS[m.mode] for m in layers)
    bits += sum(32 * p.numel() for p in model.parameters() if id(p) not in quantized)
    return {"quantized_params": float(count), "zero_fraction": zeros / max(count, 1), "bits": bits}
