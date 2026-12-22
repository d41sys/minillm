"""Differential attention (Ye et al. 2024, arXiv 2410.05258) at the dense layer's parameter count.

Each of the H/2 heads owns two query/key maps of size e = d_model / H and a value of size 2e:

    out = (softmax(q1 k1^T / sqrt(e)) - lambda * softmax(q2 k2^T / sqrt(e))) v
    lambda = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init
    head output = RMSNorm_2e(out) * (1 - lambda_init)

The two softmaxes are taken separately, each over its own causal (or full) mask; the subtraction
happens after them, never on the logits. Head pairs are adjacent in the projection, as in the
reference code: q is viewed (B, T, H/2, 2, e). lambda_init = 0.8 - 0.6 exp(-0.3 * layer_idx) with
a 0-based layer index; without a layer index it is 0.8, the depth limit of that schedule.

Parameters equal dense MHA (c_attn d x 3d, c_proj d x d) plus 4e lambda parameters and a 2e
RMSNorm weight. Per token at context T (2 FLOPs per multiply-add): both score maps cost
H e T * 2 FLOPs together, the combined map times V (width 2e, H/2 heads) another 2 H e T, equal
to dense attention's 4 d T in total, plus a second softmax. The `use_sdpa` path calls the fused
kernel once per map (two value products), so it costs about 1.5x the dense matmul FLOPs. Its value
width (2e) differs from the key width (e); PyTorch picks a backend that accepts that, possibly
the slower math one.

Limitations: no grouped-query attention (num_kv_heads must be 0 or num_heads), num_heads must be
even, the caching keeps both maps' keys (2e per head, the same bytes as dense), and the mask is
built per call rather than stored. Exploratory comparator: no claim that it beats or ties dense.

Decode cache: {"k": (B, H/2, T, 2e) the two key maps concatenated (rotated if rope),
"v": (B, H/2, T, 2e)}; the dense layers' `cache["k"].size(2)` position convention holds.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from minillm.models.model import LayerCache, LLMConfig


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)  # half-split layout, same as model.apply_rope
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class DifferentialAttention(nn.Module):
    """Two-map softmax attention with a learned lambda and per-head RMS normalisation."""

    def __init__(self, config: LLMConfig, layer_idx: int | None = None) -> None:
        super().__init__()
        if config.num_heads % 2:
            raise ValueError("differential attention needs an even num_heads (heads hold 2 maps)")
        if config.num_kv_heads not in (0, config.num_heads):
            raise ValueError("differential attention does not support grouped-query attention")
        self.heads = config.num_heads // 2
        self.head_dim = config.d_model // config.num_heads  # per-map q/k width; v is twice this
        self.causal = config.causal
        self.use_sdpa = config.use_sdpa
        self.dropout_p = config.dropout
        self.lambda_init = 0.8 if layer_idx is None else 0.8 - 0.6 * math.exp(-0.3 * layer_idx)

        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.lambda_q1, self.lambda_k1, self.lambda_q2, self.lambda_k2 = (
            nn.Parameter(torch.randn(self.head_dim) * 0.1) for _ in range(4)
        )
        self.subln = nn.RMSNorm(2 * self.head_dim, eps=1e-5)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.rope = config.pos_encoding == "rope"
        if self.rope:
            inv_freq = 10000.0 ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim)
            angles = torch.outer(torch.arange(config.context_length).float(), inv_freq)
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def lam(self) -> torch.Tensor:
        """The scalar lambda, in at least float32 (bf16/fp16 parameters are upcast)."""
        dt = torch.promote_types(self.lambda_q1.dtype, torch.float32)
        l1 = (self.lambda_q1.to(dt) * self.lambda_k1.to(dt)).sum().exp()
        l2 = (self.lambda_q2.to(dt) * self.lambda_k2.to(dt)).sum().exp()
        return l1 - l2 + self.lambda_init

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        b, t, c = x.size()
        if cache is not None and not self.causal:
            raise ValueError("a decode cache needs causal attention")
        q, k, v = self.c_attn(x).split(c, dim=-1)
        # (B, T, H/2, 2, e) -> two (B, H/2, T, e) maps; v is (B, H/2, T, 2e)
        q = q.view(b, t, self.heads, 2, self.head_dim).permute(3, 0, 2, 1, 4)
        k = k.view(b, t, self.heads, 2, self.head_dim).permute(3, 0, 2, 1, 4)
        v = v.view(b, t, self.heads, 2 * self.head_dim).transpose(1, 2)

        start = cache["k"].size(2) if cache else 0  # new tokens sit at start .. start+t-1
        if self.rope:
            rope_cos: torch.Tensor = self.rope_cos  # type: ignore[assignment]
            rope_sin: torch.Tensor = self.rope_sin  # type: ignore[assignment]
            cos, sin = rope_cos[start : start + t], rope_sin[start : start + t]
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        k = torch.cat((k[0], k[1]), dim=-1)  # cache both key maps together
        if cache is not None:
            if start:
                k = torch.cat((cache["k"], k), dim=2)
                v = torch.cat((cache["v"], v), dim=2)
            cache["k"], cache["v"] = k, v
        k1, k2 = k.chunk(2, dim=-1)

        mask = torch.ones(t, start + t, dtype=torch.bool, device=x.device).tril(start)
        lam = self.lam().to(x.dtype)
        mps_dropout = self.training and self.dropout_p > 0 and x.device.type == "mps"
        if self.use_sdpa and not mps_dropout:
            drop = self.dropout_p if self.training else 0.0
            first = self.causal and start == 0  # is_causal covers the square case
            amask = mask if self.causal and start else None

            def sdpa(qi: torch.Tensor, ki: torch.Tensor) -> torch.Tensor:
                return F.scaled_dot_product_attention(
                    qi, ki, v, attn_mask=amask, dropout_p=drop, is_causal=first
                )

            out = sdpa(q[0], k1) - lam * sdpa(q[1], k2)
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            maps = []
            for qi, ki in ((q[0], k1), (q[1], k2)):
                scores = torch.matmul(qi, ki.transpose(-2, -1)) * scale
                if self.causal:
                    scores = scores.masked_fill(~mask, float("-inf"))
                maps.append(self.attn_dropout(F.softmax(scores, dim=-1)))
            out = torch.matmul(maps[0] - lam * maps[1], v)

        out = self.subln(out) * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).reshape(b, t, c)
        result: torch.Tensor = self.resid_dropout(self.c_proj(out))
        return result
