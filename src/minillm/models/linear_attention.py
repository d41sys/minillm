"""Gated DeltaNet attention (Yang et al. 2024, arXiv 2412.06464): a constant-size memory per head.

Per head the state S is a (d_v, d_k) matrix. For every token, with L2-normalised q_t and k_t,
decay alpha_t in (0, 1] and write strength beta_t in (0, 1) computed from the input:

    S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
        = alpha_t S_{t-1} + beta_t (v_t - alpha_t S_{t-1} k_t) k_t^T      (same thing, expanded)
    o_t = S_t q_t                                                        (reads the NEW state)

alpha_t = exp(-exp(A_log) * softplus(a_t + dt_bias)) with a_t a per-head linear map of x_t;
beta_t = sigmoid(b_t). The head output is RMS-normalised and gated by silu(W_g x_t) before the
output projection. Note alpha decays only the old memory: the new write is not decayed.

Cost per token per layer (multiply-adds counted as 2 FLOPs, d = d_model, H heads, e = d / H):
    projections  2 * (5 d^2 + 2 d H)           q, k, v, gate, out, then alpha/beta logits
    recurrence   about 7 H e^2 = 7 d e         decay e^2, S k 2e^2, rank-one write 2e^2, S q 2e^2
    dense attention, for comparison: projections 8 d^2 and 4 d T/2 for the score and value
    products at average context T/2. The recurrence does not grow with T, but at this repo's
    scale (d = 256..512, T <= 1024) it is not cheaper than attention. It is T sequential
    Python steps, so wall clock is much worse than dense; no speedup is claimed.
Parameters: 5 d^2 + 2 d H + 2 H + e (+ biases), against 4 d^2 for dense MHA: the layer is larger.

Limitations: pure-PyTorch sequential scan (no chunkwise-parallel WY form, no kernel); no short
convolution on q/k/v and no position encoding (the recurrence is order-aware); no grouped-query
heads; causal only. Autograd keeps one (B, H, e, e) state per step, so training scans the
sequence in `chunk_size` pieces under activation checkpointing: peak memory holds one state per
chunk boundary plus one chunk, at the price of running each scan twice.

Decode cache: {"S": (B, H, e, e) float32, "position": CPU int64 scalar tensor, tokens consumed}.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from minillm.models.model import LayerCache, LLMConfig


def delta_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the gated delta rule over T steps. q, k, v: (B, H, T, e); alpha, beta: (B, H, T);
    state: (B, H, e, e) as (d_v, d_k). Returns outputs (B, H, T, e) and the final state."""
    outs = []
    for j in range(q.size(2)):
        kj = k[:, :, j].unsqueeze(-1)  # (B, H, d_k, 1)
        state = state * alpha[:, :, j, None, None]
        pred = state @ kj  # what the decayed memory returns for key k_j: (B, H, d_v, 1)
        state = state + (beta[:, :, j, None, None] * (v[:, :, j].unsqueeze(-1) - pred)) * kj.mT
        outs.append((state @ q[:, :, j].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outs, dim=2), state


class GatedDeltaAttention(nn.Module):
    """Gated DeltaNet token mixer with the dense attention's width: H heads of size d_model / H."""

    def __init__(self, config: LLMConfig, chunk_size: int = 64) -> None:
        super().__init__()
        if not config.causal:
            raise ValueError("gated delta attention is causal; causal=False is unsupported")
        if config.num_kv_heads not in (0, config.num_heads):
            raise ValueError("gated delta attention does not support grouped-query attention")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.chunk_size = chunk_size

        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)  # q, k, v
        self.c_gate = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.ab_proj = nn.Linear(config.d_model, 2 * config.num_heads, bias=False)  # alpha, beta
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.out_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Deterministic per-head spread: A in [1, 16], dt = softplus(dt_bias) in [1e-3, 1e-1], so
        # the initial per-token decay alpha ranges from near 1 (long memory) to about 0.2.
        h = config.num_heads
        self.A_log = nn.Parameter(torch.linspace(1.0, 16.0, h).log())
        dt = torch.logspace(-3, -1, h)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        b, t, c = x.size()
        h, e = self.num_heads, self.head_dim
        q, k, v = (z.view(b, t, h, e).transpose(1, 2) for z in self.c_attn(x).split(c, dim=-1))
        a, beta = self.ab_proj(x).float().chunk(2, dim=-1)
        decay = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())
        alpha, beta = decay.exp().transpose(1, 2), beta.sigmoid().transpose(1, 2)  # (B, H, T)

        warm = cache is not None and "S" in cache
        position = int(cache["position"]) if cache is not None and warm else 0
        with torch.autocast(x.device.type, enabled=False):  # the state stays float32
            q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
            v = v.float()
            state = cache["S"] if cache is not None and warm else x.new_zeros(b, h, e, e).float()
            outs = []
            for s in range(0, t, self.chunk_size):
                sl = slice(s, s + self.chunk_size)
                args = (q[:, :, sl], k[:, :, sl], v[:, :, sl], alpha[:, :, sl], beta[:, :, sl])
                if torch.is_grad_enabled() and (q.requires_grad or state.requires_grad):
                    o, state = checkpoint(delta_scan, *args, state, use_reentrant=False)
                else:
                    o, state = delta_scan(*args, state)
                outs.append(o)
        if cache is not None:
            cache["S"] = state
            cache["position"] = torch.tensor(position + t, dtype=torch.long)

        o = torch.cat(outs, dim=2).transpose(1, 2).to(x.dtype)  # (B, T, H, e)
        o = self.out_norm(o) * F.silu(self.c_gate(x).view(b, t, h, e))
        result: torch.Tensor = self.resid_dropout(self.c_proj(o.reshape(b, t, c)))
        return result
