"""Feed-forward blocks (GELU/SwiGLU/ReLU^2), Sparse MoE, HyperConnections, and MTP heads."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.models.config import LLMConfig
from minillm.models.residual import GatedResidual


class FeedForward(nn.Module):
    """Position-wise feed-forward network: GELU (GPT-2) or SwiGLU (`mlp_type`)."""

    def __init__(self, config: LLMConfig, d_ff: int | None = None) -> None:
        super().__init__()
        d_ff = d_ff or config.d_ff or 4 * config.d_model
        self.swiglu = config.mlp_type == "swiglu"
        self.relu2 = config.mlp_type == "relu2"
        # SwiGLU: one matrix makes gate and up side by side
        self.c_fc = nn.Linear(config.d_model, (2 if self.swiglu else 1) * d_ff, bias=config.bias)
        self.c_proj = nn.Linear(d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        if self.swiglu:
            gate, up = h.chunk(2, dim=-1)
            h = F.silu(gate) * up
        elif self.relu2:
            h = F.relu(h).square()  # modded-nanogpt's ReLU^2
        else:
            h = F.gelu(h, approximate="tanh")
        h = self.c_proj(h)
        result: torch.Tensor = self.dropout(h)
        return result


class MoEFeedForward(nn.Module):
    """DeepSeekMoE FFN (DeepSeek-V4 report section 2.1): shared experts plus routed experts.

    Affinity is sqrt(softplus(logit)); each token takes the top-k routed experts by
    affinity + `route_bias` and mixes them with the normalized affinities. Aux-loss-free
    balancing: in training, `route_bias` (a buffer, used only for selection, never in the
    gradient) moves by gamma * sign(mean load - load) per expert. A small sequence-wise
    balance loss is left in `balance_loss` for `LLMModel` to add. Experts are looped over,
    which is fine for a handful of toy experts.
    """

    route_bias: torch.Tensor  # buffer

    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        self.top_k, self.gamma = config.moe_top_k, config.moe_bias_rate
        self.alpha = config.moe_balance_alpha
        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        self.experts = nn.ModuleList(
            FeedForward(config, config.moe_d_ff) for _ in range(config.n_experts)
        )
        self.shared = nn.ModuleList(
            FeedForward(config, config.moe_d_ff) for _ in range(config.n_shared_experts)
        )
        self.register_buffer("route_bias", torch.zeros(config.n_experts))
        self.balance_loss = torch.zeros(())
        self.last_load = torch.zeros(config.n_experts)  # tokens per expert in the last forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.size()
        flat = x.reshape(-1, d)
        n_experts = len(self.experts)
        affinity = F.softplus(self.router(flat).float()).sqrt()  # (N, E)
        top = (affinity + self.route_bias).topk(self.top_k, dim=-1).indices  # (N, k)
        gate = affinity.gather(1, top)
        gate = gate / gate.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for expert in self.shared:
            out = out + expert(flat)
        for i, expert in enumerate(self.experts):
            rows, slot = (top == i).nonzero(as_tuple=True)
            if rows.numel():
                y = expert(flat[rows]) * gate[rows, slot, None]
                out = out.index_add(0, rows, y.to(out.dtype))

        if self.training:
            chosen = F.one_hot(top, n_experts).sum(dim=1)  # (N, E) 1 where selected
            load = chosen.sum(dim=0).float()
            self.last_load = load
            with torch.no_grad():
                self.route_bias.add_(self.gamma * torch.sign(load.mean() - load))
            frac = chosen.view(b, t, -1).float().mean(dim=1) * n_experts / self.top_k  # (B, E)
            prob = (affinity / affinity.sum(dim=-1, keepdim=True)).view(b, t, -1).mean(dim=1)
            self.balance_loss = self.alpha * (frac * prob).sum(dim=-1).mean()
        return out.view(b, t, d)


def sinkhorn(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Project (..., n, n) logits to doubly stochastic matrices: exp, then alternately
    normalize columns and rows (DeepSeek-V4 report eq. 8). Rows sum to 1 exactly; columns
    converge as `iters` grows."""
    logits = logits.float()
    m = (logits - logits.amax(dim=(-2, -1), keepdim=True)).exp()  # shift is a no-op after norm
    for _ in range(iters):
        m = m / m.sum(dim=-2, keepdim=True)
        m = m / m.sum(dim=-1, keepdim=True)
    return m


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connection (DeepSeek-V4 report section 2.2).

    The residual is n streams X (B, T, n, d). One layer F updates it as
    X' = B X + C F(A X): A = sigmoid and C = 2 sigmoid are non-negative and bounded; B is
    doubly stochastic (Sinkhorn), so mixing the streams cannot amplify them. A, B, C are
    a static bias plus a small, gated, input-dependent term (eqs. 3-7). Initialized so that
    equal streams stay equal and F's output is added to each stream, like a plain residual.
    """

    def __init__(self, d_model: int, n: int, iters: int) -> None:
        super().__init__()
        self.n, self.iters = n, iters
        self.dyn = nn.Linear(n * d_model, n * n + 2 * n, bias=False)  # W_res, W_pre, W_post
        self.alpha = nn.Parameter(torch.full((3,), 0.01))  # gates of res, pre, post
        self.s_res = nn.Parameter(2.0 * torch.eye(n).flatten())  # near-identity mixing
        self.s_pre = nn.Parameter(torch.full((n,), math.log(1.0 / max(n - 1, 1e-9))))  # A = 1/n
        self.s_post = nn.Parameter(torch.zeros(n))  # C = 1

    def maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A (B,T,n), B (B,T,n,n) doubly stochastic, C (B,T,n) for X (B,T,n,d)."""
        flat = x.flatten(2)
        flat = flat * torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)  # RMSNorm
        res, pre, post = self.dyn(flat).split((self.n * self.n, self.n, self.n), dim=-1)
        a = torch.sigmoid(self.alpha[1] * pre + self.s_pre)
        c = 2.0 * torch.sigmoid(self.alpha[2] * post + self.s_post)
        b = sinkhorn((self.alpha[0] * res + self.s_res).unflatten(-1, (self.n, self.n)), self.iters)
        return a, b, c

    def forward(
        self, x: torch.Tensor, layer: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        a, b, c = self.maps(x)
        y = layer((a.unsqueeze(-1) * x).sum(dim=2))
        return b.to(x.dtype) @ x + c.unsqueeze(-1) * y.unsqueeze(2)


def make_residual(config: LLMConfig) -> nn.Module:
    """Per-sublayer multi-stream residual: mHC (default) or the Qwen-style gated residual."""
    if config.residual_type == "gated":
        return GatedResidual(config.d_model, config.hc_streams)
    return HyperConnection(config.d_model, config.hc_streams, config.hc_sinkhorn_iters)
