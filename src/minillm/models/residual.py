"""Residual variants: Qwen3.8 Gated Residual (simplified) and Kimi Attention Residuals.

Qwen3.8 report (eqs. 30 to 34, read via docs/study): n streams R_i, read x = 1/n sum_i G_i R^_i
with R^ the RMS-normalised stream and G a sigmoid of a small bottleneck MLP over vec(R^),
write R_i <- R_i + s_i F(x). GatedResidual is a labelled SIMPLIFICATION, not the verbatim
hidden formula: G and s are per-stream scalars per token (not per channel), there is no
stream-mixing matrix (the report says it "adds little"), and read/write gates are 2 sigmoid
so a zero-initialised head gives exactly gate 1.

Attention Residuals (arXiv 2603.15031): h_l = sum_{i<l} softmax_i(w_l . RMSNorm(v_i)) v_i,
one zero-initialised vector w_l per layer, so the start is a uniform average of the history.
"""

from collections.abc import Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6


def rms_normalize(x: torch.Tensor) -> torch.Tensor:
    """RMS-normalise the last dim in float32, return in the input dtype (no parameters)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + EPS)).to(x.dtype)


class GatedResidual(nn.Module):
    """n residual streams (B, T, n, D): sigmoid read and write gates from the normalised streams.

    x = mean_i g_read_i R^_i feeds F; R_i <- R_i + g_write_i F(x). Gates are 2 sigmoid(.) from
    silu(W_d vec(R^)) through W_u. W_u and its bias start at zero, so every gate is exactly 1:
    the branch gets its full gradient at the first step (the gates' own derivative is
    nonzero too), and W_d only starts learning once W_u has moved off zero.
    Parameters per layer: n D H + 2 n H + 2 n with H = max(D // 8, 8). Extra FLOPs per token:
    about 2 n D H + 4 n H for the gate MLP plus O(n D) for normalisation and mixing.
    """

    def __init__(self, d_model: int, streams: int) -> None:
        super().__init__()
        if d_model < 1 or streams < 2:
            raise ValueError(f"need d_model >= 1 and streams >= 2, got {d_model}, {streams}")
        self.d_model, self.streams = d_model, streams
        hidden = max(d_model // 8, 8)
        self.down = nn.Linear(streams * d_model, hidden, bias=False)
        self.up = nn.Linear(hidden, 2 * streams)  # read gates, then write gates
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        if x.dim() != 4 or x.shape[2:] != (self.streams, self.d_model):
            raise ValueError(
                f"streams must be (B, T, {self.streams}, {self.d_model}), got {tuple(x.shape)}"
            )
        normed = rms_normalize(x)
        gates = 2.0 * torch.sigmoid(self.up(F.silu(self.down(normed.flatten(2)))))
        read, write = gates[..., : self.streams], gates[..., self.streams :]
        y = fn(torch.einsum("btn,btnd->btd", read, normed) / self.streams)
        want = x.shape[:2] + x.shape[3:]
        if y.shape != want:
            raise ValueError(f"fn must return {tuple(want)}, got {tuple(y.shape)}")
        return x + write.unsqueeze(-1) * y.unsqueeze(2)


class AttentionResidual(nn.Module):
    """Softmax over depth of earlier layer outputs: keys RMS-normalised, values raw.

    Parameters: D (one read vector). Cost per call with L history entries: about 4 L D FLOPs
    per token; history tensors are read in place, never stacked or copied.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(self, history: Sequence[torch.Tensor]) -> torch.Tensor:
        if not history:
            raise ValueError("history must hold at least the embedding output")
        shape = history[0].shape
        if len(shape) != 3 or shape[-1] != self.d_model:
            raise ValueError(f"history entries must be (B, T, {self.d_model}), got {tuple(shape)}")
        if any(v.shape != shape for v in history):
            raise ValueError("history entries must share one shape")
        q = self.query.float()
        scores = []
        for v in history:  # key = RMSNorm(v); the dot with q is done before normalising
            vf = v.float()
            scores.append((vf @ q) * torch.rsqrt(vf.square().mean(dim=-1) + EPS))
        alpha = torch.softmax(torch.stack(scores), dim=0)  # (L, B, T), float32
        out = history[0] * alpha[0].unsqueeze(-1).to(history[0].dtype)
        for i in range(1, len(history)):
            out = out + history[i] * alpha[i].unsqueeze(-1).to(history[i].dtype)
        return out
