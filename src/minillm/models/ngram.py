"""Hashed bigram and trigram embeddings (DeepSeek Engram / Qwen4 PLE, arXiv 2601.07372).

Row for the n-gram ending at t: Horner hash h = (h * M + id + 1) mod (2^31 - 1) over the
n ids, then (h * SALT) mod buckets. Every product stays below 2^62, so int64 never overflows
for ids < 2^31 and the rows are identical on every device. Distinct n-grams may collide;
collisions are deterministic. Positions without n-1 earlier ids contribute exactly zero.

Two modes:
- `gated=False` (default): plain additive table lookup `table2 + table3` (zero matmul FLOPs).
- `gated=True` (Qwen4 PLE / Engram): context-dependent scalar gate `g = sigmoid(q(h) . k(m) /
  sqrt(d))` with RMS-normalised q/k, followed by a short causal depthwise Conv1d over the gated
  value `g * v(m)` and a residual `c + silu(RMSNorm(c))` output, with exact streaming conv state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

PRIME = 2**31 - 1
MULTIPLIERS = (1_000_003, 1_103_515_245)  # bigram, trigram; each < 2^31
SALTS = (2_654_435_761 % PRIME, 40_503)
MAX_VOCAB = 2**31 - 1


def hash_rows(
    tokens: Sequence[torch.Tensor], multiplier: int, salt: int, buckets: int
) -> torch.Tensor:
    """Table rows for the n-gram (tokens[0], ..., tokens[-1]); int64 ids in [0, 2^31 - 1)."""
    h = tokens[0] + 1
    for t in tokens[1:]:
        h = (h * multiplier + t + 1) % PRIME
    return (h * salt) % buckets


class NgramEmbedding(nn.Module):
    """Hashed bigram+trigram table with optional Qwen4-style gate + causal depthwise conv."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        buckets: int,
        gated: bool = False,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        if not 1 <= vocab_size <= MAX_VOCAB or d_model < 1 or buckets < 1:
            raise ValueError("need 1 <= vocab_size < 2^31, d_model >= 1, buckets >= 1")
        if conv_kernel < 1:
            raise ValueError(f"conv_kernel must be >= 1, got {conv_kernel}")
        self.d_model = d_model
        self.buckets = buckets
        self.gated = gated
        self.conv_kernel = conv_kernel
        self.bigram = nn.Embedding(buckets, d_model)
        self.trigram = nn.Embedding(buckets, d_model)
        for table in (self.bigram, self.trigram):
            nn.init.normal_(table.weight, std=0.02)

        self.q_proj: nn.Linear | None = None
        self.k_proj: nn.Linear | None = None
        self.v_proj: nn.Linear | None = None
        self.conv: nn.Conv1d | None = None
        self.conv_norm: nn.RMSNorm | None = None
        if gated:
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.conv = nn.Conv1d(
                d_model, d_model, kernel_size=conv_kernel, groups=d_model, bias=False
            )
            self.conv_norm = nn.RMSNorm(d_model, eps=1e-5)

    def lookup(self, ids: torch.Tensor, prefix: torch.Tensor | None = None) -> torch.Tensor:
        """Raw additive lookup: table2[hash(id[t-1], id[t])] + table3[hash(id[t-2..t])]."""
        if ids.dim() != 2 or ids.dtype.is_floating_point or ids.dtype == torch.bool:
            raise ValueError(f"ids must be integer (B, T), got {ids.dtype} {tuple(ids.shape)}")
        ids = ids.long()
        p = 0
        if prefix is not None:
            if prefix.dim() != 2 or prefix.shape[0] != ids.shape[0] or prefix.shape[1] > 2:
                raise ValueError(f"prefix must be (B, <= 2), got {tuple(prefix.shape)}")
            if prefix.dtype.is_floating_point or prefix.dtype == torch.bool:
                raise ValueError(f"prefix must be integer, got {prefix.dtype}")
            p = prefix.shape[1]
            ids_all = torch.cat([prefix.long(), ids], dim=1)
        else:
            ids_all = ids
        t = ids.shape[1]
        padded = F.pad(ids_all, (2 - p, 0))  # (B, T + 2); padded slots are masked below
        cur, prev, prev2 = padded[:, 2:], padded[:, 1:-1], padded[:, :-2]
        rows2 = hash_rows((prev, cur), MULTIPLIERS[0], SALTS[0], self.buckets)
        rows3 = hash_rows((prev2, prev, cur), MULTIPLIERS[1], SALTS[1], self.buckets)
        skip2, skip3 = min(max(1 - p, 0), t), min(2 - p, t)  # positions lacking history
        out2 = F.pad(self.bigram(rows2[:, skip2:]), (0, 0, skip2, 0))
        return out2 + F.pad(self.trigram(rows3[:, skip3:]), (0, 0, skip3, 0))

    def forward_gated(
        self,
        ids: torch.Tensor,
        hidden: torch.Tensor,
        prefix: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Qwen4 PLE gated + causal depthwise conv forward, returning `(out, next_conv_state)`."""
        assert (
            self.q_proj is not None
            and self.k_proj is not None
            and self.v_proj is not None
            and self.conv is not None
            and self.conv_norm is not None
        )
        raw = self.lookup(ids, prefix)
        h_ref = hidden.mean(dim=2) if hidden.dim() == 4 else hidden
        q = F.rms_norm(self.q_proj(h_ref), (self.d_model,))
        k = F.rms_norm(self.k_proj(raw), (self.d_model,))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        gated_val = (gate * self.v_proj(raw)).transpose(1, 2)  # (B, D, T)

        pad_len = self.conv_kernel - 1
        if pad_len > 0:
            if conv_state is None:
                conv_state = gated_val.new_zeros(gated_val.size(0), self.d_model, pad_len)
            conv_in = torch.cat((conv_state, gated_val), dim=2)
            next_state: torch.Tensor | None = conv_in[:, :, -pad_len:]
        else:
            conv_in = gated_val
            next_state = None

        conv_out = self.conv(conv_in).transpose(1, 2)  # (B, T, D)
        out = conv_out + F.silu(self.conv_norm(conv_out))
        return out, next_state

    def forward(
        self,
        ids: torch.Tensor,
        prefix: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """ids (B, T) in [0, vocab_size); prefix (B, p <= 2) are the p ids just before ids[:, 0]."""
        if self.gated:
            if hidden is None:
                raise ValueError("gated NgramEmbedding requires the current hidden state")
            return self.forward_gated(ids, hidden, prefix)[0]
        return self.lookup(ids, prefix)
