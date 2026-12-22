"""Qwen Sparse Attention (QSA, Qwen3.8-Flash-Next / Qwen4): 4-token micro-block sparse attention.

Every completed micro-block of `qsa_block` (default 4) tokens averages its RoPE-rotated indexer
keys into one compressed block key. A lightweight Multi-Query Attention (MQA) indexer scores all
strictly prior completed blocks `b < pos // m`:

    I_{t, b} = sum_h w_{t, h} * ReLU(q_{t, h} . k_block_b)

Each query attends to all raw keys/values inside the top-`qsa_topk` blocks plus a causal local
window (and any tokens in the current incomplete block). Optional NVFP4 / FP8 fake quantization
(STE) quantizes the attention K/V cache (and optionally FP8 on the indexer block keys).

Two-stage dense-to-sparse conversion (`qsa_mode`):
- `"dense"`: full causal dense attention (e.g. Stage 1 base pretraining).
- `"indexer"`: full causal dense attention for the forward output, while computing the KL
  divergence `KL(sg(a_hat) || softmax(I))` against the dense attention's per-block mass
  distribution (Stage 2a: freeze backbone, train only `qsa_indexer_*`).
- `"sparse"` (default): discrete top-k micro-block sparse attention, with optional joint KL
  distillation anchor when `qsa_kl_weight > 0` (Stage 2b sparse adaptation).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.quantization import check_kv_mode, fake_quantize_kv

if TYPE_CHECKING:
    from minigpt.model import GPTConfig, LayerCache

QSA_MODES = ("sparse", "indexer", "dense")


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate (..., T, D) by per-position angles (..., T, D/2), half-split layout."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class QwenSparseAttention(nn.Module):
    """Qwen4 QSA layer with identical `c_attn`/`c_proj` layout to `CausalSelfAttention`."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if not config.causal:
            raise ValueError("qsa attention is causal; causal=False is unsupported")
        if config.qsa_block < 1 or config.qsa_topk < 1 or config.qsa_window < 1:
            raise ValueError("need qsa_block, qsa_topk, qsa_window >= 1")
        if config.qsa_index_heads < 1 or config.qsa_index_dim < 2:
            raise ValueError("need qsa_index_heads >= 1 and qsa_index_dim >= 2")
        if config.pos_encoding == "rope" and config.qsa_index_dim % 2 != 0:
            raise ValueError("qsa_index_dim must be even when pos_encoding='rope'")
        check_kv_mode(config.kv_cache_quant)

        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.kv_heads = config.num_kv_heads or config.num_heads
        self.kv_dim = self.kv_heads * self.head_dim
        self.dropout_p = config.dropout
        self.qk_norm = config.qk_norm
        self.kv_cache_quant = config.kv_cache_quant

        self.block_size = config.qsa_block
        self.topk = config.qsa_topk
        self.window = config.qsa_window
        self.index_heads = config.qsa_index_heads
        self.index_dim = config.qsa_index_dim
        self.indexer_fp8 = config.qsa_indexer_fp8
        self.kl_weight = config.qsa_kl_weight

        # Identical core projections to CausalSelfAttention so dense -> QSA migration is exact.
        self.c_attn = nn.Linear(config.d_model, config.d_model + 2 * self.kv_dim, bias=config.bias)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lightweight MQA indexer: `index_heads` queries, 1 shared key head, per-head weights.
        self.qsa_indexer_q = nn.Linear(
            config.d_model, self.index_heads * self.index_dim, bias=False
        )
        self.qsa_indexer_k = nn.Linear(config.d_model, self.index_dim, bias=False)
        self.qsa_indexer_w = nn.Linear(config.d_model, self.index_heads, bias=False)

        self.rope = config.pos_encoding == "rope"
        if self.rope:
            positions = torch.arange(config.context_length).float()
            inv_freq = config.rope_theta ** (
                -torch.arange(0, self.head_dim, 2).float() / self.head_dim
            )
            angles = torch.outer(positions, inv_freq)
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)

            idx_inv = config.rope_theta ** (
                -torch.arange(0, self.index_dim, 2).float() / self.index_dim
            )
            idx_angles = torch.outer(positions, idx_inv)
            self.register_buffer("qsa_indexer_cos", idx_angles.cos(), persistent=False)
            self.register_buffer("qsa_indexer_sin", idx_angles.sin(), persistent=False)

        # Runtime execution mode ("sparse" | "indexer" | "dense") and last-step telemetry.
        self.qsa_mode: str = "sparse"
        self.record_metrics: bool = False
        self.last_kl_loss: torch.Tensor | None = None
        self.last_topk_recall: torch.Tensor | None = None

    def set_mode(self, mode: str) -> None:
        if mode not in QSA_MODES:
            raise ValueError(f"qsa_mode must be one of {QSA_MODES}, got {mode!r}")
        self.qsa_mode = mode

    def _update_indexer_blocks(
        self, x: torch.Tensor, start: int, cache: LayerCache
    ) -> torch.Tensor | None:
        """Project, RoPE-rotate, and average completed `block_size`-token indexer keys."""
        b, t, _ = x.size()
        ik = F.rms_norm(self.qsa_indexer_k(x), (self.index_dim,))
        if self.rope:
            icos: torch.Tensor = self.qsa_indexer_cos  # type: ignore[assignment]
            isin: torch.Tensor = self.qsa_indexer_sin  # type: ignore[assignment]
            ik = _apply_rope(ik.float(), icos[start : start + t], isin[start : start + t]).to(
                ik.dtype
            )
        pending = torch.cat((cache["qsa_pending"], ik), dim=1) if "qsa_pending" in cache else ik
        n_done = pending.size(1) // self.block_size
        done_tokens = n_done * self.block_size
        cache["qsa_pending"] = pending[:, done_tokens:]
        if n_done > 0:
            new_blocks = pending[:, :done_tokens].view(b, n_done, self.block_size, self.index_dim)
            block_k = new_blocks.mean(dim=2)
            if self.indexer_fp8:
                block_k = fake_quantize_kv(block_k, "fp8")
            cache["qsa_block_k"] = (
                torch.cat((cache["qsa_block_k"], block_k), dim=1)
                if "qsa_block_k" in cache
                else block_k
            )
        return cache.get("qsa_block_k")

    def _indexer_scores(
        self, x: torch.Tensor, start: int, block_k: torch.Tensor
    ) -> torch.Tensor:
        """MQA indexer score `sum_h w_{t,h} ReLU(q_{t,h} . k_block_b)`: (B, T, N_blocks) float32."""
        b, t, _ = x.size()
        iq = self.qsa_indexer_q(x).view(b, t, self.index_heads, self.index_dim)
        iq = F.rms_norm(iq, (self.index_dim,))
        if self.rope:
            icos: torch.Tensor = self.qsa_indexer_cos  # type: ignore[assignment]
            isin: torch.Tensor = self.qsa_indexer_sin  # type: ignore[assignment]
            cos = icos[start : start + t].unsqueeze(1)  # (T, 1, index_dim/2)
            sin = isin[start : start + t].unsqueeze(1)
            iq = _apply_rope(iq.float(), cos, sin).to(iq.dtype)
        iw = self.qsa_indexer_w(x).float()  # (B, T, H_idx)
        hits = F.relu(torch.einsum("bthc,bnc->bthn", iq.float(), block_k.float()))
        return torch.einsum("bth,bthn->btn", iw, hits)

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        local_cache: LayerCache = {} if cache is None else cache
        b, t, c = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split([c, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q, k = F.rms_norm(q, (self.head_dim,)), F.rms_norm(k, (self.head_dim,))

        start = local_cache["k"].size(2) if "k" in local_cache else 0
        if self.rope:
            rope_cos: torch.Tensor = self.rope_cos  # type: ignore[assignment]
            rope_sin: torch.Tensor = self.rope_sin  # type: ignore[assignment]
            cos, sin = rope_cos[start : start + t], rope_sin[start : start + t]
            q = _apply_rope(q.float(), cos, sin).to(v.dtype)
            k = _apply_rope(k.float(), cos, sin).to(v.dtype)

        if self.kv_cache_quant != "none":
            k = fake_quantize_kv(k, self.kv_cache_quant)
            v = fake_quantize_kv(v, self.kv_cache_quant)

        if start:
            k = torch.cat((local_cache["k"], k), dim=2)
            v = torch.cat((local_cache["v"], v), dim=2)
        local_cache["k"], local_cache["v"] = k, v

        k_exp = (
            k.repeat_interleave(self.num_heads // self.kv_heads, dim=1)
            if self.kv_heads != self.num_heads
            else k
        )
        v_exp = (
            v.repeat_interleave(self.num_heads // self.kv_heads, dim=1)
            if self.kv_heads != self.num_heads
            else v
        )

        total_len = start + t
        pos = torch.arange(start, start + t, device=x.device)
        key_pos = torch.arange(0, total_len, device=x.device)
        causal = key_pos[None, :] <= pos[:, None]  # (T, L)
        scale = 1.0 / math.sqrt(self.head_dim)

        self.last_kl_loss = None
        self.last_topk_recall = None

        need_indexer = self.qsa_mode != "dense" or self.record_metrics
        block_k = self._update_indexer_blocks(x, start, local_cache) if need_indexer else None
        n_blocks = block_k.size(1) if block_k is not None else 0

        # Active local window + incomplete current block tokens are always visible.
        cur_block_start = (pos // self.block_size) * self.block_size
        local_mask = causal & (
            (pos[:, None] - key_pos[None, :] < self.window)
            | (key_pos[None, :] >= cur_block_start[:, None])
        )

        chosen_blocks: torch.Tensor | None = None
        allowed_blocks: torch.Tensor | None = None
        masked_idx: torch.Tensor | None = None
        if need_indexer and n_blocks > 0 and block_k is not None:
            idx_scores = self._indexer_scores(x, start, block_k)  # (B, T, N_blocks)
            allowed_blocks = (
                torch.arange(n_blocks, device=x.device)[None, :]
                < (pos // self.block_size)[:, None]
            )
            masked_idx = idx_scores.masked_fill(~allowed_blocks.unsqueeze(0), float("-inf"))
            # Stable sort prevents ReLU-0 tie nondeterminism across cached/uncached shapes.
            top_b = masked_idx.argsort(dim=-1, descending=True, stable=True)[
                ..., : min(self.topk, n_blocks)
            ]
            chosen_blocks = (
                torch.zeros_like(masked_idx, dtype=torch.bool).scatter(-1, top_b, True)
                & allowed_blocks.unsqueeze(0)
            )

        raw_scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
        dense_scores = raw_scores.masked_fill(~causal[None, None], float("-inf"))

        need_kl = (
            self.qsa_mode == "indexer"
            or (self.training and self.kl_weight > 0.0)
            or self.record_metrics
        )
        if (
            need_kl
            and n_blocks > 0
            and masked_idx is not None
            and allowed_blocks is not None
            and chosen_blocks is not None
        ):
            valid_q = pos >= self.block_size
            if bool(valid_q.any()):
                dense_w = F.softmax(dense_scores.float(), dim=-1)
                head_mass = dense_w.mean(dim=1)[:, :, : n_blocks * self.block_size]
                block_mass = head_mass.view(b, t, n_blocks, self.block_size).sum(dim=-1)
                block_mass = block_mass.masked_fill(~allowed_blocks.unsqueeze(0), 0.0).detach()
                target_p = block_mass / block_mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)

                # Safe log-softmax over strictly causal blocks only (valid_q rows have >=1 True).
                v_masked = masked_idx[:, valid_q]
                v_allow = allowed_blocks[valid_q].unsqueeze(0)
                v_target = target_p[:, valid_q]
                v_chosen = chosen_blocks[:, valid_q]
                student_logp = F.log_softmax(v_masked, dim=-1).masked_fill(~v_allow, 0.0)
                target_logp = v_target.clamp_min(1e-8).log()
                kl_per_q = (v_target * (target_logp - student_logp)).sum(dim=-1)
                self.last_kl_loss = kl_per_q.mean()
                self.last_topk_recall = (v_target * v_chosen.float()).sum(dim=-1).mean().detach()

        if self.qsa_mode in ("dense", "indexer"):
            scores = dense_scores
        else:
            if chosen_blocks is not None:
                chosen_tok = chosen_blocks.repeat_interleave(self.block_size, dim=-1)
                if chosen_tok.size(-1) < total_len:
                    chosen_tok = F.pad(chosen_tok, (0, total_len - chosen_tok.size(-1)))
                sparse_mask = local_mask.unsqueeze(0) | chosen_tok
            else:
                sparse_mask = local_mask.unsqueeze(0).expand(b, -1, -1)
            scores = raw_scores.masked_fill(~sparse_mask.unsqueeze(1), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        out = torch.matmul(weights, v_exp)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        result: torch.Tensor = self.resid_dropout(self.c_proj(out))
        return result


def qsa_modules(model: nn.Module) -> list[QwenSparseAttention]:
    """All QSA layers in `model`."""
    return [m for m in model.modules() if isinstance(m, QwenSparseAttention)]


def set_qsa_mode(model: nn.Module, mode: str, record_metrics: bool = False) -> None:
    """Switch every QSA layer in `model` to `mode` ('sparse', 'indexer', or 'dense')."""
    if mode not in QSA_MODES:
        raise ValueError(f"qsa_mode must be one of {QSA_MODES}, got {mode!r}")
    for m in qsa_modules(model):
        m.set_mode(mode)
        m.record_metrics = record_metrics
