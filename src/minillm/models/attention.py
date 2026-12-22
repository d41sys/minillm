"""Attention mechanisms and normalization helpers: RMSNorm, RoPE, MHA/GQA, and CSA."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.models.config import LayerCache, LLMConfig
from minillm.models.differential import DifferentialAttention
from minillm.models.linear_attention import GatedDeltaAttention
from minillm.models.qsa import QwenSparseAttention
from minillm.train.quantization import fake_quantize_kv


def make_norm(config: LLMConfig) -> nn.Module:
    if config.norm == "rmsnorm":
        return nn.RMSNorm(config.d_model, eps=1e-5)
    return nn.LayerNorm(config.d_model, eps=1e-5, bias=config.bias)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate (B, heads, T, head_dim) by per-position angles (T, head_dim/2), half-split layout."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    """Causal Multi-Head Self-Attention."""

    def __init__(
        self, config: LLMConfig, value_embed: bool = False, has_v_residual: bool = False
    ) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.use_sdpa = config.use_sdpa
        self.dropout_p = config.dropout

        # Combined Q, K, V projection in one matrix for efficiency; GQA shrinks K and V
        self.kv_heads = config.num_kv_heads or config.num_heads
        self.kv_dim = self.kv_heads * self.head_dim
        self.c_attn = nn.Linear(config.d_model, config.d_model + 2 * self.kv_dim, bias=config.bias)
        # Output projection
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        # 1-D per-KV-head gate so optimizer puts it in no-decay AdamW (not Muon, not decayed).
        self.v_lambda: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.kv_heads)) if has_v_residual else None
        )

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask buffer: 1 where attention is allowed (lower triangular), 0 elsewhere
        mask = torch.tril(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        )
        self.register_buffer(
            "bias",
            mask.view(1, 1, config.context_length, config.context_length),
            persistent=False,
        )

        self.rope = config.pos_encoding == "rope"
        if self.rope:
            # Angle table for absolute positions 0..context_length-1.
            inv_freq = config.rope_theta ** (
                -torch.arange(0, self.head_dim, 2).float() / self.head_dim
            )
            angles = torch.outer(torch.arange(config.context_length).float(), inv_freq)
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)

        self.causal = config.causal
        self.qk_norm = config.qk_norm
        self.kv_cache_quant = config.kv_cache_quant
        # Value embedding mix v <- a v + b ve (modded-nanogpt); only layers given a table own it.
        self.v_mix = nn.Parameter(torch.tensor([0.5, 0.5])) if value_embed else None
        # QK-clip bookkeeping: running max over micro-batches of q.k / sqrt(d), per head.
        self.track_logits = config.qk_clip > 0
        self.max_logit: torch.Tensor | None = None

    @torch.no_grad()
    def _record_logits(self, scores: torch.Tensor) -> None:
        peak = scores.amax(dim=(0, 2, 3)).float()
        self.max_logit = peak if self.max_logit is None else torch.maximum(self.max_logit, peak)

    def _forward_with_v(
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        ve: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.size()
        if (ve is None) != (self.v_mix is None):
            raise ValueError("value embeddings must be passed to exactly the layers owning v_mix")
        if cache is not None and not self.causal:
            raise ValueError("a decode cache needs causal attention")

        # Calculate Q, K, V
        qkv = self.c_attn(x)
        q, k, v = qkv.split([c, self.kv_dim, self.kv_dim], dim=-1)

        # Reshape to (B, heads, T, head_dim); k and v have kv_heads heads
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        raw_v = v
        if self.qk_norm:
            q, k = F.rms_norm(q, (self.head_dim,)), F.rms_norm(k, (self.head_dim,))
        if self.v_mix is not None and ve is not None:  # mixed before caching: the cache holds it
            ve = ve.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_mix[0] * v + self.v_mix[1] * ve
        if self.v_lambda is not None and v0 is not None:
            gate = torch.sigmoid(self.v_lambda).view(1, self.kv_heads, 1, 1).to(v.dtype)
            v = (1.0 - gate) * v + gate * v0

        # The new tokens sit at absolute positions start .. start+t-1.
        start = cache["k"].size(2) if cache else 0
        if attention_mask is not None and (
            attention_mask.dtype != torch.bool or attention_mask.shape != (b, start + t)
        ):
            raise ValueError(
                f"attention_mask must be bool {(b, start + t)}, got "
                f"{attention_mask.dtype} {tuple(attention_mask.shape)}"
            )
        if position_ids is not None and position_ids.shape != (b, t):
            raise ValueError(f"position_ids must be {(b, t)}, got {tuple(position_ids.shape)}")
        if self.rope:
            rope_cos: torch.Tensor = self.rope_cos  # type: ignore[assignment]
            rope_sin: torch.Tensor = self.rope_sin  # type: ignore[assignment]
            if position_ids is None:
                cos, sin = rope_cos[start : start + t], rope_sin[start : start + t]
            else:  # per-row angles (B, 1, T, head_dim/2) broadcast over heads
                cos, sin = rope_cos[position_ids][:, None], rope_sin[position_ids][:, None]
            # Keep q/k in v's dtype after fp32 RoPE so bf16 Flash/CuDNN SDPA kernels stay active.
            q = apply_rope(q, cos, sin).to(v.dtype)
            k = apply_rope(k, cos, sin).to(v.dtype)  # k is cached rotated
        if self.kv_cache_quant != "none":
            k = fake_quantize_kv(k, self.kv_cache_quant)
            v = fake_quantize_kv(v, self.kv_cache_quant)
        if cache is not None:
            if start:
                k = torch.cat((cache["k"], k), dim=2)
                v = torch.cat((cache["v"], v), dim=2)
            cache["k"], cache["v"] = k, v
        if self.kv_heads != self.num_heads:  # the cache keeps kv_heads; each serves a query group
            k = k.repeat_interleave(self.num_heads // self.kv_heads, dim=1)
            v = v.repeat_interleave(self.num_heads // self.kv_heads, dim=1)
        # Allowed keys for each new query: row i of the full mask, columns up to start+i.
        full_mask: torch.Tensor = self.bias  # type: ignore[assignment]
        mask = full_mask[:, :, start : start + t, : start + t] if self.causal else None
        padded = attention_mask is not None
        if attention_mask is not None:  # built from positions, so keys may outgrow context_length
            rows = torch.arange(start, start + t, device=x.device)[:, None]
            cols = torch.arange(start + t, device=x.device)[None, :]
            visible = attention_mask[:, None, None, :]
            mask = (visible & (cols <= rows) if self.causal else visible) | (cols == rows)

        # The attention maximum needs the explicit scores, so measuring skips the fused kernel.
        measure = self.track_logits and self.training
        # MPS's fused kernel has no dropout support; use the explicit path there.
        mps_dropout = self.training and self.dropout_p > 0 and x.device.type == "mps"
        if self.use_sdpa and not mps_dropout and not measure:
            # Scaled Dot-Product Attention via PyTorch's native kernel
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None if (start == 0 and not padded) or mask is None else mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=self.causal and start == 0 and not padded,
            )
        else:
            # Explicit manual attention
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            if measure:
                self._record_logits(scores)
            weights = F.softmax(scores, dim=-1)
            weights = self.attn_dropout(weights)
            out = torch.matmul(weights, v)

        # Re-assemble head dimensions: (B, T, C)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        result: torch.Tensor = self.resid_dropout(self.c_proj(out))
        return result, raw_v

    def forward(
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        ve: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`attention_mask` (B, cached + T) bool, True = real key; `position_ids` (B, T) long,
        the position of each new token (RoPE angle / learned row). Both default to the unpadded
        path. A fully masked query row still sees itself, so padded rows stay finite."""
        return self._forward_with_v(x, cache, ve, attention_mask, position_ids, v0)[0]


class Compressor(nn.Module):
    """Pool every `m` tokens into one entry with learned softmax weights plus a positional bias.

    DeepSeek-V4 report eqs. 9-12, simplified to one series (no overlapping a/b halves); a
    trailing partial block is dropped.
    """

    def __init__(self, d_model: int, dim: int, m: int) -> None:
        super().__init__()
        self.kv = nn.Linear(d_model, dim, bias=False)
        self.z = nn.Linear(d_model, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(m * dim))  # (m, dim) bias, kept 1-D: not a matrix
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.size()
        blocks = x[:, : t // self.m * self.m].reshape(b, -1, self.m, d)
        bias = self.pos.view(self.m, -1)
        weights = torch.softmax(self.z(blocks) + bias, dim=2)
        pooled: torch.Tensor = (weights * self.kv(blocks)).sum(dim=2)  # (B, T // m, dim)
        return pooled


class CompressedSparseAttention(CausalSelfAttention):
    """Compressed sparse attention, simplified (DeepSeek-V4 report section 2.3.1).

    Every `m` tokens are pooled into one shared key/value entry (MQA style). A lightning indexer
    (report eq. 16: sum_h w_h * ReLU(q_h . k)) scores the compressed entries of earlier blocks
    and keeps the top-k per query; the query attends to those plus a sliding window of raw
    tokens. Entry s is visible to query t only if s < t // m, so every entry is built from past
    tokens and attention stays causal. Differences from the report: no overlapping blocks, no
    HCA, no FP4, a direct (not low-rank) indexer query, no partial RoPE on compressed entries,
    and the index score is added to the selected entries' logits so the LM loss trains the
    indexer (the report trains it with a separate distillation loss).

    Decoding is incremental: the layer cache holds the raw keys/values (only the newest `window`
    are read), the compressed and indexer entries of every finished block, and the layer inputs of
    the unfinished block. A new token appends itself; a block that completes is compressed once.
    The same code runs without a cache (training, full forward) on an empty one that is dropped.
    """

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        d, m = config.d_model, config.csa_block
        self.m, self.topk, self.window = m, config.csa_topk, config.csa_window
        self.n_index_heads, self.index_dim = config.csa_index_heads, config.csa_index_dim
        self.comp = Compressor(d, self.head_dim, m)
        self.index_comp = Compressor(d, self.index_dim, m)
        self.index_q = nn.Linear(d, self.n_index_heads * self.index_dim, bias=False)
        self.index_w = nn.Linear(d, self.n_index_heads, bias=False)

    def index_scores(self, x: torch.Tensor, entries: torch.Tensor) -> torch.Tensor:
        """Indexer score of each compressed entry (B, N, c) for every query: (B, T, N)."""
        b, t, _ = x.size()
        q = self.index_q(x).view(b, t, self.n_index_heads, self.index_dim)
        hits = F.relu(torch.einsum("bthc,bnc->bthn", q, entries))
        return torch.einsum("bth,bthn->btn", self.index_w(x), hits)

    def _finish_blocks(self, x: torch.Tensor, cache: LayerCache) -> None:
        """Compress the blocks that `x` (the new tokens) completes; park the rest as pending."""
        x = torch.cat((cache["pending"], x), dim=1) if "pending" in cache else x
        done = x.size(1) // self.m * self.m
        cache["pending"] = x[:, done:]
        if done:
            for name, comp in (("comp", self.comp), ("index", self.index_comp)):
                new = comp(x[:, :done])
                cache[name] = torch.cat((cache[name], new), dim=1) if name in cache else new

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cache = {} if cache is None else cache
        b, t, c = x.size()
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q, k, v = (z.view(b, t, self.num_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        start = cache["k"].size(2) if cache else 0  # the new tokens sit at start .. start+t-1
        q_comp = q  # compressed entries carry no position, so score them with the unrotated q
        if self.rope:
            rope_cos: torch.Tensor = self.rope_cos  # type: ignore[assignment]
            rope_sin: torch.Tensor = self.rope_sin  # type: ignore[assignment]
            cos, sin = rope_cos[start : start + t], rope_sin[start : start + t]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)  # k is cached rotated
        if start:
            k = torch.cat((cache["k"], k), dim=2)
            v = torch.cat((cache["v"], v), dim=2)
        cache["k"], cache["v"] = k, v
        scale = 1.0 / math.sqrt(self.head_dim)

        # Only the newest `window` raw keys matter: the first new query reads back to lo.
        lo = max(0, start - self.window + 1)
        k, v = k[:, :, lo:], v[:, :, lo:]
        pos = torch.arange(start, start + t, device=x.device)
        key_pos = torch.arange(lo, start + t, device=x.device)
        near = (pos[:, None] >= key_pos[None, :]) & (pos[:, None] - key_pos[None, :] < self.window)
        scores = (q @ k.transpose(-2, -1) * scale).masked_fill(~near, float("-inf"))

        self._finish_blocks(x, cache)
        n_comp = cache["comp"].size(1) if "comp" in cache else 0
        if n_comp:
            comp = cache["comp"]  # (B, n_comp, head_dim), used as both key and value
            allowed = torch.arange(n_comp, device=x.device)[None, :] < (pos // self.m)[:, None]
            index = self.index_scores(x, cache["index"]).masked_fill(~allowed, float("-inf"))
            # Stable sort, not topk: the ReLU indexer ties at exactly 0 and topk's pick among
            # ties depends on the tensor shape, so a cache (fewer entries) would pick other blocks.
            top = index.argsort(dim=-1, descending=True, stable=True)[..., : min(self.topk, n_comp)]
            chosen = torch.zeros_like(index, dtype=torch.bool).scatter(-1, top, True) & allowed
            comp_scores = q_comp @ comp.transpose(-2, -1).unsqueeze(1) * scale
            comp_scores = comp_scores + index.masked_fill(~chosen, 0.0).unsqueeze(1)
            comp_scores = comp_scores.masked_fill(~chosen.unsqueeze(1), float("-inf"))
            scores = torch.cat((scores, comp_scores), dim=-1)

        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        n_raw = k.size(2)
        out = weights[..., :n_raw] @ v
        if n_comp:
            out = out + weights[..., n_raw:] @ comp.unsqueeze(1)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        result: torch.Tensor = self.resid_dropout(self.c_proj(out))
        return result


def make_attention(
    config: LLMConfig, layer: int, value_embed: bool = False, has_v_residual: bool = False
) -> nn.Module:
    """Attention of physical layer `layer`; `gdn`/`gdn_qsa` keep every fourth layer dense/QSA."""
    if config.attn_type == "csa":
        return CompressedSparseAttention(config)
    if config.attn_type == "differential":
        return DifferentialAttention(config, layer)
    if config.attn_type == "qsa":
        return QwenSparseAttention(config)
    if config.attn_type == "gdn_qsa":
        if layer % 4 != 3:
            return GatedDeltaAttention(replace(config, num_kv_heads=0))
        return QwenSparseAttention(config)
    if config.attn_type == "gdn" and layer % 4 != 3:
        return GatedDeltaAttention(config)
    return CausalSelfAttention(config, value_embed, has_v_residual=has_v_residual)
