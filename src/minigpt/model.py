"""GPT model from scratch: embeddings, causal MHA, pre-LN blocks, weight-tied LM head."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.differential import DifferentialAttention
from minigpt.linear_attention import GatedDeltaAttention
from minigpt.ngram import NgramEmbedding
from minigpt.qsa import QwenSparseAttention, qsa_modules
from minigpt.quantization import check_kv_mode, check_mode, fake_quantize_kv, quantize_linears
from minigpt.residual import AttentionResidual, GatedResidual

# Per-layer decode cache; empty dict = nothing cached. Dense attention: {"k", "v"}, each
# (B, heads, T, head_dim). Compressed sparse attention adds "comp" / "index" (B, finished blocks,
# dim) and "pending" (B, < csa_block, d_model), the inputs of the unfinished block. Gated-delta
# layers keep {"S", "position"} (no "k"); the layer that adds the n-gram embedding also keeps
# "ngram_prefix" (B, <= 2), the last token ids seen. One entry per executed layer (`schedule`).
LayerCache = dict[str, torch.Tensor]


@dataclass
class GPTConfig:
    """Hyperparameters for GPT model architecture."""

    vocab_size: int = 50257
    context_length: int = 1024
    d_model: int = 768
    num_layers: int = 12
    num_heads: int = 12
    d_ff: int | None = None
    dropout: float = 0.0
    bias: bool = True
    use_sdpa: bool = False
    pos_encoding: str = "learned"  # "learned" (GPT-2 wpe table) or "rope" (rotary, no wpe)
    norm: str = "layernorm"  # "layernorm" or "rmsnorm" (scale only: no mean-centring, no bias)
    mlp_type: str = "gelu"  # "gelu" (GPT-2), "swiglu" (d_ff = width of each) or "relu2" (relu^2)
    num_kv_heads: int = 0  # key/value heads of grouped-query attention; 0 = num_heads (plain MHA)
    value_residual: bool = False  # ResFormer: mix layer-0 V into deeper layers via learned gate
    x0_residual: bool = False  # modded-nanogpt: learned per-layer skip from token embeddings x0
    logit_cap: float = 0.0  # Gemma 2 soft-capping: cap * tanh(logits / cap); 0 = off
    rope_theta: float = 10000.0  # RoPE base frequency

    # DeepSeek-V4 options (toy versions), all off by default so old checkpoints load unchanged.
    n_experts: int = 0  # routed experts per MoE FFN; 0 = dense FFN (report section 2.1)
    n_shared_experts: int = 1
    moe_top_k: int = 2
    moe_d_ff: int | None = None  # default d_ff // (moe_top_k + n_shared_experts)
    moe_dense_first: bool = False  # keep layer 0 dense
    moe_bias_rate: float = 0.01  # gamma of the aux-loss-free bias update
    moe_balance_alpha: float = 1e-3  # weight of the sequence-wise balance loss
    mtp_depth: int = 0  # extra multi-token-prediction modules (report section 2.1)
    mtp_weight: float = 0.3
    hc_streams: int = 1  # n residual streams of mHC; 1 = plain residual (report section 2.2)
    hc_sinkhorn_iters: int = 20
    attn_type: str = "dense"  # "dense", "csa", "gdn", "differential", "qsa", "gdn_qsa" (3:1)
    csa_block: int = 4  # m: tokens per compressed entry
    csa_topk: int = 4  # compressed entries kept per query
    csa_window: int = 8  # raw-token sliding window
    csa_index_heads: int = 2
    csa_index_dim: int = 16

    # Qwen4 options (QSA micro-block sparse attention, NVFP4/FP8 KV-QAT, gated PLE), off by default.
    qsa_block: int = 4  # tokens per averaged-key micro-block (Qwen4 uses 4)
    qsa_topk: int = 16  # top-k completed micro-blocks selected per query
    qsa_window: int = 8  # always-visible causal local window
    qsa_index_heads: int = 4  # MQA indexer query heads
    qsa_index_dim: int = 32  # indexer head dim (even when pos_encoding='rope')
    qsa_indexer_fp8: bool = False  # fake-quantize QSA indexer block keys to FP8
    qsa_kl_weight: float = 0.0  # auxiliary dense-to-indexer KL loss weight during sparse training
    kv_cache_quant: str = "none"  # "none", "fp8" or "nvfp4" (STE fake quantization of K/V cache)
    ngram_gated: bool = False  # Qwen4 PLE: context-dependent gate + causal depthwise Conv1d
    ngram_conv_kernel: int = 4  # kernel size of gated PLE depthwise Conv1d

    # Architecture-zoo options, all off by default: logits, state_dict, old checkpoints unchanged.
    qk_norm: bool = False  # RMS-normalise queries and keys per head (no learned scale)
    value_embeddings: bool = False  # token-indexed tables added to attention values (see below)
    residual_scalars: bool = False  # learned x <- a x + b x0 before every executed layer
    logit_softcap: float = 0.0  # logits <- c tanh(logits / c); 0 = off
    muon_per_head: bool = False  # Muon on every q/k/v head block of the fused c_attn, not whole
    qk_clip: float = 0.0  # tau: after each step, rescale heads whose max q.k/sqrt(d) exceeds it
    causal: bool = True  # False = bidirectional attention (masked diffusion), no cache
    loop_count: int = 1  # passes over physical layers [loop_start, loop_end), a gate per pass
    loop_start: int = 0
    loop_end: int = 0  # 0 = the last physical layer
    weight_quant: str = "none"  # "none", "ternary", "int8" or "int4" (fake-quant, STE)
    activation_bits: int = 0  # 0 or 8 (absmax per token)
    residual_type: str = "plain"  # "plain" (hc_streams > 1: mHC), "gated" or "attnres"
    ngram_buckets: int = 0  # rows of each hashed bigram/trigram table; 0 = off
    ngram_layer: int = 1  # physical block whose input gets the n-gram embedding

    def __post_init__(self) -> None:
        if not self.d_ff:
            # swiglu has three matrices, so 8/3 d_model (rounded up to 64) matches 4 d_model gelu
            self.d_ff = (
                4 * self.d_model
                if self.mlp_type in ("gelu", "relu2")
                else (8 * self.d_model // 3 + 63) // 64 * 64
            )
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.pos_encoding not in ("learned", "rope"):
            raise ValueError(f"pos_encoding must be 'learned' or 'rope', got {self.pos_encoding!r}")
        if self.pos_encoding == "rope" and (self.d_model // self.num_heads) % 2 != 0:
            raise ValueError("rope needs an even head_dim")
        if self.norm not in ("layernorm", "rmsnorm"):
            raise ValueError(f"norm must be 'layernorm' or 'rmsnorm', got {self.norm!r}")
        if self.mlp_type not in ("gelu", "swiglu", "relu2"):
            raise ValueError(f"mlp_type must be gelu, swiglu or relu2, got {self.mlp_type!r}")
        if self.num_kv_heads < 0 or self.num_heads % (self.num_kv_heads or self.num_heads):
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads")
        if self.attn_type == "csa" and self.num_kv_heads not in (0, self.num_heads):
            raise ValueError("csa attention does not support grouped-query attention")
        if self.attn_type not in ("dense", "csa", "gdn", "differential", "qsa", "gdn_qsa"):
            raise ValueError(
                "attn_type must be dense, csa, gdn, differential, qsa or gdn_qsa, "
                f"got {self.attn_type!r}"
            )
        if self.attn_type != "dense" and self.value_residual:
            raise ValueError(f"{self.attn_type} attention does not support value_residual")
        if self.x0_residual and self.hc_streams > 1:
            raise ValueError("x0_residual cannot be combined with hc_streams > 1")
        if self.logit_cap < 0.0:
            raise ValueError(f"logit_cap must be >= 0, got {self.logit_cap}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")
        if self.hc_streams < 1 or self.mtp_depth < 0 or self.csa_block < 1:
            raise ValueError("need hc_streams >= 1, mtp_depth >= 0, csa_block >= 1")
        if self.n_experts:
            if not 1 <= self.moe_top_k <= self.n_experts:
                raise ValueError(f"moe_top_k must be in [1, n_experts={self.n_experts}]")
            if self.moe_d_ff is None:
                self.moe_d_ff = max(1, self.d_ff // (self.moe_top_k + self.n_shared_experts))
        self._check_zoo()

    def _check_zoo(self) -> None:
        """Reject option combinations that would be silently ignored or cannot work."""
        kind, layers = self.attn_type, self.num_layers
        is_qsa = kind in ("qsa", "gdn_qsa")
        if kind in ("gdn", "differential") and self.num_kv_heads not in (0, self.num_heads):
            raise ValueError(f"{kind} attention does not support grouped-query attention")
        if kind == "differential" and self.num_heads % 2:
            raise ValueError("differential attention needs an even num_heads")
        if kind != "dense":
            dense_only = (
                ("value_embeddings", "qk_clip")
                if is_qsa
                else ("qk_norm", "value_embeddings", "qk_clip", "muon_per_head")
            )
            for name in dense_only:
                if getattr(self, name):
                    raise ValueError(f"{name} needs attn_type='dense', got {kind!r}")
        if not self.causal and (kind in ("csa", "gdn", "qsa", "gdn_qsa") or self.mtp_depth):
            raise ValueError("causal=False needs dense or differential attention, mtp_depth=0")
        if kind == "gdn" and self.mtp_depth:
            raise ValueError("gdn attention does not support mtp_depth")
        if self.qsa_block < 1 or self.qsa_topk < 1 or self.qsa_window < 1:
            raise ValueError("need qsa_block, qsa_topk, qsa_window >= 1")
        if self.qsa_index_heads < 1 or self.qsa_index_dim < 2:
            raise ValueError("need qsa_index_heads >= 1 and qsa_index_dim >= 2")
        if self.qsa_kl_weight < 0.0:
            raise ValueError(f"qsa_kl_weight must be >= 0, got {self.qsa_kl_weight}")
        if is_qsa and self.pos_encoding == "rope" and self.qsa_index_dim % 2 != 0:
            raise ValueError("qsa_index_dim must be even when pos_encoding='rope'")
        if self.qsa_kl_weight > 0.0 and not is_qsa:
            raise ValueError("qsa_kl_weight has no effect unless attn_type is 'qsa' or 'gdn_qsa'")
        check_kv_mode(self.kv_cache_quant)
        if self.kv_cache_quant != "none" and kind in ("csa", "differential"):
            raise ValueError(f"{kind} attention does not support kv_cache_quant")
        if self.qk_clip < 0 or self.logit_softcap < 0:
            raise ValueError("qk_clip and logit_softcap must be >= 0")
        if self.qk_clip and self.qk_norm:
            raise ValueError("qk_clip is a no-op under qk_norm: normalised q and k ignore W scale")
        if self.residual_type not in ("plain", "gated", "attnres"):
            raise ValueError(f"residual_type must be plain, gated or attnres: {self.residual_type}")
        if self.residual_type == "gated" and self.hc_streams < 2:
            raise ValueError("residual_type='gated' needs hc_streams >= 2")
        if self.residual_type == "attnres" and self.hc_streams != 1:
            raise ValueError("residual_type='attnres' needs hc_streams == 1")
        if self.residual_scalars and (self.hc_streams > 1 or self.residual_type != "plain"):
            raise ValueError("residual_scalars needs the plain single-stream residual")
        check_mode(self.weight_quant, self.activation_bits)
        if self.residual_type == "gated" and (self.weight_quant != "none" or self.activation_bits):
            raise ValueError("quantization does not support the gated residual's gate MLP")
        end = self.loop_end or layers
        if self.loop_count < 1:
            raise ValueError("loop_count must be >= 1")
        if self.loop_count == 1 and (self.loop_start or self.loop_end):
            raise ValueError("loop_start/loop_end have no effect unless loop_count > 1")
        if self.loop_count > 1:
            if not 0 <= self.loop_start < end <= layers:
                raise ValueError(f"need 0 <= loop_start < loop_end <= num_layers={layers}")
            if self.n_experts or self.hc_streams > 1 or self.residual_type != "plain":
                raise ValueError("looping needs a dense FFN and the plain single-stream residual")
        if self.ngram_buckets < 0:
            raise ValueError("ngram_buckets must be >= 0")
        if self.ngram_buckets and not 0 <= self.ngram_layer < layers:
            raise ValueError(f"ngram_layer must be in [0, num_layers={layers})")
        if not self.ngram_buckets and self.ngram_layer != 1:
            raise ValueError("ngram_layer has no effect unless ngram_buckets > 0")
        if self.ngram_gated and not self.ngram_buckets:
            raise ValueError("ngram_gated has no effect unless ngram_buckets > 0")
        if self.ngram_conv_kernel < 1:
            raise ValueError("ngram_conv_kernel must be >= 1")
        if not self.ngram_gated and self.ngram_conv_kernel != 4:
            raise ValueError("ngram_conv_kernel has no effect unless ngram_gated is True")


def make_norm(config: GPTConfig) -> nn.Module:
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
        self, config: GPTConfig, value_embed: bool = False, has_v_residual: bool = False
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

    def __init__(self, config: GPTConfig) -> None:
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


class FeedForward(nn.Module):
    """Position-wise feed-forward network: GELU (GPT-2) or SwiGLU (`mlp_type`)."""

    def __init__(self, config: GPTConfig, d_ff: int | None = None) -> None:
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
    balance loss is left in `balance_loss` for `GPTModel` to add. Experts are looped over,
    which is fine for a handful of toy experts.
    """

    route_bias: torch.Tensor  # buffer

    def __init__(self, config: GPTConfig) -> None:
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


def make_attention(
    config: GPTConfig, layer: int, value_embed: bool = False, has_v_residual: bool = False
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


def make_residual(config: GPTConfig) -> nn.Module:
    """Per-sublayer multi-stream residual: mHC (default) or the Qwen-style gated residual."""
    if config.residual_type == "gated":
        return GatedResidual(config.d_model, config.hc_streams)
    return HyperConnection(config.d_model, config.hc_streams, config.hc_sinkhorn_iters)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block; `moe` swaps the FFN, `hc` the residual for mHC/gated."""

    def __init__(
        self,
        config: GPTConfig,
        moe: bool = False,
        hc: bool = False,
        layer: int = 0,
        value_embed: bool = False,
        has_v_residual: bool = False,
    ) -> None:
        super().__init__()
        self.ln_1 = make_norm(config)
        self.attn = make_attention(config, layer, value_embed, has_v_residual=has_v_residual)
        self.ln_2 = make_norm(config)
        self.mlp = MoEFeedForward(config) if moe else FeedForward(config)
        self.hc_attn: nn.Module | None = None
        self.hc_mlp: nn.Module | None = None
        if hc:  # one multi-stream residual per sublayer (attention, FFN)
            self.hc_attn = make_residual(config)
            self.hc_mlp = make_residual(config)
        self.resid_lambda: nn.Parameter | None = None
        self.x0_lambda: nn.Parameter | None = None
        if config.x0_residual:
            self.resid_lambda = nn.Parameter(torch.ones(()))
            self.x0_lambda = nn.Parameter(torch.full((), 0.1))

    def _mix_x0(self, x: torch.Tensor, x0: torch.Tensor | None) -> torch.Tensor:
        if self.resid_lambda is not None and self.x0_lambda is not None and x0 is not None:
            return self.resid_lambda * x + self.x0_lambda * x0
        return x

    def _attend(
        self,
        h: torch.Tensor,
        cache: LayerCache | None,
        ve: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None and position_ids is None and v0 is None:
            out: torch.Tensor = self.attn(h, cache) if ve is None else self.attn(h, cache, ve)
            return out
        if type(self.attn) is not CausalSelfAttention:  # csa, gdn, differential: not implemented
            raise ValueError(
                "attention_mask, position_ids and value_residual need dense attention, "
                f"got {type(self.attn).__name__}"
            )
        padded: torch.Tensor = self.attn(h, cache, ve, attention_mask, position_ids, v0)
        return padded

    def forward_with_v(
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        ve: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(self.attn, CausalSelfAttention)
        x = self._mix_x0(x, x0)
        attn_out, raw_v = self.attn._forward_with_v(
            self.ln_1(x), cache, ve, attention_mask, position_ids, v0
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, raw_v

    def forward(
        self,
        x: torch.Tensor,
        cache: LayerCache | None = None,
        ve: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.hc_attn is not None and self.hc_mlp is not None:
            x = self.hc_attn(
                x,
                lambda h: self._attend(self.ln_1(h), cache, ve, attention_mask, position_ids, v0),
            )
            out: torch.Tensor = self.hc_mlp(x, lambda h: self.mlp(self.ln_2(h)))
            return out
        x = self._mix_x0(x, x0)
        x = x + self._attend(self.ln_1(x), cache, ve, attention_mask, position_ids, v0)
        x = x + self.mlp(self.ln_2(x))
        return x


class MTPModule(nn.Module):
    """One multi-token-prediction step (DeepSeek-V4 report section 2.1, as in DeepSeek-V3).

    Merges the previous depth's hidden state at position t with the embedding of the token at
    t+d, runs one dense block, and returns the hidden state used (with the shared final norm
    and LM head) to predict token t+d+1.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_h = make_norm(config)
        self.ln_e = make_norm(config)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        block_cfg = (
            replace(config, attn_type="dense", kv_cache_quant="none", qsa_kl_weight=0.0)
            if config.attn_type in ("qsa", "gdn_qsa")
            else config
        )
        self.block = TransformerBlock(block_cfg)

    def forward(
        self, h: torch.Tensor, emb: torch.Tensor, cache: LayerCache | None = None
    ) -> torch.Tensor:
        """`cache` is the block's dense K/V of the earlier positions (decode); extended in place."""
        out: torch.Tensor = self.block(
            self.proj(torch.cat((self.ln_h(h), self.ln_e(emb)), -1)), cache
        )
        return out


class GPTModel(nn.Module):
    """Full GPT Language Model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "learned":
            self.wpe = nn.Embedding(config.context_length, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.schedule = execution_schedule(config)
        self.ve_table = value_embed_layers(config)  # physical layer -> value-embedding table
        self.blocks = nn.ModuleList(
            TransformerBlock(
                config,
                moe=config.n_experts > 0 and not (config.moe_dense_first and i == 0),
                hc=config.hc_streams > 1,
                layer=i,
                value_embed=i in self.ve_table,
                has_v_residual=config.value_residual and i > 0,
            )
            for i in range(config.num_layers)
        )
        kv_dim = (config.num_kv_heads or config.num_heads) * (config.d_model // config.num_heads)
        self.value_embeds = nn.ModuleList(
            nn.Embedding(config.vocab_size, kv_dim) for _ in set(self.ve_table.values())
        )
        n_gates = config.loop_count if config.loop_count > 1 else 0
        self.loop_gates = nn.ModuleList(nn.Linear(config.d_model, 1) for _ in range(n_gates))
        n_steps = len(self.schedule)
        self.resid_lambdas = nn.Parameter(torch.ones(n_steps)) if config.residual_scalars else None
        self.x0_lambdas = (
            nn.Parameter(torch.full((n_steps,), 0.1)) if config.residual_scalars else None
        )
        n_attn_res = config.num_layers + 1 if config.residual_type == "attnres" else 0
        self.attn_res = nn.ModuleList(AttentionResidual(config.d_model) for _ in range(n_attn_res))
        self.ngram = (
            NgramEmbedding(
                config.vocab_size,
                config.d_model,
                config.ngram_buckets,
                gated=config.ngram_gated,
                conv_kernel=config.ngram_conv_kernel,
            )
            if config.ngram_buckets
            else None
        )
        self.ln_f = make_norm(config)

        # Output LM Head (without bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share weights between input token embeddings and output projection
        self.lm_head.weight = self.wte.weight

        # Multi-token-prediction modules share wte / ln_f / lm_head; training-only.
        self.mtp = nn.ModuleList(MTPModule(config) for _ in range(config.mtp_depth))
        self.aux_losses: dict[str, torch.Tensor] = {}  # weighted extra losses of the last step

        # Parameter initialization
        self.apply(self._init_weights)

        # Special scaled init for residual projections (GPT-2 paper section 2.3)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.num_layers))

        # Fresh-start state of the zoo modules (the generic init above overwrote their Linears).
        for module in self.modules():
            if isinstance(module, GatedResidual):  # every gate exactly 1: a plain residual
                nn.init.zeros_(module.up.weight)
                nn.init.zeros_(module.up.bias)
        for k, gate in enumerate(self.loop_gates):  # pass 0 writes (almost) all, later ones none
            assert isinstance(gate, nn.Linear)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, LOOP_GATE_LOGIT if k == 0 else -LOOP_GATE_LOGIT)
        if config.weight_quant != "none" or config.activation_bits:
            quantize_linears(self, config.weight_quant, config.activation_bits)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def new_cache(self) -> list[LayerCache]:
        """One empty cache per executed layer: a looped layer gets a cache for every pass."""
        return [{} for _ in self.schedule]

    def output_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Tied LM head (with the optional tanh softcap) on final hidden states."""
        logits: torch.Tensor = self.lm_head(h)
        cap = self.config.logit_softcap or self.config.logit_cap
        return cap * torch.tanh(logits / cap) if cap > 0 else logits

    def hidden_states(
        self,
        idx: torch.Tensor,
        cache: list[LayerCache] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embeddings, blocks and final LayerNorm: (B, T) token IDs -> (B, T, d_model).

        Layers run in `self.schedule` order (physical layer, loop pass); `cache` has one entry per
        scheduled step. After the last layer of a loop pass the state is h + g (u - h), with u
        the pass output, h its input and g = sigmoid(Linear_pass(h)) per token.

        `attention_mask` (B, cached + T) bool (True = real key) and `position_ids` (B, T) serve
        left-padded batches: padded keys are never attended and every row uses its own positions.
        They need dense attention and no n-gram embedding; `position_ids` must be < context_length.
        """
        cfg = self.config
        device = idx.device
        _b, t = idx.size()
        if cache is not None and len(cache) != len(self.schedule):
            raise ValueError(f"cache needs {len(self.schedule)} entries, got {len(cache)}")
        start = cache_start(cache)
        padded = attention_mask is not None or position_ids is not None
        if padded and self.ngram is not None:
            raise ValueError("n-gram embeddings hash neighbouring ids: padding changes them")
        if position_ids is not None and position_ids.shape != idx.shape:
            raise ValueError(
                f"position_ids must be {tuple(idx.shape)}, got {tuple(position_ids.shape)}"
            )
        # Padded keys are masked by position, so the cache may hold more columns than positions.
        if start + t > cfg.context_length and (attention_mask is None or position_ids is None):
            raise ValueError(
                f"Cannot forward sequence of length {start + t}, block size is {cfg.context_length}"
            )

        x = self.wte(idx)
        if cfg.pos_encoding == "learned":
            pos = position_ids
            if pos is None:
                pos = torch.arange(start, start + t, dtype=torch.long, device=device)
            x = x + self.wpe(pos)
        x = self.drop(x)
        x0 = x
        x0_v2 = x if cfg.x0_residual else None
        history = [x]  # AttnRes reads: the embedding, then each layer's update
        if cfg.hc_streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, cfg.hc_streams, -1)
        tables = [table(idx) for table in self.value_embeds]
        last_in_loop = (cfg.loop_end or cfg.num_layers) - 1
        gate_in = x
        ngram_pending = self.ngram is not None
        v0: torch.Tensor | None = None

        for step, (phys, loop_pass) in enumerate(self.schedule):
            layer_cache = cache[step] if cache is not None else None
            if loop_pass >= 0 and phys == cfg.loop_start:
                gate_in = x
            if self.resid_lambdas is not None and self.x0_lambdas is not None:
                x = self.resid_lambdas[step] * x + self.x0_lambdas[step] * x0
            prefix: torch.Tensor | None = None
            use_ngram = ngram_pending and phys == cfg.ngram_layer
            if use_ngram and self.ngram is not None:
                ngram_pending = False
                prefix = layer_cache.get("ngram_prefix") if layer_cache is not None else None
                if self.ngram.gated:
                    conv_state = (
                        layer_cache.get("ngram_conv_state") if layer_cache is not None else None
                    )
                    h_ref = self.attn_res[step](history) if self.attn_res else x
                    emb, next_conv = self.ngram.forward_gated(idx, h_ref, prefix, conv_state)
                    if layer_cache is not None and next_conv is not None:
                        layer_cache["ngram_conv_state"] = next_conv
                else:
                    emb = self.ngram(idx, prefix)
                if self.attn_res:
                    history.append(emb)
                else:
                    x = x + (emb.unsqueeze(2) if x.dim() == 4 else emb)
            ve = tables[self.ve_table[phys]] if phys in self.ve_table else None
            block = self.blocks[phys]
            if self.attn_res:
                h = self.attn_res[step](history)
                if cfg.value_residual and step == 0 and isinstance(block, TransformerBlock):
                    update, v0 = block.forward_with_v(
                        h, layer_cache, ve, attention_mask, position_ids, x0=x0_v2
                    )
                else:
                    update = block(
                        h, layer_cache, ve, attention_mask, position_ids, x0=x0_v2, v0=v0
                    )
                history.append(update - h)
            elif cfg.value_residual and step == 0 and isinstance(block, TransformerBlock):
                x, v0 = block.forward_with_v(
                    x, layer_cache, ve, attention_mask, position_ids, x0=x0_v2
                )
            else:
                x = block(x, layer_cache, ve, attention_mask, position_ids, x0=x0_v2, v0=v0)
            if use_ngram and layer_cache is not None:  # the last two ids, for the next call
                seen = idx if prefix is None else torch.cat((prefix, idx), dim=1)
                layer_cache["ngram_prefix"] = seen[:, -2:]
            if loop_pass >= 0 and phys == last_in_loop:
                gate = torch.sigmoid(self.loop_gates[loop_pass](gate_in))
                x = gate_in + gate * (x - gate_in)

        if self.attn_res:
            x = self.attn_res[-1](history)
        if cfg.hc_streams > 1:
            x = x.mean(dim=2)
        out: torch.Tensor = self.ln_f(x)
        return out

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: list[LayerCache] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            idx: Tensor of token IDs with shape (B, T)
            targets: Optional ground-truth token IDs with shape (B, T)
            cache: Optional per-layer KV cache (see `generate`). `idx` then holds only the
                new tokens, positioned right after the cached ones; the cache is extended in place.
            attention_mask: Optional (B, cached + T) bool mask, True = real key (padding).
            position_ids: Optional (B, T) long position of each new token (see `hidden_states`).

        Returns:
            Tuple of (logits, loss). If targets is None, loss is None.
        """
        x = self.hidden_states(idx, cache, attention_mask, position_ids)
        logits = self.output_logits(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            if self.training and (
                self.mtp or self.config.n_experts or self.config.qsa_kl_weight > 0.0
            ):
                aux = self._aux_losses(idx, x, targets)
                self.aux_losses = {name: v.detach() for name, v in aux.items()}
                for v in aux.values():
                    loss = loss + v

        return logits, loss

    def _aux_losses(
        self, idx: torch.Tensor, h: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Training-only terms already weighted: MTP cross-entropy, MoE balance, and QSA KL.

        MTP module d (1-based) sees the hidden state at t and the token at t+d, so its targets
        are `targets[:, d:]`, the token at t+d+1; positions without a target are dropped.
        """
        aux: dict[str, torch.Tensor] = {}
        ces = []
        for d, module in enumerate(self.mtp, start=1):
            if idx.size(1) <= d:
                break
            h = module(h[:, :-1], self.wte(idx[:, d:]))
            logits = self.output_logits(self.ln_f(h))
            target = targets[:, d:].reshape(-1)
            ces.append(
                F.cross_entropy(logits.reshape(-1, logits.size(-1)), target, ignore_index=-100)
            )
        if ces:
            aux["mtp"] = self.config.mtp_weight * torch.stack(ces).mean()
        balance = [b.mlp.balance_loss for b in self.blocks if isinstance(b.mlp, MoEFeedForward)]
        if balance:
            aux["balance"] = torch.stack(balance).sum()
        if self.config.qsa_kl_weight > 0.0:
            qsa_kls = [m.last_kl_loss for m in qsa_modules(self) if m.last_kl_loss is not None]
            if qsa_kls:
                aux["qsa_kl"] = self.config.qsa_kl_weight * torch.stack(qsa_kls).mean()
        return aux

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate next tokens given a conditioning prompt.

        With `use_cache` (default) each layer keeps the keys and values of every token seen so
        far. The prompt is processed once; each later step feeds only the newest token and its
        single query attends over the cached keys, so a step costs O(T) instead of the O(T^2)
        of re-running the whole prefix. Compressed sparse attention also caches its finished
        compressed/indexer blocks and the unfinished block's inputs, so it too extends the
        prefix incrementally. Once the sequence outgrows `context_length` the window slides,
        every token's position (and every CSA block boundary) changes, and the cache is stale:
        those steps crop to the last context_length tokens and recompute, exactly like
        `use_cache=False`. MoE, mHC, QK-Norm, value residual and x0 residual act per token and
        cache identically to uncached forward; MTP is training-only.
        """
        self.eval()
        if not self.config.causal:
            raise ValueError("generate needs causal attention; use diffusion sampling instead")
        cache = self.new_cache()
        for _ in range(max_new_tokens):
            if idx.size(1) > self.config.context_length:
                # Crop to context length if sequence length exceeds capacity
                logits, _ = self(idx[:, -self.config.context_length :])
            elif use_cache:
                # Empty cache: whole prompt; otherwise just the newest token.
                logits, _ = self(idx[:, -1:] if cache[0] else idx, cache=cache)
            else:
                logits, _ = self(idx)
            # Pick logits at the last position
            logits = logits[:, -1, :]

            if repetition_penalty != 1.0:
                # CTRL repetition penalty (Keskar et al. 2019): shrink positive, amplify negative
                logits = logits.clone()
                for b_i in range(idx.size(0)):
                    seen = torch.tensor(
                        list(set(idx[b_i].tolist())), device=idx.device, dtype=torch.long
                    )
                    scores = logits[b_i, seen]
                    logits[b_i, seen] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            if temperature <= 0.0:
                # Greedy decoding
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-5)
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    drop = (sorted_probs.cumsum(dim=-1) - sorted_probs) > top_p
                    drop[:, 0] = False  # always keep the top token
                    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                    logits = torch.empty_like(logits).scatter(-1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                if generator is not None:
                    probs = probs.to(generator.device)
                next_token = torch.multinomial(probs, num_samples=1, generator=generator).to(
                    idx.device
                )

            idx = torch.cat((idx, next_token), dim=1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return idx


def count_parameters(model: nn.Module, tied: bool = True, active: bool = False) -> int:
    """Count the total number of trainable parameters.

    If tied=True, parameters that share memory storage (e.g. wte and lm_head)
    are counted only once. With active=True, count what one token uses: every routed
    expert of a MoE layer beyond its top-k is left out (MTP modules still count).
    """
    total = (
        sum(p.numel() for p in set(model.parameters()))
        if tied
        else sum(p.numel() for p in model.parameters())
    )
    if not active:
        return total
    idle = 0
    for m in model.modules():
        if isinstance(m, MoEFeedForward):
            routed = sum(p.numel() for p in m.experts.parameters())
            idle += routed * (len(m.experts) - m.top_k) // len(m.experts)
    return total - idle


LOOP_GATE_LOGIT = 6.0  # initial gate logit: sigmoid(6) = 0.9975 on pass 0, 0.0025 on later ones


def cache_start(cache: list[LayerCache] | None) -> int:
    """Tokens already cached: dense layers keep keys, linear-attention layers a position."""
    if not cache or not cache[0]:
        return 0
    first = cache[0]
    if "k" in first:
        return int(first["k"].size(2))
    return int(first["position"]) if "position" in first else 0


def execution_schedule(config: GPTConfig) -> list[tuple[int, int]]:
    """(physical layer, loop pass) per executed layer; the pass is -1 outside the loop.

    Layers [loop_start, loop_end) run `loop_count` times, so the loop costs
    (loop_count - 1) * (loop_end - loop_start) extra layer-passes per token and no parameters
    except one (d_model + 1)-parameter gate per pass.
    """
    layers = config.num_layers
    if config.loop_count == 1:
        return [(i, -1) for i in range(layers)]
    start, end = config.loop_start, config.loop_end or layers
    return (
        [(i, -1) for i in range(start)]
        + [(i, k) for k in range(config.loop_count) for i in range(start, end)]
        + [(i, -1) for i in range(end, layers)]
    )


def value_embed_layers(config: GPTConfig) -> dict[int, int]:
    """Physical layer -> value-embedding table, as in modded-nanogpt: up to 3 tables, table j
    serves layer j and layer num_layers - 1 - j. Each table is (vocab, kv_heads * head_dim)."""
    if not config.value_embeddings:
        return {}
    layers = config.num_layers
    tables = min(3, (layers + 1) // 2)
    return {**{j: j for j in range(tables)}, **{layers - 1 - j: j for j in range(tables)}}


# Parameters a continued-init model may add to an older checkpoint's state.
NEW_STATE_PREFIXES = (
    "loop_gates.",
    "value_embeds.",
    "ngram.",
    "resid_lambdas",
    "x0_lambdas",
    "mtp.",
)
# Config fields a continued-init command may change; all others must come from the checkpoint.
CONTINUE_FIELDS = frozenset(
    {
        "loop_count",
        "loop_start",
        "loop_end",
        "qk_clip",
        "muon_per_head",
        "logit_softcap",
        "weight_quant",
        "activation_bits",
        "value_embeddings",
        "residual_scalars",
        "ngram_buckets",
        "ngram_layer",
        "ngram_gated",
        "ngram_conv_kernel",
        "attn_type",
        "qsa_block",
        "qsa_topk",
        "qsa_window",
        "qsa_index_heads",
        "qsa_index_dim",
        "qsa_indexer_fp8",
        "qsa_kl_weight",
        "kv_cache_quant",
        "rope_theta",
        "context_length",
        "mtp_depth",
        "mtp_weight",
    }
)
_VALID_ATTN_UPGRADES = {("dense", "qsa"), ("gdn", "gdn_qsa")}


def migrate_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> list[str]:
    """Load an older checkpoint's `state` into `model`, which may add new-feature parameters.

    Every key of `state` must exist in the model with the same shape, and every model key
    missing from `state` must be a new-feature parameter (loop gates, value embeddings and mixes,
    n-gram tables, residual scalars, MTP heads, or QSA indexers); anything else raises. Returns
    the keys left at their fresh initialisation, so the caller can log or test them.
    """
    own = model.state_dict()
    unexpected = sorted(set(state) - set(own))
    wrong = sorted(k for k in state if k in own and state[k].shape != own[k].shape)
    missing = sorted(set(own) - set(state))
    foreign = [
        k
        for k in missing
        if not k.startswith(NEW_STATE_PREFIXES)
        and not k.endswith(".v_mix")
        and ".qsa_indexer_" not in k
    ]
    if unexpected or wrong or foreign:
        raise ValueError(
            f"checkpoint does not fit the model: unexpected={unexpected} "
            f"shape_mismatch={wrong} missing_non_new={foreign}"
        )
    model.load_state_dict(state, strict=False)
    return missing


def load_continued(
    path: str | Path, device: torch.device | None = None, **overrides: Any
) -> tuple[GPTModel, list[str]]:
    """Rebuild a checkpoint's model with `overrides` (only `CONTINUE_FIELDS`) and migrate weights.

    Unlike `train.load_model` this is not a strict load: the new-feature parameters keep their
    fresh initialisation (returned as the second value) and nothing else may differ. Supports
    Qwen4 QSA upgrades (`dense -> qsa` and `gdn -> gdn_qsa`). Optimizer state is not carried over;
    continued training starts a new optimizer.
    """
    bad = sorted(set(overrides) - CONTINUE_FIELDS)
    if bad:
        raise ValueError(f"continued init may not change {bad}; allowed: {sorted(CONTINUE_FIELDS)}")
    payload: dict[str, Any] = torch.load(
        path, map_location=device or torch.device("cpu"), weights_only=True
    )
    base_cfg = GPTConfig(**payload["config"])
    new_attn = overrides.get("attn_type", base_cfg.attn_type)
    if (
        new_attn != base_cfg.attn_type
        and (base_cfg.attn_type, new_attn) not in _VALID_ATTN_UPGRADES
    ):
        raise ValueError(
            f"continued init cannot change attn_type from {base_cfg.attn_type!r} to {new_attn!r}; "
            f"supported upgrades: {sorted(_VALID_ATTN_UPGRADES)}"
        )
    model = GPTModel(replace(base_cfg, **overrides))
    return model, migrate_state_dict(model, payload["model_state_dict"])
