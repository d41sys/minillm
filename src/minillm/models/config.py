"""Model configuration dataclass and validation for miniLLM architectures."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from minillm.train.quantization import check_kv_mode, check_mode

# Per-layer decode cache; empty dict = nothing cached. Dense attention: {"k", "v"}, each
# (B, heads, T, head_dim). Compressed sparse attention adds "comp" / "index" (B, finished blocks,
# dim) and "pending" (B, < csa_block, d_model), the inputs of the unfinished block. Gated-delta
# layers keep {"S", "position"} (no "k"); the layer that adds the n-gram embedding also keeps
# "ngram_prefix" (B, <= 2), the last token ids seen. One entry per executed layer (`schedule`).
LayerCache = dict[str, torch.Tensor]


@dataclass
class LLMConfig:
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
