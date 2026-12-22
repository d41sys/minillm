"""Declarative Lab x Technique matrix for minigpt training pipelines.

Defines every selectable training technique across Architecture, Stability, Pretraining,
Mid-Training, and Post-Training, maps published frontier-lab recipes (Qwen 4, Kimi K2/K3,
DeepSeek V4, GLM-5, Gemma 4, MiniMax, Speedrun, Baseline) into a single inspectable tick matrix,
and lets users tick/untick individual techniques to compose custom pipelines.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from minigpt.model import GPTConfig


@dataclass(frozen=True)
class Technique:
    """One selectable axis (boolean tick or choice) in the training pipeline matrix."""

    key: str
    category: str
    label: str
    kind: str  # "bool" or "choice"
    default: bool | str
    choices: tuple[str, ...] = ()
    description: str = ""


TECHNIQUES: tuple[Technique, ...] = (
    # Architecture
    Technique(
        "modern_block",
        "Architecture",
        "Modern Block",
        "choice",
        "gpt2",
        ("gpt2", "swiglu", "relu2"),
        "LayerNorm+GELU+learned pos (gpt2) vs RMSNorm+RoPE+SwiGLU (swiglu) or ReLU^2 (relu2)",
    ),
    Technique(
        "attention",
        "Architecture",
        "Attention",
        "choice",
        "dense",
        ("dense", "gdn", "gdn_qsa", "qsa", "csa", "differential"),
        "Dense MHA/GQA, 3:1 GDN:dense, 3:1 GDN:QSA, all-QSA, DeepSeek CSA, or Differential",
    ),
    Technique(
        "residual",
        "Architecture",
        "Residual Stream",
        "choice",
        "plain",
        ("plain", "gated", "mhc", "attnres", "x0"),
        "Plain pre-LN, Qwen 4-stream Gated Residual, DeepSeek 4-stream mHC, Kimi AttnRes, or x0+V",
    ),
    Technique(
        "moe",
        "Architecture",
        "Sparse MoE",
        "bool",
        False,
        (),
        "Routed + shared experts with aux-loss-free bias balancing",
    ),
    Technique(
        "ple",
        "Architecture",
        "N-gram PLE",
        "choice",
        "off",
        ("off", "plain", "gated"),
        "Hashed bigram+trigram embedding table: plain (Engram/Gemma4) or gated+Conv1D (Qwen4)",
    ),
    Technique(
        "mtp",
        "Architecture",
        "Multi-Token Pred",
        "bool",
        False,
        (),
        "Auxiliary MTP drafting head (depth 1) trained alongside next-token CE",
    ),
    Technique(
        "loop",
        "Architecture",
        "Looped Layers",
        "bool",
        False,
        (),
        "GLM-5.4 style gated looping over middle physical layers (loop_count=2)",
    ),
    # Stability
    Technique(
        "qk_norm",
        "Stability",
        "QK-Norm",
        "bool",
        False,
        (),
        "Per-head RMSNorm on Q and K before RoPE (Qwen / Gemma 3-4)",
    ),
    Technique(
        "qk_clip",
        "Stability",
        "QK-Clip",
        "bool",
        False,
        (),
        "Kimi K2 post-step head weight rescaling when max attention logit > tau=100",
    ),
    Technique(
        "logit_softcap",
        "Stability",
        "Logit Soft-Cap",
        "bool",
        False,
        (),
        "Gemma 2 / Speedrun soft-capping: cap * tanh(logits / cap)",
    ),
    # Pretraining
    Technique(
        "optimizer",
        "Pretraining",
        "Optimizer",
        "choice",
        "adamw",
        ("adamw", "muon", "muon_per_head"),
        "AdamW, Muon on 2D block matrices, or per-head split Muon (Qwen4 / GLM-5 / K2)",
    ),
    Technique(
        "lr_schedule",
        "Pretraining",
        "LR Schedule",
        "choice",
        "cosine",
        ("cosine", "wsd", "constant"),
        "Cosine decay, Warmup-Stable-Decay (WSD), or constant LR",
    ),
    # Mid-Training
    Technique(
        "qsa_distill",
        "Mid-Training",
        "QSA KL Distill",
        "bool",
        False,
        (),
        "Stage 2a frozen-backbone KL indexer distillation + Stage 2b sparse QSA adaptation",
    ),
    Technique(
        "kv_qat",
        "Mid-Training",
        "KV-Cache QAT",
        "choice",
        "none",
        ("none", "fp8", "nvfp4"),
        "STE fake quantization on attention K/V caches (Qwen4 NVFP4 / FP8)",
    ),
    Technique(
        "weight_qat",
        "Mid-Training",
        "Weight QAT",
        "choice",
        "none",
        ("none", "int4", "int8", "ternary"),
        "STE fake quantization on block Linear weights (Kimi K3 / DeepSeek V4 / Gemma 4 / BitNet)",
    ),
    # Post-Training
    Technique(
        "rl_algo",
        "Post-Training",
        "RL Algorithm",
        "choice",
        "dpo",
        ("dpo", "ppo", "cai", "grpo", "gspo", "dapo", "cispo"),
        "DPO, RLHF-PPO, Constitutional AI, GRPO, Qwen GSPO, ByteDance DAPO, or MiniMax CISPO",
    ),
    Technique(
        "opd",
        "Post-Training",
        "On-Policy Distill",
        "bool",
        False,
        (),
        "Strong-to-weak / cross-stage / multi-teacher reverse-KL on-policy distillation",
    ),
    Technique(
        "effort_control",
        "Post-Training",
        "Effort Control",
        "bool",
        False,
        (),
        "Effort-conditioned reasoning budgets with decaying length penalty",
    ),
)

TECHNIQUE_BY_KEY: dict[str, Technique] = {t.key: t for t in TECHNIQUES}

# Shorthand tick names so users can write `--tick gdn_qsa --tick gated_ple --tick nvfp4`.
TICK_ALIASES: dict[str, tuple[str, bool | str]] = {
    "modern_block": ("modern_block", "swiglu"),
    "swiglu": ("modern_block", "swiglu"),
    "relu2": ("modern_block", "relu2"),
    "gpt2": ("modern_block", "gpt2"),
    "dense": ("attention", "dense"),
    "gdn": ("attention", "gdn"),
    "gdn_qsa": ("attention", "gdn_qsa"),
    "qsa": ("attention", "qsa"),
    "csa": ("attention", "csa"),
    "differential": ("attention", "differential"),
    "gated": ("residual", "gated"),
    "gated_residual": ("residual", "gated"),
    "mhc": ("residual", "mhc"),
    "attnres": ("residual", "attnres"),
    "x0": ("residual", "x0"),
    "ple": ("ple", "gated"),
    "plain_ple": ("ple", "plain"),
    "gated_ple": ("ple", "gated"),
    "engram": ("ple", "plain"),
    "adamw": ("optimizer", "adamw"),
    "muon": ("optimizer", "muon"),
    "muon_per_head": ("optimizer", "muon_per_head"),
    "cosine": ("lr_schedule", "cosine"),
    "wsd": ("lr_schedule", "wsd"),
    "constant": ("lr_schedule", "constant"),
    "fp8": ("kv_qat", "fp8"),
    "nvfp4": ("kv_qat", "nvfp4"),
    "int4": ("weight_qat", "int4"),
    "int8": ("weight_qat", "int8"),
    "ternary": ("weight_qat", "ternary"),
    "dpo": ("rl_algo", "dpo"),
    "ppo": ("rl_algo", "ppo"),
    "cai": ("rl_algo", "cai"),
    "grpo": ("rl_algo", "grpo"),
    "gspo": ("rl_algo", "gspo"),
    "dapo": ("rl_algo", "dapo"),
    "cispo": ("rl_algo", "cispo"),
}

LAB_GROUPS: dict[str, tuple[str, ...]] = {
    "frontier": (
        "qwen4",
        "deepseek_v4",
        "kimi_k3",
        "glm5",
        "gemma4",
        "llama4",
        "gpt_oss",
        "claude_cai",
    ),
    "chinese": (
        "qwen3",
        "qwen35",
        "qwen4",
        "deepseek_v3",
        "deepseek_v4",
        "kimi_k2",
        "kimi_k3",
        "glm5",
        "glm54_loop",
        "minimax",
        "seed_dapo",
        "step35",
        "hunyuan4",
        "ernie5",
    ),
    "western": (
        "gemma4",
        "llama4",
        "gpt_oss",
        "claude_cai",
        "olmo_hybrid",
        "mistral_magistral",
        "nemotron3",
    ),
    "research": (
        "baseline",
        "speedrun",
        "bitnet",
        "diff_transformer",
    ),
}


@dataclass(frozen=True)
class PipelineSpec:
    """Declarative training-pipeline selection (one column of the Lab x Technique matrix)."""

    name: str
    family: str = "reference"
    description: str = ""
    source: str = ""

    # Architecture
    modern_block: str = "gpt2"
    attention: str = "dense"
    residual: str = "plain"
    moe: bool = False
    ple: str = "off"
    mtp: bool = False
    loop: bool = False

    # Stability
    qk_norm: bool = False
    qk_clip: bool = False
    logit_softcap: bool = False

    # Pretraining
    optimizer: str = "adamw"
    lr_schedule: str = "cosine"

    # Mid-Training
    qsa_distill: bool = False
    kv_qat: str = "none"
    weight_qat: str = "none"

    # Post-Training
    rl_algo: str = "dpo"
    opd: bool = False
    effort_control: bool = False

    def __post_init__(self) -> None:
        for tech in TECHNIQUES:
            val = getattr(self, tech.key)
            if tech.kind == "bool" and not isinstance(val, bool):
                raise ValueError(f"{tech.key} must be bool, got {val!r}")
            if tech.kind == "choice" and val not in tech.choices:
                raise ValueError(f"{tech.key} must be one of {tech.choices}, got {val!r}")

    def optimizer_name(self) -> str:
        """Underlying `train.configure_optimizers` name ('adamw' or 'muon')."""
        return "muon" if self.optimizer in ("muon", "muon_per_head") else "adamw"

    def uses_qsa(self) -> bool:
        return self.attention in ("qsa", "gdn_qsa")

    def needs_midtrain(self) -> bool:
        return self.qsa_distill or self.kv_qat != "none" or self.weight_qat != "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LAB_MATRIX: dict[str, PipelineSpec] = {
    "baseline": PipelineSpec(
        name="baseline",
        family="reference",
        description="Classic GPT-2 pre-LN dense transformer, AdamW + cosine, SFT + DPO",
        source="GPT-2 / minigpt default",
    ),
    # --- Alibaba Qwen -------------------------------------------------------------------------
    "qwen3": PipelineSpec(
        name="qwen3",
        family="qwen",
        description=(
            "Dense/MoE GQA with QK-Norm, AdamW, GSPO sequence-level RL, "
            "strong-to-weak OPD, and thinking effort control"
        ),
        source="Alibaba Qwen3 (arXiv 2505.09388, GSPO arXiv 2507.18071)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="gspo",
        opd=True,
        effort_control=True,
    ),
    "qwen35": PipelineSpec(
        name="qwen35",
        family="qwen",
        description=(
            "3:1 Gated DeltaNet : attention hybrid MoE, GSPO RL, strong-to-weak OPD, "
            "and effort control (toy GDN preset without QSA)"
        ),
        source="Alibaba Qwen3.5 (HF Qwen3.5-4B / 397B-A17B, Feb 2026)",
        modern_block="swiglu",
        attention="gdn",
        residual="plain",
        moe=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="gspo",
        opd=True,
        effort_control=True,
    ),
    "qwen4": PipelineSpec(
        name="qwen4",
        family="qwen",
        description=(
            "3:1 GDN:QSA hybrid, 4-stream Gated Residual, MoE, gated/Conv1D PLE, MTP, "
            "per-head Muon + WSD, 2-stage QSA KL distillation, NVFP4 KV-QAT, GSPO + OPD"
        ),
        source="Alibaba Qwen3.8-Flash-Next / Qwen4-35B-A3B / Qwen4-Max (Aug-Nov 2026)",
        modern_block="swiglu",
        attention="gdn_qsa",
        residual="gated",
        moe=True,
        ple="gated",
        mtp=True,
        qk_norm=True,
        optimizer="muon_per_head",
        lr_schedule="wsd",
        qsa_distill=True,
        kv_qat="nvfp4",
        rl_algo="gspo",
        opd=True,
        effort_control=True,
    ),
    # --- DeepSeek -----------------------------------------------------------------------------
    "deepseek_v3": PipelineSpec(
        name="deepseek_v3",
        family="deepseek",
        description=(
            "DeepSeekMoE with aux-loss-free balancing, MTP depth 1, GRPO verifiable RL "
            "(R1 / V3 family)"
        ),
        source="DeepSeek-V3 (arXiv 2412.19437) / DeepSeek-R1 (arXiv 2501.12948)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        mtp=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="grpo",
        effort_control=True,
    ),
    "deepseek_v4": PipelineSpec(
        name="deepseek_v4",
        family="deepseek",
        description=(
            "Compressed Sparse Attention (CSA), 4-stream mHC, DeepSeekMoE, Engram N-gram table, "
            "MTP, Muon + WSD, int4 weight QAT, GRPO + multi-teacher OPD + effort control"
        ),
        source="DeepSeek-V4 / V4.1-Flash (arXiv 2606.19348, 2609.19969, Engram 2601.07372)",
        modern_block="swiglu",
        attention="csa",
        residual="mhc",
        moe=True,
        ple="plain",
        mtp=True,
        optimizer="muon",
        lr_schedule="wsd",
        weight_qat="int4",
        rl_algo="grpo",
        opd=True,
        effort_control=True,
    ),
    # --- Moonshot Kimi ------------------------------------------------------------------------
    "kimi_k2": PipelineSpec(
        name="kimi_k2",
        family="kimi",
        description=(
            "Dense MoE with MuonClip (per-head Muon + QK-Clip tau=100), WSD, GRPO + effort"
        ),
        source="Moonshot Kimi K2 (arXiv 2507.20534)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        qk_clip=True,
        optimizer="muon_per_head",
        lr_schedule="wsd",
        rl_algo="grpo",
        effort_control=True,
    ),
    "kimi_k3": PipelineSpec(
        name="kimi_k3",
        family="kimi",
        description=(
            "3:1 linear-attention hybrid (GDN), Attention Residuals (AttnRes), MoE, "
            "Muon + WSD, int4 weight QAT, multi-teacher OPD + effort control"
        ),
        source="Moonshot Kimi K3 (arXiv 2607.24653, AttnRes arXiv 2603.15031)",
        modern_block="swiglu",
        attention="gdn",
        residual="attnres",
        moe=True,
        optimizer="muon",
        lr_schedule="wsd",
        weight_qat="int4",
        rl_algo="grpo",
        opd=True,
        effort_control=True,
    ),
    # --- Zhipu / Z.ai GLM ---------------------------------------------------------------------
    "glm5": PipelineSpec(
        name="glm5",
        family="glm",
        description=(
            "Sparse indexer attention (QSA), MoE, MTP, QK-Norm, per-head Muon Split, "
            "indexer KL distillation, DAPO async RL + cross-stage OPD + effort control"
        ),
        source="Zhipu GLM-5 / GLM-5.2 (arXiv 2602.15763)",
        modern_block="swiglu",
        attention="qsa",
        residual="plain",
        moe=True,
        mtp=True,
        qk_norm=True,
        optimizer="muon_per_head",
        lr_schedule="cosine",
        qsa_distill=True,
        rl_algo="dapo",
        opd=True,
        effort_control=True,
    ),
    "glm54_loop": PipelineSpec(
        name="glm54_loop",
        family="glm",
        description=(
            "GLM-5.4 Loop Transformer: gated looping of middle layers (loop_count=2), "
            "sparse QSA + indexer KL distillation, MTP, per-head Muon + WSD, DAPO + OPD"
        ),
        source="Z.ai GLM-5.4 Loop Transformer (Nov 2026)",
        modern_block="swiglu",
        attention="qsa",
        residual="plain",
        moe=False,
        mtp=True,
        loop=True,
        qk_norm=True,
        optimizer="muon_per_head",
        lr_schedule="wsd",
        qsa_distill=True,
        rl_algo="dapo",
        opd=True,
        effort_control=True,
    ),
    # --- MiniMax / ByteDance Seed / StepFun / Tencent Hunyuan / Baidu ERNIE -------------------
    "minimax": PipelineSpec(
        name="minimax",
        family="minimax",
        description=(
            "Block-sparse attention (QSA/MSA) with indexer KL distillation, MoE, QK-Norm, CISPO RL"
        ),
        source="MiniMax M1 / M3 MSA (arXiv 2506.13585, arXiv 2606.13392)",
        modern_block="swiglu",
        attention="qsa",
        residual="plain",
        moe=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        qsa_distill=True,
        rl_algo="cispo",
    ),
    "seed_dapo": PipelineSpec(
        name="seed_dapo",
        family="seed",
        description=(
            "Sparse MoE with QK-Norm and ByteDance DAPO RL (Clip-Higher, Dynamic Sampling, "
            "token-mean loss, thinking budget)"
        ),
        source="ByteDance Seed1.5-Thinking / Seed-OSS / DAPO (arXiv 2503.14476, 2504.13914)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="dapo",
        effort_control=True,
    ),
    "step35": PipelineSpec(
        name="step35",
        family="stepfun",
        description=(
            "Sparse MoE with sparse attention + KL indexer distillation, MTP drafting head, "
            "QK-Norm, WSD, verifiable + preference RL"
        ),
        source="StepFun Step-3.5 Flash / Step-5 (arXiv 2602.10604)",
        modern_block="swiglu",
        attention="qsa",
        residual="plain",
        moe=True,
        mtp=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="wsd",
        qsa_distill=True,
        rl_algo="grpo",
        effort_control=True,
    ),
    "hunyuan4": PipelineSpec(
        name="hunyuan4",
        family="hunyuan",
        description=(
            "Sparse MoE with Engram N-gram table, sparse IndexPool/QSA attention, QK-Norm, "
            "WSD, self-distillation (OPD) + RL"
        ),
        source="Tencent Hunyuan-T1 / Hy4-Flash (arXiv 2505.15431, 2609.27284)",
        modern_block="swiglu",
        attention="qsa",
        residual="plain",
        moe=True,
        ple="plain",
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="wsd",
        qsa_distill=True,
        rl_algo="grpo",
        opd=True,
        effort_control=True,
    ),
    "ernie5": PipelineSpec(
        name="ernie5",
        family="ernie",
        description=(
            "Sparse MoE with QK-Norm, WSD, 8-bit QAT, multi-teacher OPD + online RL"
        ),
        source="Baidu ERNIE 4.5 / ERNIE 5.0 (arXiv 2602.04705)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="wsd",
        weight_qat="int8",
        rl_algo="grpo",
        opd=True,
    ),
    # --- Google DeepMind / Meta / OpenAI / Anthropic / Ai2 / Mistral / NVIDIA -----------------
    "gemma4": PipelineSpec(
        name="gemma4",
        family="google",
        description=(
            "Dense modern GQA block, Per-Layer Embeddings, MTP drafter, QK-Norm, "
            "AdamW, int4 QAT, on-policy distillation (GKD) + thinking effort"
        ),
        source="Google Gemma 3 / Gemma 4 (arXiv 2503.19786, arXiv 2607.02770)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        ple="plain",
        mtp=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        weight_qat="int4",
        rl_algo="dpo",
        opd=True,
        effort_control=True,
    ),
    "llama4": PipelineSpec(
        name="llama4",
        family="meta",
        description=(
            "Sparse MoE (Scout / Maverick style), SwiGLU + RoPE + GQA + QK-Norm, "
            "online verifiable RL"
        ),
        source="Meta Llama 4 Scout / Maverick (2025)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="grpo",
    ),
    "gpt_oss": PipelineSpec(
        name="gpt_oss",
        family="openai",
        description=(
            "OpenAI gpt-oss-120b/20b proxy: sparse MoE, 4-bit MXFP4/int4 weight QAT, "
            "distillation (OPD) + verifiable CoT RL + effort levels"
        ),
        source="OpenAI gpt-oss (arXiv 2508.10925; o-series RL algorithm unpublished)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        optimizer="adamw",
        lr_schedule="cosine",
        weight_qat="int4",
        rl_algo="grpo",
        opd=True,
        effort_control=True,
    ),
    "claude_cai": PipelineSpec(
        name="claude_cai",
        family="anthropic",
        description=(
            "Anthropic Constitutional AI (SL-CAI + RL-CAI + classifier guard) on a modern "
            "dense proxy (frontier Claude architecture is unpublished)"
        ),
        source="Anthropic CAI (arXiv 2212.08073), Constitutional Classifiers++ (arXiv 2601.04603)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="cai",
    ),
    "olmo_hybrid": PipelineSpec(
        name="olmo_hybrid",
        family="ai2",
        description=(
            "3:1 Gated DeltaNet : attention hybrid (dense FFN), WSD schedule, open verifiable RL"
        ),
        source="Ai2 OLMo 3 / OLMo Hybrid (2025-2026)",
        modern_block="swiglu",
        attention="gdn",
        residual="plain",
        moe=False,
        optimizer="adamw",
        lr_schedule="wsd",
        rl_algo="grpo",
    ),
    "mistral_magistral": PipelineSpec(
        name="mistral_magistral",
        family="mistral",
        description=(
            "Sparse MoE + GQA + QK-Norm, group-centered batch-normalised GRPO + effort control"
        ),
        source="Mistral AI / Magistral (2025-2026)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        moe=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="grpo",
        effort_control=True,
    ),
    "nemotron3": PipelineSpec(
        name="nemotron3",
        family="nvidia",
        description=(
            "Hybrid linear+sparse MoE (GDN:QSA), MTP, QK-Norm, WSD, QSA KL distillation, "
            "NVFP4 KV-QAT, verifiable RL + effort control"
        ),
        source="NVIDIA Nemotron-3 / Super / Blackwell NVFP4 recipes (2026)",
        modern_block="swiglu",
        attention="gdn_qsa",
        residual="plain",
        moe=True,
        mtp=True,
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="wsd",
        qsa_distill=True,
        kv_qat="nvfp4",
        rl_algo="grpo",
        effort_control=True,
    ),
    # --- Research / Speedrun Architectures ----------------------------------------------------
    "bitnet": PipelineSpec(
        name="bitnet",
        family="research",
        description=(
            "BitNet b1.58: ternary {-1, 0, +1} weight QAT (STE) on a modern RMSNorm+SwiGLU+RoPE "
            "backbone with QK-Norm and WSD"
        ),
        source="Microsoft BitNet b1.58 (arXiv 2402.17764)",
        modern_block="swiglu",
        attention="dense",
        residual="plain",
        qk_norm=True,
        optimizer="adamw",
        lr_schedule="wsd",
        weight_qat="ternary",
        rl_algo="dpo",
    ),
    "diff_transformer": PipelineSpec(
        name="diff_transformer",
        family="research",
        description=(
            "Differential Attention (two subtracted softmax maps per head) on a modern backbone"
        ),
        source="Microsoft Differential Transformer (arXiv 2410.05258)",
        modern_block="swiglu",
        attention="differential",
        residual="plain",
        optimizer="adamw",
        lr_schedule="cosine",
        rl_algo="dpo",
    ),
    "speedrun": PipelineSpec(
        name="speedrun",
        family="research",
        description=(
            "Dense ReLU^2 + RoPE + QK-Norm + x0/value residuals + logit soft-cap, Muon + WSD"
        ),
        source="modded-nanogpt / minigpt v2",
        modern_block="relu2",
        attention="dense",
        residual="x0",
        qk_norm=True,
        logit_softcap=True,
        optimizer="muon",
        lr_schedule="wsd",
        rl_algo="grpo",
    ),
}


def list_presets(group: str | None = None) -> list[str]:
    """Ordered names of built-in lab presets, optionally filtered by `LAB_GROUPS`."""
    if group is None or group == "all":
        return list(LAB_MATRIX)
    if group not in LAB_GROUPS:
        raise ValueError(f"unknown group {group!r}; choose from ['all', *{sorted(LAB_GROUPS)}]")
    return list(LAB_GROUPS[group])


def get_preset(name: str) -> PipelineSpec:
    """Return a built-in lab `PipelineSpec` by name."""
    if name not in LAB_MATRIX:
        raise ValueError(f"unknown preset {name!r}; choose from {list_presets()}")
    return LAB_MATRIX[name]


def _parse_tick(item: str) -> tuple[str, bool | str]:
    """Parse one tick token: `'key=val'`, a boolean technique key, or a shorthand alias."""
    token = item.strip().lower().replace("-", "_")
    if "=" in token:
        key, raw = token.split("=", 1)
        if key not in TECHNIQUE_BY_KEY:
            raise ValueError(
                f"unknown technique {key!r}; valid keys: {sorted(TECHNIQUE_BY_KEY)}"
            )
        tech = TECHNIQUE_BY_KEY[key]
        if tech.kind == "bool":
            if raw in ("1", "true", "yes", "on"):
                return key, True
            if raw in ("0", "false", "no", "off"):
                return key, False
            raise ValueError(f"boolean technique {key!r} expects true/false, got {raw!r}")
        if raw not in tech.choices:
            raise ValueError(f"{key!r} must be one of {tech.choices}, got {raw!r}")
        return key, raw
    if token in TECHNIQUE_BY_KEY:
        tech = TECHNIQUE_BY_KEY[token]
        if tech.kind == "bool":
            return token, True
        if token in TICK_ALIASES:
            return TICK_ALIASES[token]
        raise ValueError(
            f"choice technique {token!r} needs a value: {token}=<{'|'.join(tech.choices)}>"
        )
    if token in TICK_ALIASES:
        return TICK_ALIASES[token]
    raise ValueError(
        f"unknown tick {item!r}; use a technique key ({sorted(TECHNIQUE_BY_KEY)}), "
        "'key=value', or a shorthand value like 'gdn_qsa', 'attnres', 'nvfp4', 'gspo'"
    )


def apply_ticks(
    spec: PipelineSpec,
    *,
    tick: tuple[str, ...] | list[str] = (),
    untick: tuple[str, ...] | list[str] = (),
    name: str | None = None,
) -> PipelineSpec:
    """Return a new `PipelineSpec` with requested techniques ticked on or unticked to default."""
    updates: dict[str, Any] = {}
    for item in untick:
        key = item.strip().lower().replace("-", "_")
        if key not in TECHNIQUE_BY_KEY:
            if key in TICK_ALIASES:
                key = TICK_ALIASES[key][0]
            else:
                raise ValueError(
                    f"unknown untick {item!r}; valid keys: {sorted(TECHNIQUE_BY_KEY)}"
                )
        updates[key] = TECHNIQUE_BY_KEY[key].default
    for item in tick:
        key, val = _parse_tick(item)
        updates[key] = val
    if name is not None:
        updates["name"] = name
    elif updates:
        updates["name"] = f"{spec.name}+custom"
    return replace(spec, **updates)


def build_config(
    spec: PipelineSpec,
    *,
    vocab_size: int = 1024,
    context_length: int = 256,
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    num_kv_heads: int | None = None,
    d_ff: int | None = None,
    dropout: float = 0.0,
    hc_streams: int = 4,
    n_experts: int = 8,
    n_shared_experts: int = 1,
    moe_top_k: int = 2,
    ngram_buckets: int = 2048,
    ngram_layer: int | None = None,
    ngram_conv_kernel: int = 4,
    mtp_depth: int = 1,
    mtp_weight: float = 0.3,
    qsa_block: int = 4,
    qsa_topk: int = 16,
    qsa_window: int = 8,
    qsa_index_heads: int = 4,
    qsa_index_dim: int = 32,
    qsa_indexer_fp8: bool = False,
    qsa_kl_weight: float | None = None,
    rope_theta: float = 10000.0,
    include_midtrain_qat: bool = True,
) -> GPTConfig:
    """Compile a `PipelineSpec` into a validated `GPTConfig` at the chosen toy dimensions."""
    is_modern = spec.modern_block != "gpt2"
    pos_encoding = "rope" if is_modern else "learned"
    norm = "rmsnorm" if is_modern else "layernorm"
    mlp_type = "gelu" if spec.modern_block == "gpt2" else spec.modern_block
    bias = not is_modern

    attn_type = spec.attention
    if attn_type == "gdn_qsa" and num_layers < 4:
        # 3:1 GDN:QSA needs >= 4 layers for at least one QSA layer; fall back to all-QSA.
        attn_type = "qsa"

    gqa_supported = attn_type in ("dense", "qsa", "gdn_qsa")
    if num_kv_heads is None:
        resolved_kv = (
            max(1, num_heads // 2) if (is_modern and gqa_supported and num_heads >= 2) else 0
        )
    else:
        resolved_kv = num_kv_heads

    res_type = "plain"
    streams = 1
    x0_res = False
    val_res = False
    if spec.residual == "gated":
        res_type, streams = "gated", max(2, hc_streams)
    elif spec.residual == "mhc":
        res_type, streams = "plain", max(2, hc_streams)
    elif spec.residual == "attnres":
        res_type, streams = "attnres", 1
    elif spec.residual == "x0":
        x0_res, val_res = True, True

    use_ple = spec.ple != "off"
    resolved_ng_layer = (
        ngram_layer if ngram_layer is not None else (1 if num_layers > 1 else 0)
    )
    use_loop = spec.loop
    loop_count = 2 if use_loop else 1
    loop_start = num_layers // 4 if use_loop and num_layers >= 4 else 0
    loop_end = (num_layers - loop_start) if use_loop and num_layers >= 4 else 0

    return GPTConfig(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=resolved_kv,
        d_ff=d_ff,
        dropout=dropout,
        bias=bias,
        use_sdpa=True,
        pos_encoding=pos_encoding,
        norm=norm,
        mlp_type=mlp_type,
        rope_theta=rope_theta,
        attn_type=attn_type,
        residual_type=res_type,
        hc_streams=streams,
        x0_residual=x0_res,
        value_residual=val_res,
        n_experts=n_experts if spec.moe else 0,
        n_shared_experts=n_shared_experts,
        moe_top_k=moe_top_k,
        ngram_buckets=ngram_buckets if use_ple else 0,
        ngram_layer=resolved_ng_layer if use_ple else 1,
        ngram_gated=spec.ple == "gated",
        ngram_conv_kernel=ngram_conv_kernel if spec.ple == "gated" else 4,
        mtp_depth=mtp_depth if spec.mtp else 0,
        mtp_weight=mtp_weight,
        loop_count=loop_count,
        loop_start=loop_start,
        loop_end=loop_end,
        qk_norm=spec.qk_norm,
        qk_clip=100.0 if spec.qk_clip else 0.0,
        logit_softcap=15.0 if spec.logit_softcap else 0.0,
        muon_per_head=spec.optimizer == "muon_per_head",
        qsa_block=qsa_block,
        qsa_topk=qsa_topk,
        qsa_window=qsa_window,
        qsa_index_heads=qsa_index_heads,
        qsa_index_dim=qsa_index_dim,
        qsa_indexer_fp8=qsa_indexer_fp8,
        qsa_kl_weight=(
            (0.05 if spec.qsa_distill else 0.0)
            if qsa_kl_weight is None
            else qsa_kl_weight
        )
        if attn_type in ("qsa", "gdn_qsa")
        else 0.0,
        kv_cache_quant=spec.kv_qat if include_midtrain_qat else "none",
        weight_quant=spec.weight_qat if include_midtrain_qat else "none",
    )


def _cell(tech: Technique, value: bool | str) -> str:
    if tech.kind == "bool":
        return "✓" if value else "·"
    if value in ("none", "off"):
        return "·"
    return str(value)


def format_matrix(
    labs: list[str] | tuple[str, ...] | None = None,
    *,
    group: str | None = None,
    fmt: str = "table",
) -> str:
    """Render the Lab x Technique tick matrix as an ASCII table or Markdown table."""
    names = list(labs) if labs is not None else list_presets(group)
    specs = [get_preset(n) for n in names]
    headers = ["Stage", "Technique", *names]
    rows = [
        [
            tech.category,
            f"{tech.label} ({tech.key})",
            *[_cell(tech, getattr(s, tech.key)) for s in specs],
        ]
        for tech in TECHNIQUES
    ]
    if fmt == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(r) + " |" for r in rows),
        ]
        return "\n".join(lines)
    if fmt != "table":
        raise ValueError(f"fmt must be 'table' or 'markdown', got {fmt!r}")
    widths = [max(len(headers[c]), *(len(r[c]) for r in rows)) for c in range(len(headers))]

    def _fmt_row(r: list[str]) -> str:
        return "  ".join(
            val.ljust(widths[i]) if i < 2 else val.center(widths[i]) for i, val in enumerate(r)
        )

    sep = "  ".join("-" * w for w in widths)
    out = [_fmt_row(headers), sep]
    prev_cat = ""
    for r in rows:
        if prev_cat and r[0] != prev_cat:
            out.append(sep)
        prev_cat = r[0]
        out.append(_fmt_row(r))
    return "\n".join(out)


def posttrain_commands(spec: PipelineSpec, checkpoint: str) -> dict[str, Any]:
    """Generate the concrete Stage 3 post-training commands matching `spec`'s ticked techniques."""
    sft_cmd = f"minigpt sft --base {checkpoint} --bf16 --lr-schedule cosine --select-best"
    if spec.rl_algo == "dpo":
        rl_cmd = "minigpt dpo --beta 0.1 --nll-alpha 0.2"
    elif spec.rl_algo == "ppo":
        rl_cmd = "minigpt reward-model && minigpt ppo"
    elif spec.rl_algo == "cai":
        rl_cmd = (
            "minigpt cai-data --stage sl && minigpt cai-train --stage sl && "
            "minigpt cai-data --stage rl && minigpt cai-train --stage rl"
        )
    else:
        parts = ["minigpt grpo"]
        if spec.rl_algo == "gspo":
            parts.append("--policy-loss gspo --clip-eps 3e-4 --clip-eps-high 4e-4 --fill-batch")
        elif spec.rl_algo == "dapo":
            parts.append("--clip-eps 0.2 --clip-eps-high 0.28 --loss-agg token-mean --fill-batch")
        elif spec.rl_algo == "cispo":
            parts.append("--policy-loss cispo --clip-eps 0.2 --clip-eps-high 0.28")
        if spec.effort_control:
            parts.append("--efforts 1,9")
        rl_cmd = " ".join(parts)
    cmds: dict[str, Any] = {
        "sft": sft_cmd,
        "rl_algo": spec.rl_algo,
        "rl": rl_cmd,
        "effort_control": spec.effort_control,
        "opd": "minigpt opd" if spec.opd else None,
    }
    return cmds
