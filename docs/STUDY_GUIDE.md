# miniLLM Study Guide — Reading the Codebase & Training Multiple LLM Architectures

This guide maps out the reading order for the `minillm` codebase—from a byte-level BPE tokenizer and basic Transformer up to frontier-lab techniques (DeepSeek, Qwen, Kimi, Mistral, GLM, Gemma, Llama)—all runnable at toy scale on a single machine.

---

## 1. Repository Layout (8 Subpackages Following the LLM Lifecycle)

```text
src/minillm/
├── data/        # Stage 1: BPE tokenizer, datasets, deduplication & contamination checks
├── models/      # Stage 2: Architectures (Config, Attention, MoE, Hybrid, Transformer)
├── train/       # Stage 3: Pretraining loop, optimizers (AdamW/Muon), DDP, quantization, LoRA
├── posttrain/   # Stage 4: SFT, DPO, RLHF/PPO, GRPO, OPD, Constitutional AI, Coding/Tool RL
├── eval/        # Stage 5: Benchmarks, paired bootstrap CI/MDE, leaderboard, auto-experiment loop
├── serving/     # Stage 6: KV cache, speculative decoding (MTP), batching engine & benchmark
├── pipelines/   # Stage 7: Lab × Technique matrix (25 presets) & multi-stage runner
└── cli/         # Entry point (`parser.py` lightweight + `app.py` lazy-loaded)
```

---

## 2. Recommended Reading Order (6 Tracks)

### Track 1 — Data & Tokenization (`src/minillm/data/`)
1. `data/bpe.py` — Byte-level BPE trainer, merge rules, GPT-2 pre-tokenization regex, encode/decode, special tokens.
2. `data/dataset.py` — Sliding-window `(x, y)` next-token dataset, `RandomWindowLoader`, `MixedLoader` (replay mixing for continued pretraining).
3. `data/hygiene.py` — Quality filtering, exact/near deduplication, and verbatim benchmark contamination checks.

### Track 2 — Model Architectures (`src/minillm/models/`)
1. `models/config.py` — `LLMConfig`: every architectural dial (MHA vs GQA, RoPE vs learned positions, RMSNorm vs LayerNorm, SwiGLU vs ReLU², Sparse MoE, Hybrid Attention, Residual streams).
2. `models/attention.py` — `RMSNorm`, `apply_rope`, `CausalSelfAttention` (MHA/GQA + KV cache + QK-norm + QK-clip), and `CompressedSparseAttention` (DeepSeek CSA style).
3. `models/moe.py` — `FeedForward` (GELU/SwiGLU/ReLU²), `MoEFeedForward` (routed + shared experts + auxiliary-loss-free bias balancing), `HyperConnection` (`mHC` + Sinkhorn).
4. `models/model.py` — `TransformerBlock`, `MTPModule` (Multi-Token Prediction drafting head), and `LLMModel` (full assembly + KV-cached `generate`).
5. **Frontier Attention & Residual Variants:**
   - `models/linear_attention.py` — Gated DeltaNet (`GDN`, linear attention for long context).
   - `models/qsa.py` & `models/qwen4.py` — Qwen Sparse Attention (`QSA`) & 3:1 `GDN:QSA` hybrid pipeline.
   - `models/residual.py` — `GatedResidual` (Qwen) and `AttentionResidual` (`AttnRes`, Kimi).
   - `models/differential.py` — Differential Attention.
   - `models/ngram.py` — Hashed N-gram / PLE embeddings (DeepSeek Engram / Gemma 4 / Qwen 4).

### Track 3 — Pretraining, Optimizers & Distributed (`src/minillm/train/`)
1. `train/optim.py` — `AdamW`, **`Muon`** (hybrid Newton-Schulz orthogonalization + `MuonAdamW`), `apply_qk_clip` (Kimi K2), and LR schedules (`warmup` + `cosine` / `WSD`).
2. `train/checkpoint.py` — Atomic checkpoint save/load and RNG state capture for exact resume.
3. `train/train.py` — Core pretraining loop: gradient accumulation, BF16/FP16 autocast, `torch.compile`, `flops_per_token` (MFU estimation), and DDP.
4. `train/distributed.py`, `train/quantization.py` (STE fake-quant INT8/INT4/Ternary/NVFP4), `train/lora.py`, `train/diffusion.py` (Masked Diffusion LM).

### Track 4 — Post-training, RL & Reasoning (`src/minillm/posttrain/`)
1. `posttrain/sft.py` — Chat/Alpaca formatting + **masked response loss** (`-100` on prompt tokens).
2. `posttrain/dpo.py` — Direct Preference Optimization against a frozen reference policy.
3. `posttrain/rlhf.py` — Bradley-Terry reward model + PPO with GAE and per-token KL penalty.
4. `posttrain/reason.py` + `posttrain/grpo.py` — **GRPO** (critic-free group-relative advantages), Dr. GRPO, V3.2 unbiased KL, effort-conditioned length penalty.
5. `posttrain/monitor.py` — **Reward hacking** demo + Chain-of-Thought monitor flagging inconsistent traces.
6. `posttrain/opd.py` (On-Policy Distillation), `posttrain/cai.py` (Constitutional AI), `posttrain/coding.py` (Sandboxed Coding RL), `posttrain/tools.py` (Tool-use RL), `posttrain/prm.py` (Process Reward Model / Best-of-N).

### Track 5 — Evaluation & Statistical Rigour (`src/minillm/eval/`)
1. `eval/evaluate.py` — Perplexity, Exact Match, Token F1, multiple-choice likelihood ranking, LLM-as-a-judge.
2. `eval/stats.py` — Paired bootstrap, confidence intervals, Holm correction, Minimum Detectable Effect (MDE).
3. `eval/leaderboard.py` & `eval/experiment.py` — Tokenizer-independent `bits-per-byte` leaderboard and automated experiment loop (inspired by `autoresearch`).

### Track 6 — Inference & Serving (`src/minillm/serving/`)
1. `serving/inference.py` — Batched generation & **Speculative Decoding** using MTP drafting heads.
2. `serving/engine.py`, `serving/benchmark.py`, `serving/proxy.py` — TTFT/TPOT serving benchmark harness.

---

## 3. Hands-On: Training Multiple LLM Architectures Locally

First, prepare the byte-level BPE tokenizer (~15s):

```bash
uv run minillm data tinyshakespeare
uv run minillm train-tokenizer
```

Inspect the full **25-model Lab × Technique matrix**:

```bash
uv run minillm pipeline matrix --group all
```

### Compare 6 Distinct Architecture Families on the Same Corpus

```bash
# 1. Classic GPT-2 (LayerNorm + GELU + learned positions + MHA)
uv run minillm pretrain --name exp_gpt2 --steps 400 --preset baseline

# 2. Llama / Modern Dense (RMSNorm + RoPE + SwiGLU + GQA)
uv run minillm pretrain --name exp_modern --steps 400 \
  --norm rmsnorm --pos-encoding rope --mlp-type swiglu --num-kv-heads 2

# 3. DeepSeek-V4 style (Sparse MoE + CSA + mHC + MTP + Muon)
uv run minillm pretrain --name exp_deepseek --steps 400 --preset deepseek_v4

# 4. Qwen4 Hybrid style (3:1 GDN:QSA + Gated PLE + Gated Residual + MoE)
uv run minillm pretrain --name exp_qwen4 --steps 400 --preset qwen4

# 5. Kimi K3 style (Muon + QK-Clip + AttnRes + Hybrid GDN)
uv run minillm pretrain --name exp_kimi --steps 400 --preset kimi_k3

# 6. Modded-nanoGPT Speedrun style (ReLU^2 + QK-Norm + Value Embeds + Muon)
uv run minillm pretrain --name exp_speedrun --steps 400 --preset speedrun
```

Mix and match techniques across labs with `--tick` / `--untick`:

```bash
uv run minillm pipeline run --preset qwen4 --tick qk_clip --untick moe --pretrain-steps 200
```

Run a full **Pretrain → SFT → DPO / GRPO** chain:

```bash
# Chat track (SFT -> DPO)
uv run minillm data alpaca
uv run minillm sft
uv run minillm dpo

# Reasoning track (Base -> SFT -> GRPO)
uv run minillm reason-pretrain
uv run minillm reason-sft
uv run minillm grpo
uv run minillm reason-eval
```

---

## 4. Bridging From Toy Scale to Production / Frontier-Lab JDs

- `minillm` is designed for **deep code-level understanding** of every pretraining, post-training, and evaluation mechanism on a laptop.
- To match production and frontier-lab job descriptions, follow up by running a **≥ 1.7B open-weight model** on real GPUs using industry-standard stacks: `torchtitan` / `Megatron-LM` (distributed training), `veRL` / `slime` (RL scaling), and `vLLM` / `SGLang` (serving & rollout).
