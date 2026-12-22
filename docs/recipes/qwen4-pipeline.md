# Qwen 4 training pipeline (toy-scale implementation)

![minigpt toy Qwen 4 hybrid architecture (3:1 GDN:QSA, gated PLE, 4-stream Gated Residual, MoE) and 3-stage training pipeline](../diagrams/minigpt-qwen4.svg)

Source: Qwen3.8-Flash-Next architecture report (`QwenLM/Qwen3.8-Flash-Next/tech_report.pdf`),
Qwen4-Max / Qwen4-35B-A3B release specifications, and [`../study/05-other-labs.md`](../study/05-other-labs.md)
(section 3 & table 11 row 7). Every new `GPTConfig` field and CLI flag defaults to off, so all
existing checkpoints load unchanged and all prior tests remain untouched.

## 1. What was added

| Qwen 4 component | Toy-scale implementation in `minigpt` | Module / Flag |
|---|---|---|
| **3:1 Gated DeltaNet + Qwen Sparse Attention (QSA)** | Repeating 4-layer block: layers `i % 4 != 3` use Gated DeltaNet (`GatedDeltaAttention`); every 4th layer uses `QwenSparseAttention` (GQA + QK-Norm + RoPE + lightweight MQA indexer over averaged 4-token micro-blocks selecting top-`k` blocks + local causal window/tail). Exact incremental decode cache and stable-sort tie-breaking. | `src/minigpt/qsa.py`, `--attn-type gdn_qsa` (or `qsa`), `--qsa-block 4 --qsa-topk 16 --qsa-window 8 --qsa-index-heads 4 --qsa-index-dim 32 --qsa-indexer-fp8` |
| **Stage 2a: Dense-to-QSA Indexer KL Distillation** | Migrates a `dense` or `gdn` checkpoint into `qsa` / `gdn_qsa` via `upgrade_to_qsa` / `load_continued` (preserving 100% of `c_attn` and `c_proj` weights, initializing only `qsa_indexer_*`). Freezes the backbone and minimizes `KL(sg(a_hat) \|\| softmax(I))` against the dense attention's 4-token block mass distribution, reporting dense loss, sparse loss, loss gap, indexer KL, and top-k attention-mass recall. | `src/minigpt/qwen4.py` (`distill_qsa_indexer`), `minigpt qsa-distill` |
| **Stage 2b: Sparse QSA Adaptation + NVFP4/FP8 KV-Cache QAT** | Unfreezes the full model, switches QSA layers to discrete top-k sparse attention with optional joint KL anchor (`--qsa-kl-weight`), and enables straight-through (STE) fake quantization on attention K/V caches: block-16 NVFP4 (E2M1 grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) or symmetric FP8 (E4M3). | `src/minigpt/quantization.py` (`fake_quantize_kv`), `src/minigpt/qwen4.py` (`adapt_qsa_sparse`), `--kv-cache-quant nvfp4\|fp8`, `--qsa-kl-weight` |
| **Gated + Causal Depthwise Conv1D PLE** | Upgrades `NgramEmbedding` with an opt-in Qwen 4 Per-Layer N-gram Embedding mode: context-dependent scalar gate `sigmoid(q(h) · k(m) / sqrt(d))` + causal depthwise `Conv1d(kernel=4)` + `c + SiLU(RMSNorm(c))`, compatible with 4-stream Gated Residual and exact streaming cache (`ngram_prefix` + `ngram_conv_state`). | `src/minigpt/ngram.py`, `--ngram-buckets N --ngram-layer 1 --ngram-gated` |
| **Full Qwen 4 Composition + Muon Routing** | Unlocks composing `gdn_qsa` / `qsa` with 4-stream Gated Residual (`--residual-type gated --hc-streams 4`), MoE (`--n-experts`), gated PLE, MTP (`--mtp-depth`), QK-Norm, and per-head Muon (`--optimizer muon --muon-per-head`). Keeps `qsa_indexer_*`, `ngram.*`, `hc_*`, `router`, `ab_proj`, and embeddings on AdamW while Muon updates 2D backbone matrices. | `src/minigpt/model.py`, `src/minigpt/train.py`, `minigpt pretrain --preset qwen4` |
| **End-to-End 3-Stage Orchestrator** | Runs Stage 1 (base pretraining with dense attention on QSA layers, Muon + WSD) -> Stage 2a (frozen-backbone QSA indexer KL distillation) -> Stage 2b (sparse QSA adaptation + NVFP4/FP8 KV-QAT), writing per-stage checkpoints and `pipeline_summary.json`. | `src/minigpt/qwen4.py` (`run_qwen4_pipeline`), `minigpt qwen4-pipeline` |

## 2. Pipeline stages & commands

### Option A: One-command 3-stage pipeline (Pretrain -> Indexer KL Distill -> Sparse + NVFP4 KV-QAT)

```bash
minigpt qwen4-pipeline \
  --name qwen4_run \
  --corpus tinystories \
  --num-layers 4 --d-model 256 --num-heads 4 --context-length 256 \
  --pretrain-steps 2000 --indexer-steps 200 --sparse-steps 500 \
  --optimizer muon --lr-schedule wsd \
  --kv-cache-quant nvfp4 --qsa-indexer-fp8 --bf16
```

Outputs:
- `runs/qwen4_run/stage1_pretrain/ckpt.pt`
- `runs/qwen4_run/stage2a_qsa_indexer/ckpt.pt`
- `runs/qwen4_run/stage2b_qsa_sparse/ckpt.pt`
- `runs/qwen4_run/pipeline_summary.json`

### Option B: Upgrade an existing `dense` or `gdn` checkpoint to QSA

```bash
# Stage 2a + Stage 2b from an existing pretrain checkpoint:
minigpt qsa-distill \
  --init runs/pretrain/ckpt.pt \
  --name qsa_upgrade \
  --corpus tinystories \
  --indexer-steps 200 --sparse-steps 500 \
  --qsa-block 4 --qsa-topk 16 --qsa-window 8 \
  --kv-cache-quant nvfp4 --qsa-indexer-fp8 \
  --optimizer muon --bf16
```

### Option C: Single-stage Qwen 4 preset pretraining

```bash
minigpt pretrain \
  --name qwen4_single \
  --preset qwen4 \
  --num-layers 4 --d-model 256 --num-heads 4 \
  --optimizer muon --lr-schedule wsd --bf16
```

### Stage 3: Post-training (SFT -> GSPO/DAPO RL -> Strong-to-Weak / Cross-Stage OPD)

The Stage 2b checkpoint plugs directly into the existing post-training commands:
- SFT: `minigpt sft --base runs/qwen4_run/stage2b_qsa_sparse/ckpt.pt --bf16 --lr-schedule cosine --select-best`
- Qwen's GSPO / DAPO RL (with controllable effort levels): `minigpt grpo --policy-loss gspo --clip-eps 3e-4 --clip-eps-high 4e-4 --fill-batch`
- On-policy distillation: `minigpt opd`

## 3. Toy-scale scope & limits

- **No custom fused kernels**: QSA masks dense score tensors in pure PyTorch, GDN uses a sequential Python scan, and NVFP4/FP8 KV-QAT uses fake quantization (STE). Use this to study **loss, top-k attention-mass recall, KL convergence, causality, cache exactness, and quantization quality gaps** — not wall-clock speed or VRAM reduction.
- **No multimodal vision tower**: text-only token stream (matching the rest of `minigpt`).
- **No off-chip SSD/host-RAM offloading for PLE**: the hashed N-gram tables live in standard PyTorch `nn.Embedding` memory at toy scale.
