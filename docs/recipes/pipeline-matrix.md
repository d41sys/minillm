# Training Pipeline Matrix (25 SOTA Models × 18 Techniques)

![minigpt Lab x Technique training pipeline matrix and unified 4-stage runner](../diagrams/minigpt-pipeline-matrix.svg)

`minigpt.pipelines` organizes every architecture, stability, pretraining, mid-training, and
post-training technique into a single declarative **Lab × Technique matrix** ([matrix.py](../../src/minigpt/pipelines/matrix.py))
backed by one unified multi-stage runner ([stages.py](../../src/minigpt/pipelines/stages.py)).

Start from any of the **25 SOTA model presets** across four groups (`frontier`, `chinese`, `western`, `research`)
and **tick** (`--tick`) or **untick** (`--untick`) individual techniques to mix recipes across labs.

> Note on closed-weight labs: For models whose internal architecture is unpublished (e.g., Anthropic Claude),
> the preset models the lab's **published** post-training/safety recipe (Constitutional AI + classifiers) on a
> modern dense proxy, explicitly labelled in its description.

## 1. Frontier Flagships (`--group frontier`)

| Stage | Technique | qwen4 | deepseek_v4 | kimi_k3 | glm5 | gemma4 | llama4 | gpt_oss | claude_cai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Architecture | Modern Block (`modern_block`) | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu |
| Architecture | Attention (`attention`) | gdn_qsa | csa | gdn | qsa | dense | dense | dense | dense |
| Architecture | Residual Stream (`residual`) | gated | mhc | attnres | plain | plain | plain | plain | plain |
| Architecture | Sparse MoE (`moe`) | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | · |
| Architecture | N-gram PLE (`ple`) | gated | plain | · | · | plain | · | · | · |
| Architecture | Multi-Token Pred (`mtp`) | ✓ | ✓ | · | ✓ | ✓ | · | · | · |
| Architecture | Looped Layers (`loop`) | · | · | · | · | · | · | · | · |
| Stability | QK-Norm (`qk_norm`) | ✓ | · | · | ✓ | ✓ | ✓ | · | ✓ |
| Stability | QK-Clip (`qk_clip`) | · | · | · | · | · | · | · | · |
| Stability | Logit Soft-Cap (`logit_softcap`) | · | · | · | · | · | · | · | · |
| Pretraining | Optimizer (`optimizer`) | muon_per_head | muon | muon | muon_per_head | adamw | adamw | adamw | adamw |
| Pretraining | LR Schedule (`lr_schedule`) | wsd | wsd | wsd | cosine | cosine | cosine | cosine | cosine |
| Mid-Training | QSA KL Distill (`qsa_distill`) | ✓ | · | · | ✓ | · | · | · | · |
| Mid-Training | KV-Cache QAT (`kv_qat`) | nvfp4 | · | · | · | · | · | · | · |
| Mid-Training | Weight QAT (`weight_qat`) | · | int4 | int4 | · | int4 | · | int4 | · |
| Post-Training | RL Algorithm (`rl_algo`) | gspo | grpo | grpo | dapo | dpo | grpo | grpo | cai |
| Post-Training | On-Policy Distill (`opd`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | · |
| Post-Training | Effort Control (`effort_control`) | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | · |

## 2. Chinese Labs (`--group chinese`)

Covers Alibaba Qwen (`qwen3`, `qwen35`, `qwen4`), DeepSeek (`deepseek_v3`, `deepseek_v4`),
Moonshot Kimi (`kimi_k2`, `kimi_k3`), Zhipu / Z.ai (`glm5`, `glm54_loop`), MiniMax (`minimax`),
ByteDance Seed (`seed_dapo`), StepFun (`step35`), Tencent Hunyuan (`hunyuan4`), and Baidu ERNIE (`ernie5`).

| Stage | Technique | qwen3 | qwen35 | qwen4 | deepseek_v3 | deepseek_v4 | kimi_k2 | kimi_k3 | glm5 | glm54_loop | minimax | seed_dapo | step35 | hunyuan4 | ernie5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Architecture | Modern Block (`modern_block`) | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu |
| Architecture | Attention (`attention`) | dense | gdn | gdn_qsa | dense | csa | dense | gdn | qsa | qsa | qsa | dense | qsa | qsa | dense |
| Architecture | Residual Stream (`residual`) | plain | plain | gated | plain | mhc | plain | attnres | plain | plain | plain | plain | plain | plain | plain |
| Architecture | Sparse MoE (`moe`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | ✓ | ✓ |
| Architecture | N-gram PLE (`ple`) | · | · | gated | · | plain | · | · | · | · | · | · | · | plain | · |
| Architecture | Multi-Token Pred (`mtp`) | · | · | ✓ | ✓ | ✓ | · | · | ✓ | ✓ | · | · | ✓ | · | · |
| Architecture | Looped Layers (`loop`) | · | · | · | · | · | · | · | · | ✓ | · | · | · | · | · |
| Stability | QK-Norm (`qk_norm`) | ✓ | · | ✓ | · | · | · | · | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Stability | QK-Clip (`qk_clip`) | · | · | · | · | · | ✓ | · | · | · | · | · | · | · | · |
| Pretraining | Optimizer (`optimizer`) | adamw | adamw | muon_per_head | adamw | muon | muon_per_head | muon | muon_per_head | muon_per_head | adamw | adamw | adamw | adamw | adamw |
| Pretraining | LR Schedule (`lr_schedule`) | cosine | cosine | wsd | cosine | wsd | wsd | wsd | cosine | wsd | cosine | cosine | wsd | wsd | wsd |
| Mid-Training | QSA KL Distill (`qsa_distill`) | · | · | ✓ | · | · | · | · | ✓ | ✓ | ✓ | · | ✓ | ✓ | · |
| Mid-Training | KV-Cache QAT (`kv_qat`) | · | · | nvfp4 | · | · | · | · | · | · | · | · | · | · | · |
| Mid-Training | Weight QAT (`weight_qat`) | · | · | · | · | int4 | · | int4 | · | · | · | · | · | · | int8 |
| Post-Training | RL Algorithm (`rl_algo`) | gspo | gspo | gspo | grpo | grpo | grpo | grpo | dapo | dapo | cispo | dapo | grpo | grpo | grpo |
| Post-Training | On-Policy Distill (`opd`) | ✓ | ✓ | ✓ | · | ✓ | · | ✓ | ✓ | ✓ | · | · | · | ✓ | ✓ |
| Post-Training | Effort Control (`effort_control`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · | ✓ | ✓ | ✓ | · |

## 3. Western Labs (`--group western`)

| Stage | Technique | gemma4 | llama4 | gpt_oss | claude_cai | olmo_hybrid | mistral_magistral | nemotron3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Architecture | Modern Block (`modern_block`) | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu | swiglu |
| Architecture | Attention (`attention`) | dense | dense | dense | dense | gdn | dense | gdn_qsa |
| Architecture | Residual Stream (`residual`) | plain | plain | plain | plain | plain | plain | plain |
| Architecture | Sparse MoE (`moe`) | · | ✓ | ✓ | · | · | ✓ | ✓ |
| Architecture | N-gram PLE (`ple`) | plain | · | · | · | · | · | · |
| Architecture | Multi-Token Pred (`mtp`) | ✓ | · | · | · | · | · | ✓ |
| Stability | QK-Norm (`qk_norm`) | ✓ | ✓ | · | ✓ | · | ✓ | ✓ |
| Pretraining | Optimizer (`optimizer`) | adamw | adamw | adamw | adamw | adamw | adamw | adamw |
| Pretraining | LR Schedule (`lr_schedule`) | cosine | cosine | cosine | cosine | wsd | cosine | wsd |
| Mid-Training | QSA KL Distill (`qsa_distill`) | · | · | · | · | · | · | ✓ |
| Mid-Training | KV-Cache QAT (`kv_qat`) | · | · | · | · | · | · | nvfp4 |
| Mid-Training | Weight QAT (`weight_qat`) | int4 | · | int4 | · | · | · | · |
| Post-Training | RL Algorithm (`rl_algo`) | dpo | grpo | grpo | cai | grpo | grpo | grpo |
| Post-Training | On-Policy Distill (`opd`) | ✓ | · | ✓ | · | · | · | · |
| Post-Training | Effort Control (`effort_control`) | ✓ | · | ✓ | · | · | ✓ | ✓ |

## 4. Research & Speedrun (`--group research`)

| Stage | Technique | baseline | speedrun | bitnet | diff_transformer |
| --- | --- | --- | --- | --- | --- |
| Architecture | Modern Block (`modern_block`) | gpt2 | relu2 | swiglu | swiglu |
| Architecture | Attention (`attention`) | dense | dense | dense | differential |
| Architecture | Residual Stream (`residual`) | plain | x0 | plain | plain |
| Stability | QK-Norm (`qk_norm`) | · | ✓ | ✓ | · |
| Stability | Logit Soft-Cap (`logit_softcap`) | · | ✓ | · | · |
| Pretraining | Optimizer (`optimizer`) | adamw | muon | adamw | adamw |
| Pretraining | LR Schedule (`lr_schedule`) | cosine | wsd | wsd | cosine |
| Mid-Training | Weight QAT (`weight_qat`) | · | · | ternary | · |
| Post-Training | RL Algorithm (`rl_algo`) | dpo | grpo | dpo | dpo |

## 5. CLI & Python Usage

```bash
# View by group or custom subset
minigpt pipeline matrix                        # frontier flagships (default)
minigpt pipeline matrix --group chinese        # all 14 Chinese lab models
minigpt pipeline matrix --group western        # Gemma 4, Llama 4, gpt-oss, Claude CAI, OLMo, Mistral, Nemotron
minigpt pipeline matrix --group all --format markdown

# Mix techniques across labs with --tick and --untick
minigpt pipeline show --preset kimi_k3 --tick gdn_qsa --tick qsa_distill --tick nvfp4 --untick weight_qat
minigpt pipeline run --preset qwen4 --pretrain-steps 200 --indexer-steps 50 --midtrain-steps 100
minigpt pipeline run --preset glm54_loop --pretrain-steps 200 --indexer-steps 50 --midtrain-steps 100
minigpt pretrain --preset nemotron3 --steps 200
```
