"""Tests for Qwen 4 architecture components and multi-stage training pipeline:
- Qwen Sparse Attention (QSA) and 3:1 GDN:QSA hybrid (`gdn_qsa`)
- NVFP4 / FP8 KV-cache QAT (STE) and FP8 indexer keys
- Gated + causal depthwise Conv1D Per-Layer N-gram Embedding (PLE)
- Checkpoint migration (`dense -> qsa`, `gdn -> gdn_qsa`)
- Stage 2a QSA indexer KL distillation, Stage 2b sparse adaptation, and end-to-end pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from minillm.cli import build_parser
from minillm.data.dataset import RandomWindowLoader, create_dataloader
from minillm.models.model import LLMConfig, LLMModel, load_continued
from minillm.models.ngram import NgramEmbedding
from minillm.models.qsa import QwenSparseAttention, qsa_modules, set_qsa_mode
from minillm.models.qwen4 import (
    adapt_qsa_sparse,
    distill_qsa_indexer,
    evaluate_qsa,
    qwen4_config,
    run_qwen4_pipeline,
    upgrade_to_qsa,
)
from minillm.train.quantization import fake_quantize_kv, quantize_fp8, quantize_nvfp4
from minillm.train.train import MuonAdamW, configure_optimizers, load_model, save_checkpoint

CPU = torch.device("cpu")


def _tiny_qwen4(**overrides: Any) -> LLMConfig:
    base: dict[str, Any] = dict(
        vocab_size=64,
        context_length=32,
        d_model=32,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        hc_streams=2,
        n_experts=4,
        n_shared_experts=1,
        moe_top_k=2,
        ngram_buckets=32,
        ngram_layer=1,
        ngram_gated=True,
        ngram_conv_kernel=4,
        mtp_depth=1,
        qsa_block=4,
        qsa_topk=2,
        qsa_window=4,
        qsa_index_heads=2,
        qsa_index_dim=8,
        qsa_indexer_fp8=True,
        kv_cache_quant="nvfp4",
        muon_per_head=True,
    )
    base.update(overrides)
    return qwen4_config(**base)


# --- NVFP4 / FP8 KV-cache QAT ------------------------------------------------------------------


@pytest.mark.parametrize("dim", [8, 16, 20, 32])
def test_nvfp4_grid_and_ste_gradient(dim: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 4, 6, dim, requires_grad=True)
    y = fake_quantize_kv(x, "nvfp4")
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.isfinite(y).all()
    # Non-zero quantization error on random floats, bounded relative to magnitude.
    assert (y - x).abs().max() > 0.0
    assert (y - x).abs().mean() < 0.3 * x.abs().mean()
    # Straight-through estimator passes upstream gradient unchanged.
    grad_out = torch.randn_like(y)
    y.backward(grad_out)  # type: ignore[no-untyped-call]
    assert x.grad is not None
    torch.testing.assert_close(x.grad, grad_out)

    # Exact values on E2M1 grid stay exact when max == 6.0.
    exact = torch.tensor([0.0, 0.5, -1.0, 1.5, -2.0, 3.0, -4.0, 6.0])
    torch.testing.assert_close(quantize_nvfp4(exact, block_size=8), exact)


def test_fp8_kv_fake_quant_and_ste_gradient() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 2, 5, 16, requires_grad=True)
    y = fake_quantize_kv(x, "fp8")
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert (y - x).abs().mean() < 0.05 * x.abs().mean()
    grad_out = torch.randn_like(y)
    y.backward(grad_out)  # type: ignore[no-untyped-call]
    assert x.grad is not None
    torch.testing.assert_close(x.grad, grad_out)
    assert quantize_fp8(torch.zeros(2, 8)).abs().max().item() == 0.0


# --- Gated + Causal Depthwise Conv1D PLE -------------------------------------------------------


@pytest.mark.parametrize("streams", [0, 4])
def test_gated_ple_causality_and_streaming_cache(streams: int) -> None:
    torch.manual_seed(0)
    ple = NgramEmbedding(vocab_size=64, d_model=16, buckets=32, gated=True, conv_kernel=4).eval()
    ids = torch.randint(0, 64, (2, 12))
    h = torch.randn(2, 12, streams, 16) if streams else torch.randn(2, 12, 16)

    full, _ = ple.forward_gated(ids, h)
    # Causality: perturbing tokens/hidden at >= cut cannot affect outputs < cut.
    for cut in (1, 4, 9):
        ids2 = ids.clone()
        ids2[:, cut:] = (ids2[:, cut:] + 7) % 64
        h2 = h.clone()
        h2[:, cut:] += 2.0
        out2, _ = ple.forward_gated(ids2, h2)
        torch.testing.assert_close(out2[:, :cut], full[:, :cut])

    # Incremental streaming with prefix + conv_state matches full forward across every cut.
    for cut in (1, 3, 6):
        part0, state = ple.forward_gated(ids[:, :cut], h[:, :cut])
        parts = [part0]
        prefix = ids[:, max(0, cut - 2) : cut]
        for t in range(cut, 12):
            step_out, state = ple.forward_gated(
                ids[:, t : t + 1], h[:, t : t + 1], prefix=prefix, conv_state=state
            )
            parts.append(step_out)
            seen = torch.cat((prefix, ids[:, t : t + 1]), dim=1)
            prefix = seen[:, -2:]
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-4)


# --- Qwen Sparse Attention (QSA) ---------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sparse", "indexer", "dense"])
@pytest.mark.parametrize("attn_type", ["qsa", "gdn_qsa"])
def test_qsa_strict_causality(mode: str, attn_type: str) -> None:
    torch.manual_seed(0)
    cfg = _tiny_qwen4(attn_type=attn_type, n_experts=0, hc_streams=1, ngram_buckets=0, mtp_depth=0)
    model = LLMModel(cfg).eval()
    set_qsa_mode(model, mode)
    x = torch.randint(0, 64, (2, 20))
    base_logits, _ = model(x)
    for cut in (1, 4, 5, 12, 19):
        x2 = x.clone()
        x2[:, cut:] = (x2[:, cut:] + 13) % 64
        out, _ = model(x2)
        diff = (out[:, :cut] - base_logits[:, :cut]).abs().max().item()
        assert diff == 0.0, f"causality leak at cut={cut} ({attn_type}, {mode}): {diff}"


@pytest.mark.parametrize("attn_type", ["qsa", "gdn_qsa"])
@pytest.mark.parametrize("kv_quant", ["none", "fp8", "nvfp4"])
def test_qsa_cached_matches_uncached_across_block_boundaries(attn_type: str, kv_quant: str) -> None:
    torch.manual_seed(42)
    cfg = _tiny_qwen4(attn_type=attn_type, kv_cache_quant=kv_quant)
    model = LLMModel(cfg).eval()
    x = torch.randint(0, 64, (2, 18))

    with torch.no_grad():
        full, _ = model(x)
        for split in (1, 3, 4, 5, 9):
            cache = model.new_cache()
            parts = [model(x[:, :split], cache=cache)[0]]
            for t in range(split, x.size(1)):
                parts.append(model(x[:, t : t + 1], cache=cache)[0])
            torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-4, rtol=1e-4)

        prompt = x[:, :6]
        gen_cached = model.generate(prompt, 10, temperature=0.0, use_cache=True)
        gen_uncached = model.generate(prompt, 10, temperature=0.0, use_cache=False)
        assert torch.equal(gen_cached, gen_uncached)


def test_qwen4_full_composition_backward_and_muon_routing() -> None:
    torch.manual_seed(0)
    cfg = _tiny_qwen4(qsa_kl_weight=0.1)
    model = LLMModel(cfg).train()
    assert len(qsa_modules(model)) == 1  # 4 layers -> layer 3 is QSA, layers 0..2 are GDN
    assert isinstance(model.blocks[3].attn, QwenSparseAttention)

    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, 64)
    assert loss is not None and torch.isfinite(loss)
    assert {"mtp", "balance", "qsa_kl"} <= set(model.aux_losses)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    opt = configure_optimizers(model, optim="muon")
    assert isinstance(opt, MuonAdamW)
    names = {id(p): n for n, p in model.named_parameters()}
    muon_names = {names[id(p)] for g in opt.inner["muon"].param_groups for p in g["params"]}
    adam_names = {names[id(p)] for g in opt.inner["adamw"].param_groups for p in g["params"]}
    # QSA indexer, gated PLE, Gated Residual, router, ab_proj, and embeddings stay on AdamW.
    for key in ("qsa_indexer_", "ngram.", "hc_", "router", "ab_proj", "wte"):
        matched = {n for n in names.values() if key in n}
        assert matched, f"expected params matching {key}"
        assert matched.isdisjoint(muon_names), f"{key} should stay on AdamW"
        assert matched <= adam_names
    # Fused c_attn weights go into the per-head split group.
    split_groups = [g for g in opt.inner["muon"].param_groups if g.get("split_rows", 0) > 0]
    assert len(split_groups) == 1
    assert split_groups[0]["split_rows"] == cfg.d_model // cfg.num_heads
    opt.step()


def test_qwen4_invalid_configs_raise() -> None:
    tiny: dict[str, Any] = dict(
        vocab_size=64, context_length=16, d_model=32, num_layers=2, num_heads=4
    )
    with pytest.raises(ValueError, match="qsa_kl_weight"):
        LLMConfig(**tiny, qsa_kl_weight=0.1)
    with pytest.raises(ValueError, match="kv_cache_quant"):
        LLMConfig(**tiny, kv_cache_quant="int2")
    with pytest.raises(ValueError, match="csa"):
        LLMConfig(**tiny, attn_type="csa", kv_cache_quant="nvfp4")
    with pytest.raises(ValueError, match="qsa_index_dim"):
        LLMConfig(**tiny, attn_type="qsa", pos_encoding="rope", qsa_index_dim=7)
    with pytest.raises(ValueError, match="ngram_gated"):
        LLMConfig(**tiny, ngram_gated=True)


# --- Checkpoint Upgrade & Stage 2a/2b / Full Pipeline ------------------------------------------


@pytest.mark.parametrize(("base_attn", "target_attn"), [("dense", "qsa"), ("gdn", "gdn_qsa")])
def test_upgrade_to_qsa_preserves_exact_dense_logits(
    tmp_path: Path, base_attn: str, target_attn: str
) -> None:
    torch.manual_seed(0)
    base_cfg = LLMConfig(
        vocab_size=64,
        context_length=24,
        d_model=32,
        num_layers=4,
        num_heads=4,
        pos_encoding="rope",
        norm="rmsnorm",
        mlp_type="swiglu",
        attn_type=base_attn,
    )
    base_model = LLMModel(base_cfg).eval()
    ckpt = tmp_path / f"{base_attn}.pt"
    save_checkpoint(ckpt, base_model, None, step=10, val_loss=2.0)

    upgraded, fresh = upgrade_to_qsa(
        ckpt, device=CPU, qsa_block=4, qsa_topk=2, qsa_window=4, qsa_index_heads=2, qsa_index_dim=8
    )
    assert upgraded.config.attn_type == target_attn
    assert fresh and all(".qsa_indexer_" in k for k in fresh)
    assert len(qsa_modules(upgraded)) == (4 if target_attn == "qsa" else 1)

    x = torch.randint(0, 64, (2, 20))
    set_qsa_mode(upgraded, "dense")
    upgraded.eval()
    torch.testing.assert_close(upgraded(x)[0], base_model(x)[0], atol=1e-5, rtol=1e-5)

    # Disallowed attention swap still fails.
    with pytest.raises(ValueError, match="attn_type"):
        load_continued(ckpt, attn_type="csa")


def test_stage2a_indexer_distillation_freezes_backbone_and_lowers_kl(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = LLMConfig(
        vocab_size=32,
        context_length=24,
        d_model=32,
        num_layers=2,
        num_heads=4,
        pos_encoding="rope",
        norm="rmsnorm",
        mlp_type="swiglu",
        attn_type="qsa",
        qsa_block=4,
        qsa_topk=2,
        qsa_window=4,
        qsa_index_heads=2,
        qsa_index_dim=8,
    )
    model = LLMModel(cfg)
    # Sharpen Q/K projections so the frozen teacher has peaked (non-uniform) attention blocks.
    with torch.no_grad():
        for b in model.blocks:
            assert isinstance(b.attn, QwenSparseAttention)
            b.attn.c_attn.weight.mul_(8.0)
    backbone_before = {
        k: v.detach().clone() for k, v in model.named_parameters() if ".qsa_indexer_" not in k
    }
    # Repeating structured token stream gives clear attention peaks for the indexer to learn.
    pattern = torch.arange(32, dtype=torch.long).repeat(20)
    tr = RandomWindowLoader(pattern, context_length=24, batch_size=8)
    va = create_dataloader(pattern[:120], context_length=24, batch_size=8, shuffle=False)

    res = distill_qsa_indexer(
        model,
        tr,
        va,
        steps=40,
        learning_rate=2e-2,
        warmup_steps=2,
        eval_interval=10,
        eval_batches=4,
        checkpoint_dir=tmp_path / "indexer",
        device=CPU,
    )
    # Backbone parameters must be bit-identical before and after Stage 2a.
    for name, p in model.named_parameters():
        if ".qsa_indexer_" not in name:
            assert torch.equal(p.detach(), backbone_before[name]), name
    assert res["before"] is not None and res["after"] is not None
    assert res["after"]["indexer_kl"] < res["before"]["indexer_kl"]
    assert res["after"]["topk_recall"] > res["before"]["topk_recall"]
    assert Path(res["checkpoint_path"]).exists()

    # Stage 2b sparse adaptation + NVFP4 KV-QAT unfreezes and runs cleanly.
    s2b = adapt_qsa_sparse(
        model,
        tr,
        va,
        steps=6,
        learning_rate=1e-3,
        warmup_steps=1,
        eval_interval=3,
        eval_batches=4,
        checkpoint_dir=tmp_path / "sparse",
        device=CPU,
        optim="muon",
        qsa_kl_weight=0.05,
        kv_cache_quant="nvfp4",
    )
    assert model.config.kv_cache_quant == "nvfp4"
    assert s2b["qsa_eval"] is not None
    assert Path(s2b["checkpoint_path"]).exists()
    # Backbone moved during Stage 2b.
    assert any(
        not torch.equal(p.detach(), backbone_before[name])
        for name, p in model.named_parameters()
        if ".qsa_indexer_" not in name
    )


def test_end_to_end_qwen4_pipeline_smoke(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _tiny_qwen4(kv_cache_quant="none")
    ids = torch.randint(0, 64, (400,))
    tr = RandomWindowLoader(ids[:300], context_length=24, batch_size=4)
    va = create_dataloader(ids[300:], context_length=24, batch_size=4, shuffle=False)

    summary = run_qwen4_pipeline(
        cfg,
        tr,
        va,
        out_dir=tmp_path / "qwen4_run",
        pretrain_steps=4,
        indexer_steps=4,
        sparse_steps=4,
        pretrain_lr=1e-3,
        indexer_lr=5e-3,
        sparse_lr=5e-4,
        optim="muon",
        kv_cache_quant="nvfp4",
        qsa_kl_weight=0.05,
        eval_interval=2,
        eval_batches=2,
        device=CPU,
    )
    summary_path = tmp_path / "qwen4_run" / "pipeline_summary.json"
    assert summary_path.exists()
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["stage2b_qsa_sparse"]["kv_cache_quant"] == "nvfp4"

    final_model = load_model(summary["final_checkpoint"], device=CPU).eval()
    assert final_model.config.attn_type == "gdn_qsa"
    assert final_model.config.kv_cache_quant == "nvfp4"
    metrics = evaluate_qsa(final_model, va, CPU, max_batches=2)
    assert 0.0 <= metrics["topk_recall"] <= 1.0
    out = final_model.generate(torch.tensor([[1, 2, 3, 4]]), 6, temperature=0.0)
    assert out.shape == (1, 10)


# --- CLI Parser --------------------------------------------------------------------------------


def test_cli_parses_qwen4_flags_and_commands() -> None:
    p = build_parser()
    a1 = p.parse_args(
        [
            "pretrain",
            "--preset",
            "qwen4",
            "--attn-type",
            "gdn_qsa",
            "--qsa-block",
            "4",
            "--qsa-topk",
            "8",
            "--kv-cache-quant",
            "nvfp4",
            "--ngram-buckets",
            "128",
            "--ngram-gated",
            "--qsa-indexer-fp8",
            "--qsa-kl-weight",
            "0.05",
        ]
    )
    assert a1.preset == "qwen4"
    assert (a1.attn_type, a1.qsa_block, a1.qsa_topk) == ("gdn_qsa", 4, 8)
    assert (a1.kv_cache_quant, a1.ngram_gated, a1.qsa_indexer_fp8) == ("nvfp4", True, True)
    assert a1.qsa_kl_weight == 0.05

    a2 = p.parse_args(
        [
            "qsa-distill",
            "--init",
            "runs/pretrain/ckpt.pt",
            "--indexer-steps",
            "50",
            "--sparse-steps",
            "100",
            "--kv-cache-quant",
            "nvfp4",
            "--qsa-indexer-fp8",
        ]
    )
    assert a2.command == "qsa-distill"
    assert (a2.indexer_steps, a2.sparse_steps, a2.kv_cache_quant) == (50, 100, "nvfp4")

    a3 = p.parse_args(
        [
            "qwen4-pipeline",
            "--pretrain-steps",
            "100",
            "--indexer-steps",
            "25",
            "--sparse-steps",
            "50",
            "--kv-cache-quant",
            "fp8",
            "--optimizer",
            "muon",
        ]
    )
    assert a3.command == "qwen4-pipeline"
    assert (a3.pretrain_steps, a3.indexer_steps, a3.sparse_steps) == (100, 25, 50)
    assert (a3.kv_cache_quant, a3.optimizer) == ("fp8", "muon")
