"""Tests for the Lab x Technique training-pipeline matrix (`minillm.pipelines`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from minillm.cli import build_parser, cmd_pipeline
from minillm.data.dataset import RandomWindowLoader, create_dataloader
from minillm.models.model import LLMModel
from minillm.pipelines import (
    LAB_GROUPS,
    LAB_MATRIX,
    TECHNIQUES,
    apply_ticks,
    build_config,
    format_matrix,
    get_preset,
    list_presets,
    posttrain_commands,
    run_pipeline,
)
from minillm.train.train import configure_optimizers, load_model

CPU = torch.device("cpu")


def _tiny_dims() -> dict[str, Any]:
    return dict(
        vocab_size=64,
        context_length=24,
        d_model=32,
        num_layers=4,
        num_heads=4,
        hc_streams=2,
        n_experts=4,
        n_shared_experts=1,
        moe_top_k=2,
        ngram_buckets=32,
        qsa_block=4,
        qsa_topk=2,
        qsa_window=4,
        qsa_index_heads=2,
        qsa_index_dim=8,
    )


@pytest.mark.parametrize("preset_name", list_presets())
def test_every_lab_preset_builds_trains_steps_and_generates(preset_name: str) -> None:
    torch.manual_seed(0)
    spec = get_preset(preset_name)
    cfg = build_config(spec, **_tiny_dims())
    model = LLMModel(cfg).train()
    opt = configure_optimizers(model, optim=spec.optimizer_name())

    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, 64)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{preset_name}: {name}"
    opt.step()

    model.eval()
    out = model.generate(x[:1, :6], 4, temperature=0.0)
    assert out.shape == (1, 10)


def test_tick_and_untick_mix_techniques_across_labs() -> None:
    kimi = get_preset("kimi_k3")
    assert (kimi.attention, kimi.residual, kimi.weight_qat) == ("gdn", "attnres", "int4")

    # Mix Kimi K3 (AttnRes + MoE + Muon + WSD) with Qwen 4 (GDN:QSA + QSA distill + NVFP4 + PLE).
    hybrid = apply_ticks(
        kimi,
        tick=["gdn_qsa", "qsa_distill", "gated_ple", "nvfp4", "gspo", "qk_norm"],
        untick=["weight_qat"],
    )
    assert hybrid.name == "kimi_k3+custom"
    assert hybrid.attention == "gdn_qsa"
    assert hybrid.residual == "attnres"
    assert hybrid.ple == "gated"
    assert hybrid.qsa_distill is True
    assert hybrid.kv_qat == "nvfp4"
    assert hybrid.weight_qat == "none"
    assert hybrid.rl_algo == "gspo"
    assert hybrid.qk_norm is True

    cfg = build_config(hybrid, **_tiny_dims())
    model = LLMModel(cfg).train()
    x = torch.randint(0, 64, (2, 16))
    _, loss = model(x, targets=x)
    assert loss is not None and torch.isfinite(loss)

    # Explicit key=value ticks and boolean false ticks work too.
    toggled = apply_ticks(
        get_preset("baseline"),
        tick=["modern_block=relu2", "moe=true", "optimizer=muon", "lr_schedule=wsd"],
    )
    assert (toggled.modern_block, toggled.moe, toggled.optimizer, toggled.lr_schedule) == (
        "relu2",
        True,
        "muon",
        "wsd",
    )


def test_invalid_preset_or_tick_raises() -> None:
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("nonexistent_lab")
    with pytest.raises(ValueError, match="unknown tick"):
        apply_ticks(get_preset("baseline"), tick=["bogus_trick"])
    with pytest.raises(ValueError, match="unknown untick"):
        apply_ticks(get_preset("baseline"), untick=["bogus_trick"])
    with pytest.raises(ValueError, match="must be one of"):
        apply_ticks(get_preset("baseline"), tick=["attention=invalid"])

    # Incompatible ticked pair (4-stream gated residual + int4 weight QAT) fails at build_config.
    bad = apply_ticks(get_preset("qwen4"), tick=["weight_qat=int4"])
    with pytest.raises(ValueError, match="gated residual"):
        build_config(bad, **_tiny_dims())


def test_format_matrix_renders_table_and_markdown() -> None:
    table = format_matrix(["qwen4", "kimi_k3", "deepseek_v4"], fmt="table")
    md = format_matrix(["qwen4", "kimi_k3"], fmt="markdown")
    for tech in TECHNIQUES:
        assert tech.key in table
        assert tech.key in md
    assert "✓" in table and "·" in table
    assert "| Stage | Technique | qwen4 | kimi_k3 |" in md
    assert "gdn_qsa" in md and "attnres" in md


@pytest.mark.parametrize(
    ("preset_name", "expected_stages"),
    [
        ("baseline", ["stage1_pretrain"]),
        ("kimi_k3", ["stage1_pretrain", "stage2b_midtrain_qat"]),
        ("qwen4", ["stage1_pretrain", "stage2a_qsa_indexer", "stage2b_qsa_sparse"]),
        ("glm5", ["stage1_pretrain", "stage2a_qsa_indexer", "stage2b_qsa_sparse"]),
    ],
)
def test_unified_run_pipeline_dispatches_ticked_stages(
    tmp_path: Path, preset_name: str, expected_stages: list[str]
) -> None:
    torch.manual_seed(0)
    spec = get_preset(preset_name)
    cfg = build_config(spec, **_tiny_dims())
    ids = torch.randint(0, 64, (320,))
    tr = RandomWindowLoader(ids[:240], context_length=24, batch_size=4)
    va = create_dataloader(ids[240:], context_length=24, batch_size=4, shuffle=False)

    out_dir = tmp_path / preset_name
    summary = run_pipeline(
        spec,
        cfg,
        tr,
        va,
        out_dir=out_dir,
        pretrain_steps=3,
        indexer_steps=3,
        midtrain_steps=3,
        eval_interval=2,
        eval_batches=2,
        device=CPU,
    )
    assert summary["stages_run"] == expected_stages
    assert (out_dir / "pipeline_summary.json").exists()
    assert summary["stage3_posttrain"]["rl_algo"] == spec.rl_algo
    final = load_model(summary["final_checkpoint"], device=CPU).eval()
    assert final.config.kv_cache_quant == spec.kv_qat
    assert final.config.weight_quant == spec.weight_qat


def test_posttrain_commands_match_lab_ticks() -> None:
    q4 = posttrain_commands(get_preset("qwen4"), "runs/qwen4/ckpt.pt")
    assert "--policy-loss gspo" in q4["rl"]
    assert "--efforts" in q4["rl"]
    assert q4["opd"] == "minillm opd"

    mm = posttrain_commands(get_preset("minimax"), "runs/mm/ckpt.pt")
    assert "--policy-loss cispo" in mm["rl"]
    assert mm["opd"] is None

    cai = posttrain_commands(get_preset("claude_cai"), "runs/cai/ckpt.pt")
    assert "cai-train --stage sl" in cai["rl"] and "cai-train --stage rl" in cai["rl"]

    # Every group in LAB_GROUPS references valid presets and all presets belong to at least one.
    grouped = {name for names in LAB_GROUPS.values() for name in names}
    assert grouped == set(LAB_MATRIX)
    assert len(LAB_MATRIX) == 25
    assert "qwen4" in format_matrix(group="frontier")
    assert "hunyuan4" in format_matrix(group="chinese")
    assert "llama4" in format_matrix(group="western")
    assert "bitnet" in format_matrix(group="research")


def test_cli_pipeline_commands_and_pretrain_ticks(capsys: pytest.CaptureFixture[str]) -> None:
    p = build_parser()

    args_m = p.parse_args(["pipeline", "matrix", "--labs", "qwen4,kimi_k3", "--format", "json"])
    cmd_pipeline(args_m)
    parsed = json.loads(capsys.readouterr().out)
    assert set(parsed) == {"qwen4", "kimi_k3"}
    assert parsed["qwen4"]["attention"] == "gdn_qsa"
    assert parsed["kimi_k3"]["residual"] == "attnres"

    args_s = p.parse_args(
        [
            "pipeline",
            "show",
            "--preset",
            "kimi_k3",
            "--tick",
            "gdn_qsa",
            "--untick",
            "weight_qat",
            "--json",
        ]
    )
    cmd_pipeline(args_s)
    shown = json.loads(capsys.readouterr().out)
    assert shown["spec"]["attention"] == "gdn_qsa"
    assert shown["spec"]["weight_qat"] == "none"
    assert shown["config"]["attn_type"] == "gdn_qsa"

    args_r = p.parse_args(
        [
            "pipeline",
            "run",
            "--preset",
            "deepseek_v4",
            "--tick",
            "gspo",
            "--untick",
            "weight_qat",
            "--pretrain-steps",
            "10",
        ]
    )
    assert args_r.preset == "deepseek_v4"
    assert args_r.tick == ["gspo"] and args_r.untick == ["weight_qat"]

    args_p = p.parse_args(
        ["pretrain", "--preset", "kimi_k2", "--tick", "wsd", "--untick", "moe", "--steps", "20"]
    )
    assert args_p.preset == "kimi_k2"
    assert args_p.tick == ["wsd"] and args_p.untick == ["moe"]
    assert set(LAB_MATRIX) >= {
        "baseline",
        "qwen4",
        "kimi_k2",
        "kimi_k3",
        "deepseek_v4",
        "glm5",
        "gemma4",
        "minimax",
        "speedrun",
    }
