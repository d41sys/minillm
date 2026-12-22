"""Tests for v2 model upgrades (QK-Norm, value residual, x0 skip, logit cap, decoding)
and training/SFT pipeline upgrades (RandomWindowLoader, WSD, z-loss, resume, SFT val/schedule)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from minillm.cli import build_parser
from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import MixedLoader, RandomWindowLoader, create_dataloader
from minillm.models.model import LLMConfig, LLMModel, count_parameters
from minillm.posttrain.sft import SFTDataset, evaluate_sft_loss, train_sft
from minillm.train.train import (
    MuonAdamW,
    configure_optimizers,
    get_lr_multiplier,
    load_checkpoint,
    load_model,
    save_checkpoint,
    train,
)

CPU = torch.device("cpu")
MODERN_V2: dict[str, object] = {
    "vocab_size": 50,
    "context_length": 32,
    "d_model": 32,
    "num_layers": 3,
    "num_heads": 4,
    "num_kv_heads": 2,
    "norm": "rmsnorm",
    "mlp_type": "swiglu",
    "pos_encoding": "rope",
    "bias": False,
    "qk_norm": True,
    "value_residual": True,
    "x0_residual": True,
    "logit_cap": 30.0,
    "rope_theta": 50000.0,
}


@pytest.mark.parametrize(
    "overrides",
    [
        {"qk_norm": True},
        {"value_residual": True},
        {"x0_residual": True},
        {"logit_cap": 15.0},
        {"bias": False},
        {},
    ],
)
def test_v2_model_cached_generation_matches_uncached(overrides: dict[str, object]) -> None:
    torch.manual_seed(0)
    cfg = LLMConfig(**{**MODERN_V2, **overrides})  # type: ignore[arg-type]
    model = LLMModel(cfg).eval()
    prompt = torch.randint(0, 50, (2, 6))

    cached = model.generate(prompt, 10, temperature=0.0, use_cache=True)
    uncached = model.generate(prompt, 10, temperature=0.0, use_cache=False)
    assert torch.equal(cached, uncached)

    cache: list[dict[str, torch.Tensor]] = [{} for _ in model.blocks]
    model(prompt[:, :4], cache=cache)
    step, _ = model(prompt[:, 4:], cache=cache)
    full, _ = model(prompt)
    assert torch.allclose(step[:, -1], full[:, -1], atol=1e-5)


def test_v2_model_logit_cap_bounds_output_and_backward() -> None:
    torch.manual_seed(0)
    cfg = LLMConfig(**{**MODERN_V2, "logit_cap": 5.0})  # type: ignore[arg-type]
    model = LLMModel(cfg)
    x = torch.randint(0, 50, (2, 12))
    logits, loss = model(x, targets=x)
    assert logits.abs().max().item() <= 5.0 + 1e-6
    assert loss is not None and loss.isfinite()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def test_v2_params_stay_in_no_decay_adamw_under_muon() -> None:
    model = LLMModel(LLMConfig(**MODERN_V2))  # type: ignore[arg-type]
    opt = configure_optimizers(model, optim="muon")
    assert isinstance(opt, MuonAdamW)
    names = {id(p): n for n, p in model.named_parameters()}
    muon_names = {names[id(p)] for g in opt.inner["muon"].param_groups for p in g["params"]}
    no_decay_names = {names[id(p)] for p in opt.inner["adamw"].param_groups[1]["params"]}
    for key in ("v_lambda", "resid_lambda", "x0_lambda"):
        matched = {n for n in names.values() if key in n}
        assert matched, f"expected params matching {key}"
        assert matched.isdisjoint(muon_names)
        assert matched <= no_decay_names


def test_v2_invalid_configs_raise() -> None:
    with pytest.raises(ValueError, match="csa"):
        LLMConfig(attn_type="csa", qk_norm=True)
    with pytest.raises(ValueError, match="csa"):
        LLMConfig(attn_type="csa", value_residual=True)
    with pytest.raises(ValueError, match="x0_residual"):
        LLMConfig(x0_residual=True, hc_streams=2)
    with pytest.raises(ValueError, match="logit_cap"):
        LLMConfig(logit_cap=-1.0)
    with pytest.raises(ValueError, match="rope_theta"):
        LLMConfig(rope_theta=0.0)


def test_generate_top_p_and_repetition_penalty() -> None:
    torch.manual_seed(0)
    model = LLMModel(LLMConfig(**MODERN_V2)).eval()  # type: ignore[arg-type]
    prompt = torch.tensor([[1, 2, 3, 4]])
    out_p = model.generate(prompt, 8, temperature=0.8, top_p=0.9, repetition_penalty=1.2)
    assert out_p.shape == (1, 12)
    out_g = model.generate(prompt, 6, temperature=0.0, repetition_penalty=1.5)
    assert out_g.shape == (1, 10)


def test_random_window_loader_and_mixed_random_loader() -> None:
    ids = torch.arange(100, dtype=torch.int32)
    loader = RandomWindowLoader(ids, context_length=8, batch_size=4)
    torch.manual_seed(0)
    x, y = next(iter(loader))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert torch.equal(y, x + 1)

    replay = torch.arange(1000, 1200, dtype=torch.int32)
    mixed = MixedLoader(ids, replay, context_length=8, batch_size=4, frac=0.5, stride=1)
    mx, my = next(iter(mixed))
    assert mx.shape == (4, 8) and torch.equal(my, mx + 1)
    assert int((mx[:, 0] >= 1000).sum()) == 2


def test_wsd_schedule_shape() -> None:
    # 100 steps, 10 warmup, 20% decay -> warmup 0..9, stable 10..81, decay 82..99
    assert get_lr_multiplier(0, 10, 100, min_ratio=0.1, schedule="wsd", decay_frac=0.2) == 0.1
    assert get_lr_multiplier(9, 10, 100, min_ratio=0.1, schedule="wsd", decay_frac=0.2) == 1.0
    assert get_lr_multiplier(50, 10, 100, min_ratio=0.1, schedule="wsd", decay_frac=0.2) == 1.0
    assert get_lr_multiplier(81, 10, 100, min_ratio=0.1, schedule="wsd", decay_frac=0.2) == 1.0
    mid = get_lr_multiplier(91, 10, 100, min_ratio=0.1, schedule="wsd", decay_frac=0.2)
    assert 0.1 < mid < 1.0
    assert get_lr_multiplier(100, 10, 100, min_ratio=0.1, schedule="wsd", decay_frac=0.2) == 0.1


def test_train_save_final_z_loss_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = LLMConfig(vocab_size=50, context_length=8, d_model=16, num_layers=2, num_heads=2)
    ids = torch.randint(0, 50, (200,))
    tr = RandomWindowLoader(ids, 8, batch_size=4)
    va = create_dataloader(ids[:65], 8, batch_size=4, shuffle=False)

    model = LLMModel(cfg)
    res1 = train(
        model,
        tr,
        va,
        max_steps=3,
        warmup_steps=1,
        eval_interval=1,
        checkpoint_dir=tmp_path / "run",
        device=CPU,
        lr_schedule="wsd",
        z_loss=1e-4,
        save_final=True,
    )
    ckpt = Path(res1["checkpoint_path"])
    payload = load_checkpoint(ckpt, LLMModel(cfg))
    assert payload["step"] == 2
    assert count_parameters(load_model(ckpt)) == count_parameters(model)

    res2 = train(
        LLMModel(cfg),
        tr,
        va,
        max_steps=5,
        warmup_steps=1,
        eval_interval=1,
        checkpoint_dir=tmp_path / "run",
        device=CPU,
        lr_schedule="wsd",
        save_final=True,
        resume_from=ckpt,
    )
    assert [int(r["step"]) for r in res2["history"]] == [3, 4]


def test_sft_val_loss_cosine_and_select_best() -> None:
    torch.manual_seed(0)
    tok = BPETokenizer()
    tok.train("Below is an instruction. Write a response. hello world answer one two", 280)
    rows = [{"instruction": f"say {i}", "output": f"hello world {i}"} for i in range(12)]
    tr_ds = SFTDataset(rows[:8], tok, max_length=256)
    va_ds = SFTDataset(rows[8:], tok, max_length=256)
    model = LLMModel(
        LLMConfig(
            vocab_size=tok.vocab_size, context_length=256, d_model=16, num_layers=1, num_heads=2
        )
    )
    before = evaluate_sft_loss(model, va_ds, device=CPU)
    res = train_sft(
        model,
        tr_ds,
        epochs=3,
        batch_size=2,
        learning_rate=5e-3,
        device=CPU,
        val_dataset=va_ds,
        grad_accum_steps=2,
        lr_schedule="cosine",
        select_best=True,
    )
    assert all("val_loss" in r for r in res["history"])
    assert res["best_val_loss"] <= before
    assert 1 <= res["best_epoch"] <= 3


def test_cli_parses_v2_flags() -> None:
    p = build_parser()
    args = p.parse_args(
        [
            "pretrain",
            "--no-bias",
            "--qk-norm",
            "--value-residual",
            "--x0-residual",
            "--logit-cap",
            "30",
            "--rope-theta",
            "50000",
            "--lr-schedule",
            "wsd",
            "--decay-frac",
            "0.25",
            "--z-loss",
            "1e-4",
            "--weight-decay",
            "0.05",
            "--compile",
        ]
    )
    assert args.bias is False
    assert (args.qk_norm, args.value_residual, args.x0_residual) == (True, True, True)
    assert (args.logit_cap, args.rope_theta, args.lr_schedule) == (30.0, 50000.0, "wsd")
    assert (args.z_loss, args.weight_decay, args.compile) == (1e-4, 0.05, True)

    sft_args = p.parse_args(["sft", "--bf16", "--lr-schedule", "cosine", "--select-best"])
    assert (sft_args.bf16, sft_args.lr_schedule, sft_args.select_best) == (True, "cosine", True)


def test_save_checkpoint_unwraps_orig_mod(tmp_path: Path) -> None:
    cfg = LLMConfig(vocab_size=50, context_length=8, d_model=16, num_layers=1, num_heads=2)
    model = LLMModel(cfg)

    class Wrapper:
        def __init__(self, inner: LLMModel) -> None:
            self._orig_mod = inner

    ckpt = tmp_path / "wrapped.pt"
    save_checkpoint(ckpt, Wrapper(model), None, step=1, val_loss=1.0)  # type: ignore[arg-type]
    loaded = load_model(ckpt)
    for a, b in zip(model.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(a, b)
