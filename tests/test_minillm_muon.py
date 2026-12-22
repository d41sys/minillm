"""Muon (DeepSeek-V4 report section 2.4): Newton-Schulz, parameter grouping, one step, state."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.optim import AdamW

from minillm.data.dataset import create_dataloader
from minillm.models.model import LLMConfig, LLMModel
from minillm.train.train import (
    Muon,
    MuonAdamW,
    apply_qk_clip,
    configure_optimizers,
    load_checkpoint,
    newton_schulz,
    train,
)

CPU = torch.device("cpu")
TINY = LLMConfig(vocab_size=50, context_length=8, d_model=16, num_layers=2, num_heads=2)


@pytest.mark.parametrize("shape", [(16, 32), (32, 16)])
def test_newton_schulz_is_near_orthogonal(shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    s = torch.linalg.svdvals(newton_schulz(torch.randn(shape)))
    assert s.min() > 0.9 and s.max() < 1.1


def test_update_rms_matches_the_target() -> None:
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(16, 32))
    w.grad = torch.randn(16, 32)
    Muon([w], lr=1.0, weight_decay=0.0, rms=0.18).step()
    assert w.pow(2).mean().sqrt().item() == pytest.approx(0.18, rel=0.1)


def test_grouping_puts_hidden_matrices_on_muon() -> None:
    model = LLMModel(TINY)
    opt = configure_optimizers(model, optim="muon")
    assert isinstance(opt, MuonAdamW)
    names = {id(p): n for n, p in model.named_parameters()}
    muon = {names[id(p)] for g in opt.inner["muon"].param_groups for p in g["params"]}
    adamw = {names[id(p)] for g in opt.inner["adamw"].param_groups for p in g["params"]}
    hidden = {n for n, p in model.named_parameters() if n.startswith("blocks") and p.dim() == 2}
    assert muon == hidden and len(hidden) == 4 * TINY.num_layers
    assert muon.isdisjoint(adamw) and muon | adamw == set(names.values())
    assert {"wte.weight", "wpe.weight", "ln_f.weight", "blocks.0.attn.c_attn.bias"} <= adamw
    assert model.lm_head.weight is model.wte.weight  # the tied head is the embedding: AdamW


def test_router_and_hc_params_stay_on_adamw() -> None:
    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(2)])
            self.router = torch.nn.Linear(4, 2, bias=False)
            self.hc_mix = torch.nn.Parameter(torch.zeros(4, 4))
            self.balance_bias = torch.nn.Parameter(torch.zeros(2))

    model = Toy()
    opt = configure_optimizers(model, optim="muon")
    assert isinstance(opt, MuonAdamW)
    muon = [p for g in opt.inner["muon"].param_groups for p in g["params"]]
    assert {id(p) for p in muon} == {id(e.weight) for e in model.experts}


def test_default_is_plain_adamw() -> None:
    assert type(configure_optimizers(LLMModel(TINY))) is AdamW
    with pytest.raises(ValueError, match="unknown optimizer"):
        configure_optimizers(LLMModel(TINY), optim="sgd")


def test_one_muon_step_lowers_the_loss_on_a_fixed_batch() -> None:
    torch.manual_seed(0)
    model = LLMModel(TINY)
    x = torch.randint(0, 50, (4, 8))
    opt = configure_optimizers(model, learning_rate=1e-2, optim="muon")
    _, before = model(x, targets=x)
    assert before is not None
    before.backward()
    opt.step()
    _, after = model(x, targets=x)
    assert after is not None and after.item() < before.item()


def test_muon_state_round_trips_through_the_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ids = torch.randint(0, 50, (8 * 8 + 1,)).tolist()
    loader = create_dataloader(ids, 8, batch_size=2, shuffle=False)
    model = LLMModel(TINY)
    res = train(model, loader, None, max_steps=2, checkpoint_dir=tmp_path, device=CPU, optim="muon")
    fresh = LLMModel(TINY)
    opt = configure_optimizers(fresh, optim="muon")
    load_checkpoint(res["checkpoint_path"], fresh, opt)
    bufs = [s["momentum_buffer"] for s in opt.inner["muon"].state.values()]
    assert len(bufs) == 4 * TINY.num_layers and all(b.abs().sum() > 0 for b in bufs)


# --- per-head Muon, attention maximum, QK-clip (arm a stress controls) --------------------------


def zoo(**kw: Any) -> LLMConfig:
    return LLMConfig(**{**TINY.__dict__, **kw})


def test_newton_schulz_batches_matrices_independently() -> None:
    torch.manual_seed(0)
    stack = torch.randn(3, 4, 8) * torch.tensor([1.0, 10.0, 0.1]).view(3, 1, 1)
    out = newton_schulz(stack)
    for i in range(3):
        assert torch.allclose(out[i], newton_schulz(stack[i]), atol=1e-5)


def test_per_head_step_orthogonalises_each_block_and_scales_by_the_block() -> None:
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(12, 8))
    w.grad = torch.randn(12, 8)
    grad = w.grad.clone()
    Muon([{"params": [w], "split_rows": 4}], lr=1.0, weight_decay=0.0, rms=0.18).step()
    blocks = [newton_schulz(1.95 * b) for b in grad.view(3, 4, 8)]  # first step: update = 1.95 g
    expected = -0.18 * math.sqrt(8) * torch.cat(blocks)
    assert torch.allclose(w, expected, atol=1e-5)
    fused = torch.nn.Parameter(torch.zeros(12, 8))
    fused.grad = grad.clone()
    Muon([fused], lr=1.0, weight_decay=0.0, rms=0.18).step()
    assert not torch.allclose(w, fused, atol=1e-3)


def test_per_head_group_holds_exactly_the_fused_qkv_weights() -> None:
    model = LLMModel(zoo(muon_per_head=True))
    opt = configure_optimizers(model, optim="muon")
    assert isinstance(opt, MuonAdamW)
    names = {id(p): n for n, p in model.named_parameters()}
    plain, split = opt.inner["muon"].param_groups
    assert split["split_rows"] == 8 and plain.get("split_rows", 0) == 0  # head_dim = 16 / 2
    assert {names[id(p)] for p in split["params"]} == {
        f"blocks.{i}.attn.c_attn.weight" for i in range(TINY.num_layers)
    }
    assert len(plain["params"]) == 3 * TINY.num_layers
    assert len(opt.param_groups) == 2 + 2  # the schedule's lr writes reach every group
    with pytest.raises(ValueError, match="needs optim='muon'"):
        configure_optimizers(model)


def muon_names(model: LLMModel) -> set[str]:
    names = {id(p): n for n, p in model.named_parameters()}
    opt = configure_optimizers(model, optim="muon")
    assert isinstance(opt, MuonAdamW)
    return {names[id(p)] for g in opt.inner["muon"].param_groups for p in g["params"]}


def test_zoo_parameters_stay_off_muon() -> None:
    looped = LLMModel(zoo(loop_count=2, loop_start=0, loop_end=1, value_embeddings=True))
    muon = muon_names(looped)
    assert muon and all(n.startswith("blocks.") for n in muon)
    hybrid = muon_names(LLMModel(zoo(attn_type="gdn", num_layers=4)))
    assert hybrid and not any("ab_proj" in n for n in hybrid)


def attention_reference(model: LLMModel, idx: torch.Tensor) -> torch.Tensor:
    """Per-head max of q.k/sqrt(d) over causal pairs of block 0, computed from scratch."""
    block = model.blocks[0]
    with torch.no_grad():
        x = model.wte(idx) + model.wpe(torch.arange(idx.size(1)))
        q, k, _ = block.attn.c_attn(block.ln_1(x)).split(16, dim=-1)
        b, t = idx.shape
        q = q.view(b, t, 2, 8).transpose(1, 2)
        k = k.view(b, t, 2, 8).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(8)
        keep = torch.tril(torch.ones(t, t, dtype=torch.bool))
        return scores.masked_fill(~keep, float("-inf")).amax(dim=(0, 2, 3))


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_training_forward_records_the_per_head_attention_maximum(use_sdpa: bool) -> None:
    torch.manual_seed(0)
    model = LLMModel(zoo(qk_clip=1e6, use_sdpa=use_sdpa)).train()
    a, b = torch.randint(0, 50, (3, 8)), torch.randint(0, 50, (3, 8))
    model(a)
    attn = model.blocks[0].attn
    assert torch.allclose(attn.max_logit, attention_reference(model, a), atol=1e-6)
    model(b)  # running max over micro-batches
    both = torch.maximum(attention_reference(model, a), attention_reference(model, b))
    assert torch.allclose(attn.max_logit, both, atol=1e-6)
    attn.max_logit = None
    model.eval()(a)
    assert attn.max_logit is None  # eval forwards neither measure nor need the slow path


def test_qk_clip_brings_only_the_hot_heads_down_to_tau() -> None:
    torch.manual_seed(0)
    model = LLMModel(zoo(qk_clip=1e6)).train()
    x = torch.randint(0, 50, (3, 8))
    model(x)
    before = model.blocks[0].attn.max_logit.clone()
    assert before[0] != before[1]
    tau = float(before.min() + before.max()) / 2
    v_rows = model.blocks[0].attn.c_attn.weight[32:].clone()
    overall = max(b.attn.max_logit.max().item() for b in model.blocks)
    peak = apply_qk_clip(model, tau)
    assert peak.item() == pytest.approx(overall)
    assert all(b.attn.max_logit is None for b in model.blocks)  # measurement window reset
    model(x)
    after = model.blocks[0].attn.max_logit
    assert torch.allclose(after, torch.clamp(before, max=tau), rtol=1e-4)
    assert torch.equal(model.blocks[0].attn.c_attn.weight[32:], v_rows)  # values untouched


def test_qk_clip_with_grouped_query_heads_never_exceeds_tau() -> None:
    torch.manual_seed(0)
    model = LLMModel(zoo(qk_clip=1e6, num_kv_heads=1)).train()
    x = torch.randint(0, 50, (3, 8))
    model(x)
    tau = float(model.blocks[0].attn.max_logit.min()) * 0.5
    apply_qk_clip(model, tau)
    model(x)
    assert model.blocks[0].attn.max_logit.max().item() <= tau * 1.0001


def test_qk_clip_reduces_across_ranks_before_clipping(tmp_path: Path) -> None:
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("no gloo")
    torch.manual_seed(0)
    model = LLMModel(zoo(qk_clip=1e6)).train()
    x = torch.randint(0, 50, (3, 8))
    model(x)
    expected = model.blocks[0].attn.max_logit.clone()
    overall = max(b.attn.max_logit.max().item() for b in model.blocks)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    try:
        peak = apply_qk_clip(model, 0.5 * float(expected.min()))
    finally:
        dist.destroy_process_group()
    assert peak.item() == pytest.approx(overall)
    model(x)
    assert model.blocks[0].attn.max_logit.max().item() <= 0.5 * float(expected.min()) * 1.0001


def test_train_logs_the_maximum_and_clips_after_each_step(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ids = torch.randint(0, 50, (8 * 8 + 1,)).tolist()
    loader = create_dataloader(ids, 8, batch_size=2, shuffle=False)
    model = LLMModel(zoo(qk_clip=1e-4, muon_per_head=True))
    q_before = model.blocks[0].attn.c_attn.weight[:16].norm().item()
    res = train(
        model,
        loader,
        None,
        max_steps=2,
        checkpoint_dir=tmp_path,
        device=CPU,
        optim="muon",
        log_max_logit=True,
    )
    assert all(row["max_logit"] > 0 for row in res["history"])
    assert model.blocks[0].attn.c_attn.weight[:16].norm().item() < 0.1 * q_before
    assert model.blocks[0].attn.max_logit is None and model.blocks[0].attn.track_logits
    plain = LLMModel(TINY)
    kw: dict[str, Any] = {"max_steps": 1, "checkpoint_dir": tmp_path, "device": CPU}
    res = train(plain, loader, None, log_max_logit=True, **kw)
    assert res["history"][0]["max_logit"] > 0
    assert not plain.blocks[0].attn.track_logits  # only qk_clip keeps measuring afterwards
    plain_run = train(LLMModel(TINY), loader, None, **kw)
    assert "max_logit" not in plain_run["history"][0]
    assert plain_run["step_loss"] == [] and plain_run["step_max_logit"] == []
    with pytest.raises(ValueError, match="dense attention"):
        train(LLMModel(zoo(attn_type="gdn")), loader, None, log_max_logit=True, **kw)


def test_per_head_muon_state_round_trips_and_refuses_a_fused_state(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ids = torch.randint(0, 50, (8 * 8 + 1,)).tolist()
    loader = create_dataloader(ids, 8, batch_size=2, shuffle=False)
    cfg = zoo(muon_per_head=True)
    res = train(
        LLMModel(cfg), loader, None, max_steps=2, checkpoint_dir=tmp_path, device=CPU, optim="muon"
    )
    fresh = LLMModel(cfg)
    opt = configure_optimizers(fresh, optim="muon")
    load_checkpoint(res["checkpoint_path"], fresh, opt)
    bufs = [s["momentum_buffer"] for s in opt.inner["muon"].state.values()]
    assert len(bufs) == 4 * TINY.num_layers and all(b.abs().sum() > 0 for b in bufs)
    fused_opt = configure_optimizers(LLMModel(TINY), optim="muon")
    with pytest.raises(ValueError, match="parameter groups"):
        load_checkpoint(res["checkpoint_path"], LLMModel(cfg), fused_opt)


def _clip_run(root: Path, **kw: Any) -> tuple[dict[str, Any], LLMModel]:
    """6 steps of per-head Muon with an active QK-clip; `kw` overrides train() arguments."""
    torch.manual_seed(0)
    ids = torch.randint(0, 50, (8 * 8 + 1,)).tolist()
    model = LLMModel(zoo(muon_per_head=True, qk_clip=1e-3))
    loader = create_dataloader(ids, 8, batch_size=2, seed=3)
    args: dict[str, Any] = {
        "max_steps": 6, "eval_interval": 2, "checkpoint_dir": root, "device": CPU,
        "optim": "muon", "log_max_logit": True,
    }  # fmt: skip
    return train(model, loader, None, **(args | kw)), model


def test_qk_clip_run_resumes_to_the_same_weights_and_log(tmp_path: Path) -> None:
    full, full_model = _clip_run(tmp_path / "full")
    part, _ = _clip_run(tmp_path / "part", stop_after=3)
    resumed, resumed_model = _clip_run(tmp_path / "part", resume=part["last_checkpoint_path"])
    for (name, a), b in zip(
        full_model.state_dict().items(), resumed_model.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b), name
    assert resumed["history"] == full["history"]
    assert all("max_logit" in row for row in full["history"])
    assert len(full["step_loss"]) == len(full["step_max_logit"]) == 6
    assert len(part["step_loss"]) == 3 and len(resumed["step_loss"]) == 3  # own steps only
    assert full["step_loss"][3:] == resumed["step_loss"]
    with pytest.raises(ValueError, match="log_max_logit"):
        _clip_run(tmp_path / "part", resume=part["last_checkpoint_path"], log_max_logit=False)


def test_logit_measurement_cannot_run_under_compile(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="compile_model"):
        _clip_run(tmp_path / "c", compile_model=True)
