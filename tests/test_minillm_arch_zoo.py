"""Architecture zoo: speedrun block, loops, residual, n-gram, quantisation, validation, depth."""

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

from minillm.cli import apply_depth, build_parser, continued_arch_overrides
from minillm.models.model import (
    CONTINUE_FIELDS,
    CausalSelfAttention,
    FeedForward,
    LLMConfig,
    LLMModel,
    cache_start,
    execution_schedule,
    load_continued,
    migrate_state_dict,
    value_embed_layers,
)
from minillm.models.residual import GatedResidual
from minillm.train.quantization import QuantLinear
from minillm.train.train import load_model

ZOO_FIELDS = {
    "qk_norm",
    "value_embeddings",
    "residual_scalars",
    "logit_softcap",
    "muon_per_head",
    "qk_clip",
    "causal",
    "loop_count",
    "loop_start",
    "loop_end",
    "weight_quant",
    "activation_bits",
    "residual_type",
    "ngram_buckets",
    "ngram_layer",
}


def make(**kw: Any) -> LLMConfig:
    base: dict[str, Any] = {
        "vocab_size": 64,
        "context_length": 16,
        "d_model": 32,
        "num_layers": 4,
        "num_heads": 4,
    }
    return LLMConfig(**{**base, **kw})


SPEEDRUN = {
    "mlp_type": "relu2",
    "qk_norm": True,
    "value_embeddings": True,
    "residual_scalars": True,
    "logit_softcap": 5.0,
}
LOOP = {"loop_count": 2, "loop_start": 1, "loop_end": 3}
VARIANTS: dict[str, dict[str, Any]] = {
    "relu2": {"mlp_type": "relu2"},
    "qk_norm": {"qk_norm": True},
    "value_embeddings": {"value_embeddings": True},
    "value_gqa": {"value_embeddings": True, "num_kv_heads": 2, "qk_norm": True},
    "scalars": {"residual_scalars": True},
    "softcap": {"logit_softcap": 5.0},
    "speedrun_rope": {**SPEEDRUN, "pos_encoding": "rope"},
    "loop": LOOP,
    "loop_speedrun": {**SPEEDRUN, **LOOP},
    "loop_to_end": {"loop_count": 3, "loop_start": 2},
    "ngram": {"ngram_buckets": 32, "ngram_layer": 2},
    "ngram_first_layer": {"ngram_buckets": 32, "ngram_layer": 0},
    "gdn": {"attn_type": "gdn"},
    "differential": {"attn_type": "differential"},
    "attnres": {"residual_type": "attnres"},
    "attnres_ngram": {"residual_type": "attnres", "ngram_buckets": 32},
    "gated": {"residual_type": "gated", "hc_streams": 2},
    "mhc": {"hc_streams": 2},
    "ternary": {"weight_quant": "ternary", "activation_bits": 8},
    "gdn_loop_ngram": {"attn_type": "gdn", **LOOP, "ngram_buckets": 32},
}


def ids(batch: int = 2, length: int = 10, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 64, (batch, length), generator=g)


def cached_logits(model: LLMModel, x: torch.Tensor, split: int) -> torch.Tensor:
    cache = model.new_cache()
    parts = [model(x[:, :split], cache=cache)[0]]
    for i in range(split, x.size(1)):
        parts.append(model(x[:, i : i + 1], cache=cache)[0])
    return torch.cat(parts, dim=1)


# --- defaults: logits, state and old checkpoints are unchanged ---------------------------------


def test_default_state_dict_has_only_the_original_keys() -> None:
    model = LLMModel(make())
    expected = {"wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias", "lm_head.weight"}
    for i in range(4):
        for name in ("ln_1", "ln_2"):
            expected |= {f"blocks.{i}.{name}.weight", f"blocks.{i}.{name}.bias"}
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            expected |= {f"blocks.{i}.{name}.weight", f"blocks.{i}.{name}.bias"}
    assert set(model.state_dict()) == expected
    assert model.lm_head.weight is model.wte.weight
    assert model.schedule == [(i, -1) for i in range(4)]
    assert len(model.new_cache()) == 4


def test_old_checkpoint_config_loads_with_defaults(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = LLMModel(make())
    old = {k: v for k, v in asdict(model.config).items() if k not in ZOO_FIELDS}
    path = tmp_path / "old.pt"
    torch.save({"config": old, "model_state_dict": model.state_dict()}, path)
    loaded = load_model(path)
    assert loaded.config == model.config
    x = ids()
    assert torch.equal(loaded.eval()(x)[0], model.eval()(x)[0])


def test_every_new_config_field_is_a_cli_flag() -> None:
    names = {f.name for f in fields(LLMConfig)}
    assert names >= ZOO_FIELDS
    args = build_parser().parse_args(["pretrain"])
    for name in ZOO_FIELDS:
        assert getattr(args, name) == getattr(LLMConfig, name)


# --- causality and cache equality --------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_future_tokens_do_not_change_past_logits(name: str) -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**VARIANTS[name])).eval()
    a = ids(length=10)
    b = a.clone()
    b[:, 6:] = ids(length=4, seed=1)
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[:, :6], lb[:, :6], atol=1e-5)
    assert not torch.allclose(la[:, 6:], lb[:, 6:])


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_cached_decoding_equals_full_forward(name: str) -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**VARIANTS[name])).eval()
    x = ids(length=12)
    full = model(x)[0]
    for split in (1, 5):
        assert torch.allclose(cached_logits(model, x, split), full, atol=1e-4)


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_speedrun_block_sdpa_matches_manual_and_cache(use_sdpa: bool) -> None:
    torch.manual_seed(0)
    cfg = make(**SPEEDRUN, use_sdpa=use_sdpa, num_kv_heads=2)
    model = LLMModel(cfg).eval()
    other = LLMModel(make(**SPEEDRUN, use_sdpa=not use_sdpa, num_kv_heads=2)).eval()
    other.load_state_dict(model.state_dict())
    x = ids(length=12)
    assert torch.allclose(model(x)[0], other(x)[0], atol=1e-5)
    assert torch.allclose(cached_logits(model, x, 4), model(x)[0], atol=1e-4)


@pytest.mark.parametrize("name", ["gdn", "ngram", "loop", "value_embeddings", "attnres"])
def test_generate_with_and_without_cache_agree(name: str) -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**VARIANTS[name]))
    prompt = ids(batch=1, length=3)
    fast = model.generate(prompt, 8, temperature=0.0)
    slow = model.generate(prompt, 8, temperature=0.0, use_cache=False)
    assert torch.equal(fast, slow)


def test_hybrid_layout_is_three_linear_to_one_dense() -> None:
    model = LLMModel(make(attn_type="gdn"))
    kinds = [type(b.attn).__name__ for b in model.blocks]
    assert kinds == ["GatedDeltaAttention"] * 3 + ["CausalSelfAttention"]


def test_bidirectional_model_sees_the_future_and_refuses_decoding() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(causal=False)).eval()
    a = ids(length=8)
    b = a.clone()
    b[:, 6:] = ids(length=2, seed=1)
    assert not torch.allclose(model(a)[0][:, :6], model(b)[0][:, :6])
    with pytest.raises(ValueError, match="causal"):
        model.generate(a, 2)
    with pytest.raises(ValueError, match="causal"):
        model(a, cache=model.new_cache())


# --- speedrun pieces ---------------------------------------------------------------------------


def test_relu2_is_relu_squared_with_gelu_width() -> None:
    cfg = make(mlp_type="relu2")
    assert cfg.d_ff == make().d_ff == 4 * 32
    ff = FeedForward(cfg)
    x = torch.randn(2, 5, 32)
    assert torch.allclose(ff(x), ff.c_proj(F.relu(ff.c_fc(x)).square()))
    assert make(mlp_type="swiglu").d_ff == 128  # unchanged rule


def test_qk_norm_makes_attention_blind_to_q_and_k_scale() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32)
    for qk_norm in (True, False):
        att = CausalSelfAttention(make(qk_norm=qk_norm)).eval()
        ref = att(x)
        with torch.no_grad():
            att.c_attn.weight[:32] *= 3.0
            att.c_attn.bias[:32] *= 3.0
            att.c_attn.weight[32:64] *= 0.5
            att.c_attn.bias[32:64] *= 0.5
        assert torch.allclose(att(x), ref, atol=1e-5) == qk_norm


def test_softcap_bounds_logits_and_is_tanh_of_the_raw_ones() -> None:
    torch.manual_seed(0)
    base = LLMModel(make()).eval()
    capped = LLMModel(make(logit_softcap=0.05)).eval()
    capped.load_state_dict(base.state_dict())
    x = ids()
    raw, out = base(x)[0], capped(x)[0]
    assert out.abs().max() <= 0.05  # fp32 tanh saturates to the cap
    assert torch.allclose(out, 0.05 * torch.tanh(raw / 0.05), atol=1e-6)


def test_value_embedding_tables_follow_layers_and_kv_width() -> None:
    assert value_embed_layers(make()) == {}
    assert value_embed_layers(make(value_embeddings=True)) == {0: 0, 3: 0, 1: 1, 2: 1}
    assert value_embed_layers(make(value_embeddings=True, num_layers=1)) == {0: 0}
    model = LLMModel(make(value_embeddings=True, num_kv_heads=2))
    assert [tuple(t.weight.shape) for t in model.value_embeds] == [(64, 16), (64, 16)]
    assert all(b.attn.v_mix is not None for b in model.blocks)


def test_value_embeddings_add_token_information_to_values() -> None:
    torch.manual_seed(0)
    base = LLMModel(make()).eval()
    ve = LLMModel(make(value_embeddings=True)).eval()
    ve.load_state_dict(base.state_dict(), strict=False)
    x = ids()
    with torch.no_grad():
        for b in ve.blocks:
            b.attn.v_mix.copy_(torch.tensor([1.0, 0.0]))
    assert torch.allclose(ve(x)[0], base(x)[0], atol=1e-6)  # mix (1, 0) = no value embedding
    with torch.no_grad():
        for table in ve.value_embeds:
            table.weight.mul_(50.0)
        for b in ve.blocks:
            b.attn.v_mix.copy_(torch.tensor([0.0, 1.0]))
    assert not torch.allclose(ve(x)[0], base(x)[0], atol=1e-3)
    with pytest.raises(ValueError, match="v_mix"):
        ve.blocks[0].attn(torch.randn(1, 3, 32))  # a layer owning v_mix needs its embedding


def test_residual_scalars_start_at_resid_one_x0_tenth_and_can_be_neutral() -> None:
    torch.manual_seed(0)
    base = LLMModel(make()).eval()
    sc = LLMModel(make(residual_scalars=True)).eval()
    sc.load_state_dict(base.state_dict(), strict=False)
    assert torch.equal(sc.resid_lambdas, torch.ones(4))
    assert torch.allclose(sc.x0_lambdas, torch.full((4,), 0.1))
    x = ids()
    assert not torch.allclose(sc(x)[0], base(x)[0], atol=1e-6)
    with torch.no_grad():
        sc.x0_lambdas.zero_()
    assert torch.allclose(sc(x)[0], base(x)[0], atol=1e-6)


def test_speedrun_block_trains_every_new_parameter() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**SPEEDRUN)).train()
    x = ids()
    _, loss = model(x, targets=x)
    assert loss is not None
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
    assert model.resid_lambdas is not None and model.resid_lambdas.grad.abs().sum() > 0
    assert model.blocks[0].attn.v_mix.grad.abs().sum() > 0


# --- loop ---------------------------------------------------------------------------------------


def test_schedule_repeats_the_range_and_cache_has_one_entry_per_pass() -> None:
    cfg = make(**LOOP)
    assert execution_schedule(cfg) == [(0, -1), (1, 0), (2, 0), (1, 1), (2, 1), (3, -1)]
    model = LLMModel(cfg).eval()
    cache = model.new_cache()
    assert len(cache) == 6
    model(ids(), cache=cache)
    assert cache[1]["k"] is not cache[3]["k"]  # layer 1, pass 0 and pass 1: separate caches
    assert not torch.allclose(cache[1]["k"], cache[3]["k"])
    with pytest.raises(ValueError, match="cache needs 6"):
        model(ids(), cache=[{} for _ in range(4)])
    assert make(loop_count=3, loop_start=2).loop_end == 0
    assert len(execution_schedule(make(loop_count=3, loop_start=2))) == 2 + 3 * 2


def test_loop_matches_a_hand_unrolled_forward_with_known_gates() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**LOOP)).eval()
    with torch.no_grad():
        for gate in model.loop_gates:
            gate.weight.zero_()
            gate.bias.zero_()  # every gate 0.5
    x = ids()
    with torch.no_grad():
        h = model.wte(x) + model.wpe(torch.arange(x.size(1)))
        h = model.blocks[0](h)
        for _ in range(2):
            u = model.blocks[2](model.blocks[1](h))
            h = h + 0.5 * (u - h)
        expected = model.lm_head(model.ln_f(model.blocks[3](h)))
    assert torch.allclose(model(x)[0], expected, atol=1e-6)


def test_loop_gradients_reach_gates_and_shared_weights_through_the_second_pass() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**LOOP)).train()
    with torch.no_grad():  # a closed pass 0 and an open pass 1: the second pass dominates
        model.loop_gates[0].bias.fill_(-4.0)
        model.loop_gates[1].bias.fill_(4.0)
    x = ids()
    _, loss = model(x, targets=x)
    assert loss is not None
    loss.backward()
    for k in (0, 1):
        assert model.loop_gates[k].weight.grad is not None
    assert model.loop_gates[0].bias.grad is not None and model.loop_gates[1].bias.grad is not None
    assert model.loop_gates[1].weight.grad.abs().sum() > 0
    for i in (1, 2):
        grad = model.blocks[i].attn.c_attn.weight.grad
        assert grad is not None and grad.abs().sum() > 0
    assert model.blocks[0].attn.c_attn.weight.grad is not None


def test_loop_with_open_first_gate_and_closed_later_gates_is_the_baseline() -> None:
    torch.manual_seed(0)
    base = LLMModel(make()).eval()
    loop = LLMModel(make(loop_count=3, loop_start=1, loop_end=3)).eval()
    loop.load_state_dict(base.state_dict(), strict=False)
    x = ids()
    with torch.no_grad():
        for k, gate in enumerate(loop.loop_gates):
            gate.bias.fill_(60.0 if k == 0 else -60.0)
    assert torch.allclose(loop(x)[0], base(x)[0], atol=1e-5)
    fresh = LLMModel(make(loop_count=3, loop_start=1, loop_end=3)).eval()  # default gate init
    fresh.load_state_dict(base.state_dict(), strict=False)
    assert torch.allclose(fresh(x)[0], base(x)[0], atol=5e-3)
    assert [g.bias.item() for g in fresh.loop_gates] == [6.0, -6.0, -6.0]


def _save(model: LLMModel, path: Path) -> Path:
    torch.save({"config": asdict(model.config), "model_state_dict": model.state_dict()}, path)
    return path


def test_continued_init_adds_gates_and_keeps_every_old_weight(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base = LLMModel(make())
    path = _save(base, tmp_path / "base.pt")
    model, fresh = load_continued(path, loop_count=2, loop_start=1, loop_end=3)
    assert fresh == [f"loop_gates.{k}.{p}" for k in (0, 1) for p in ("bias", "weight")]
    for name, tensor in base.state_dict().items():
        assert torch.equal(model.state_dict()[name], tensor), name
    assert model.config.loop_count == 2
    with pytest.raises(RuntimeError):  # the strict loader refuses the extra gate keys, loudly
        base.load_state_dict(model.state_dict())


def test_continued_init_rejects_structure_changes_and_foreign_keys(tmp_path: Path) -> None:
    base = LLMModel(make())
    path = _save(base, tmp_path / "base.pt")
    with pytest.raises(ValueError, match="d_model"):
        load_continued(path, d_model=64)
    with pytest.raises(ValueError, match="mlp_type"):
        load_continued(path, mlp_type="relu2")
    loop = LLMModel(make(**LOOP))
    state = base.state_dict()
    missing = {k: v for k, v in state.items() if k != "blocks.1.mlp.c_fc.weight"}
    with pytest.raises(ValueError, match="missing_non_new"):
        migrate_state_dict(loop, missing)
    with pytest.raises(ValueError, match="unexpected"):
        migrate_state_dict(base, {**state, "extra.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="shape_mismatch"):
        migrate_state_dict(base, {**state, "wte.weight": torch.zeros(3, 3)})
    assert {f.name for f in fields(LLMConfig)} >= CONTINUE_FIELDS


def test_loop_costs_only_its_gates() -> None:
    plain = sum(p.numel() for p in LLMModel(make()).parameters())
    looped = sum(p.numel() for p in LLMModel(make(**LOOP)).parameters())
    assert looped - plain == 2 * (32 + 1)


# --- residual variants and n-gram ---------------------------------------------------------------


def test_gated_residual_starts_as_a_plain_residual_and_learns_its_gates() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(hc_streams=2, residual_type="gated")).train()
    for b in model.blocks:
        assert cast(GatedResidual, b.hc_attn).up.weight.abs().sum() == 0
    x = ids()
    _, loss = model(x, targets=x)
    assert loss is not None
    loss.backward()
    assert cast(GatedResidual, model.blocks[0].hc_attn).up.weight.grad.abs().sum() > 0


def test_attention_residual_reads_from_every_layer() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(residual_type="attnres")).train()
    assert len(model.attn_res) == 5
    x = ids()
    _, loss = model(x, targets=x)
    assert loss is not None
    loss.backward()
    assert all(m.query.grad is not None for m in model.attn_res)


def test_ngram_table_changes_output_through_hashed_context() -> None:
    torch.manual_seed(0)
    base = LLMModel(make()).eval()
    ng = LLMModel(make(ngram_buckets=32, ngram_layer=2)).eval()
    ng.load_state_dict(base.state_dict(), strict=False)
    x = ids()
    assert not torch.allclose(ng(x)[0], base(x)[0], atol=1e-6)
    with torch.no_grad():
        ng.ngram.bigram.weight.zero_()
        ng.ngram.trigram.weight.zero_()
    assert torch.allclose(ng(x)[0], base(x)[0], atol=1e-6)
    cache = ng.new_cache()
    ng(x, cache=cache)
    assert cache[2]["ngram_prefix"].tolist() == x[:, -2:].tolist()


# --- quantisation integration ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["ternary", "int8", "int4"])
def test_quantised_model_keeps_the_tied_head_and_state_keys(mode: str) -> None:
    torch.manual_seed(0)
    base = LLMModel(make())
    q = LLMModel(make(weight_quant=mode, activation_bits=8)).train()
    assert q.lm_head.weight is q.wte.weight
    assert not isinstance(q.lm_head, QuantLinear)
    assert isinstance(q.blocks[0].attn.c_attn, QuantLinear)
    assert q.state_dict().keys() == base.state_dict().keys()
    q.load_state_dict(base.state_dict())  # a float checkpoint loads into the quantised model
    x = ids()
    _, loss = q(x, targets=x)
    assert loss is not None
    loss.backward()
    weight = q.blocks[0].mlp.c_fc.weight
    assert weight.dtype == torch.float32 and weight.grad is not None and weight.grad.abs().sum() > 0
    assert q.wte.weight.grad is not None  # embedding and head share one master weight


def test_quantisation_composes_with_speedrun_and_loop() -> None:
    torch.manual_seed(0)
    model = LLMModel(make(**SPEEDRUN, **LOOP, weight_quant="int8")).eval()
    x = ids(length=12)
    assert torch.allclose(cached_logits(model, x, 4), model(x)[0], atol=1e-4)


# --- validation: unsupported combinations are errors, never ignored flags -----------------------

INVALID: list[dict[str, Any]] = [
    {"attn_type": "gdn", "qk_norm": True},
    {"attn_type": "gdn", "value_embeddings": True},
    {"attn_type": "differential", "qk_clip": 10.0},
    {"attn_type": "csa", "muon_per_head": True},
    {"attn_type": "gdn", "num_kv_heads": 2},
    {"attn_type": "differential", "num_heads": 3, "d_model": 33},
    {"attn_type": "gdn", "causal": False},
    {"attn_type": "csa", "causal": False},
    {"attn_type": "gdn", "mtp_depth": 1},
    {"causal": False, "mtp_depth": 1},
    {"attn_type": "bogus"},
    {"mlp_type": "relu"},
    {"qk_clip": 10.0, "qk_norm": True},
    {"qk_clip": -1.0},
    {"logit_softcap": -1.0},
    {"loop_start": 1},
    {"loop_end": 2},
    {"loop_count": 0},
    {"loop_count": 2, "loop_start": 3, "loop_end": 2},
    {"loop_count": 2, "loop_end": 9},
    {"loop_count": 2, "n_experts": 4},
    {"loop_count": 2, "hc_streams": 2},
    {"loop_count": 2, "residual_type": "attnres"},
    {"residual_type": "gated"},
    {"residual_type": "attnres", "hc_streams": 2},
    {"residual_type": "bogus"},
    {"residual_scalars": True, "residual_type": "attnres"},
    {"residual_scalars": True, "hc_streams": 2},
    {"residual_type": "gated", "hc_streams": 2, "weight_quant": "int8"},
    {"weight_quant": "int2"},
    {"activation_bits": 4},
    {"ngram_layer": 2},
    {"ngram_buckets": 8, "ngram_layer": 4},
    {"ngram_buckets": -1},
]


@pytest.mark.parametrize("kw", INVALID, ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()))
def test_unsupported_combinations_raise(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make(**kw)


def test_supported_neighbours_of_the_invalid_cases_construct() -> None:
    make(attn_type="differential", qk_clip=0.0, residual_scalars=True)
    make(n_experts=4, mlp_type="relu2", logit_softcap=3.0)
    make(attn_type="csa", residual_scalars=True, ngram_buckets=8, ngram_layer=3)
    make(hc_streams=2, value_embeddings=True, qk_norm=True)
    make(qk_clip=100.0, muon_per_head=True, num_kv_heads=2)
    make(loop_count=2, loop_start=0, loop_end=4, weight_quant="int4")


def test_cache_start_and_blocks_accept_a_position_only_cache() -> None:
    assert cache_start(None) == 0 and cache_start([{}]) == 0
    assert cache_start([{"position": torch.tensor(7)}]) == 7
    assert cache_start([{"k": torch.zeros(1, 2, 5, 4)}]) == 5


# --- depth preset and flags ---------------------------------------------------------------------


def parse(*argv: str) -> Any:
    args = build_parser().parse_args(["pretrain", *argv])
    apply_depth(args)
    return args


def test_depth_derives_width_and_heads() -> None:
    a = parse("--depth", "8")
    assert (a.num_layers, a.d_model, a.num_heads) == (8, 512, 8)
    a = parse("--depth", "12")
    assert (a.num_layers, a.d_model, a.num_heads) == (12, 768, 12)
    LLMConfig(num_layers=a.num_layers, d_model=a.d_model, num_heads=a.num_heads)


def test_explicit_size_flags_beat_depth_even_at_the_default_value() -> None:
    a = parse("--depth", "8", "--d-model", "256")
    assert (a.num_layers, a.d_model, a.num_heads) == (8, 256, 4)
    a = parse("--depth", "8", "--num-layers", "6", "--num-heads", "16")
    assert (a.num_layers, a.d_model, a.num_heads) == (6, 512, 16)
    a = parse("--depth", "8", "--d-model", "256", "--num-heads", "8", "--num-layers", "6")
    assert (a.num_layers, a.d_model, a.num_heads) == (6, 256, 8)  # defaults typed out still win


def test_no_depth_leaves_the_old_defaults_as_plain_ints() -> None:
    a = parse()
    assert (a.num_layers, a.d_model, a.num_heads) == (6, 256, 8)
    assert all(type(getattr(a, n)) is int for n in ("num_layers", "d_model", "num_heads"))
    b = build_parser().parse_args(["reason-pretrain", "--depth", "4"])
    apply_depth(b)
    assert (b.num_layers, b.d_model, b.num_heads) == (4, 256, 4)


def test_depth_conflicts_exit() -> None:
    with pytest.raises(SystemExit):
        parse("--depth", "-1")
    with pytest.raises(SystemExit):
        parse("--depth", "8", "--init", "runs/x/ckpt.pt")


def test_bool_flags_parse_both_ways_and_keep_defaults() -> None:
    assert parse().qk_norm is False and parse().causal is True
    assert parse("--qk-norm").qk_norm is True
    assert parse("--no-causal").causal is False
    assert parse("--qk-norm", "--no-qk-norm").qk_norm is False
    a = parse("--loop-count", "2", "--loop-start", "1", "--logit-softcap", "15")
    assert (a.loop_count, a.loop_start, a.logit_softcap) == (2, 1, 15.0)
    assert parse("--weight-quant", "int8").weight_quant == "int8"


def test_continued_overrides_allow_only_continuation_fields() -> None:
    assert continued_arch_overrides(parse()) == {}
    got = continued_arch_overrides(parse("--loop-count", "2", "--loop-end", "3"))
    assert got == {"loop_count": 2, "loop_end": 3}
    with pytest.raises(SystemExit):
        continued_arch_overrides(parse("--mlp-type", "relu2"))
