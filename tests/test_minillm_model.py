import pytest
import torch

from minillm.data.dataset import SlidingWindowDataset
from minillm.models.model import LLMConfig, LLMModel, count_parameters
from minillm.train.pretrained import map_hf_key_to_minigpt
from minillm.train.train import get_lr_multiplier

TINY = LLMConfig(vocab_size=64, context_length=16, d_model=32, num_layers=2, num_heads=4)


def test_sliding_window_shapes_and_shift() -> None:
    ds = SlidingWindowDataset(list(range(20)), context_length=4, stride=2)
    assert len(ds) == 8
    x, y = ds[1]
    assert x.tolist() == [2, 3, 4, 5]
    assert y.tolist() == [3, 4, 5, 6]


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_causal_mask_future_does_not_change_past(use_sdpa: bool) -> None:
    torch.manual_seed(0)
    cfg = LLMConfig(**{**TINY.__dict__, "use_sdpa": use_sdpa})
    model = LLMModel(cfg).eval()
    a = torch.randint(0, 64, (1, 10))
    b = a.clone()
    b[0, 6:] = torch.randint(0, 64, (4,))
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :6], lb[0, :6], atol=1e-5)
    assert not torch.allclose(la[0, 6:], lb[0, 6:])


def test_sdpa_matches_manual_attention() -> None:
    torch.manual_seed(0)
    manual = LLMModel(TINY).eval()
    sdpa = LLMModel(LLMConfig(**{**TINY.__dict__, "use_sdpa": True})).eval()
    sdpa.load_state_dict(manual.state_dict())
    x = torch.randint(0, 64, (2, 12))
    assert torch.allclose(manual(x)[0], sdpa(x)[0], atol=1e-5)


def test_gpt2_124m_param_count_tied() -> None:
    with torch.device("meta"):
        model = LLMModel(LLMConfig())
    assert model.lm_head.weight is model.wte.weight
    assert count_parameters(model) == 124_439_808


def test_generate_greedy_is_deterministic() -> None:
    torch.manual_seed(0)
    model = LLMModel(TINY)
    x = torch.tensor([[1, 2, 3]])
    out1 = model.generate(x, 20, temperature=0.0)
    out2 = model.generate(x, 20, temperature=0.0)
    assert out1.shape == (1, 23)
    assert torch.equal(out1, out2)
    sampled = model.generate(x, 5, temperature=1.0, top_k=1)
    assert torch.equal(sampled, out1[:, :8])


@pytest.mark.parametrize("pos_encoding", ["learned", "rope"])
@pytest.mark.parametrize("use_sdpa", [False, True])
def test_kv_cache_generate_matches_full_recompute(use_sdpa: bool, pos_encoding: str) -> None:
    torch.manual_seed(0)
    cfg = LLMConfig(**{**TINY.__dict__, "use_sdpa": use_sdpa, "pos_encoding": pos_encoding})
    model = LLMModel(cfg)
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    # 3 + 20 > context_length 16, so this also covers the crop-and-recompute fallback.
    cached = model.generate(x, 20, temperature=0.0)
    reference = model.generate(x, 20, temperature=0.0, use_cache=False)
    assert torch.equal(cached, reference)


def test_rope_has_no_wpe_and_depends_on_token_order() -> None:
    torch.manual_seed(0)
    model = LLMModel(LLMConfig(**{**TINY.__dict__, "pos_encoding": "rope"})).eval()
    assert not hasattr(model, "wpe")
    assert not any("wpe" in name for name, _ in model.named_parameters())
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[2, 1, 3, 4, 5]])
    la, _ = model(a)
    lb, _ = model(b)
    assert la.shape == (1, 5, 64)
    assert not torch.allclose(la[0, -1], lb[0, -1])


def test_no_bias_keeps_layernorm_scale() -> None:
    model = LLMModel(LLMConfig(**{**TINY.__dict__, "bias": False}))
    for ln in (model.blocks[0].ln_1, model.blocks[0].ln_2, model.ln_f):
        assert ln.weight is not None
        assert ln.bias is None


def test_lr_schedule_warmup_and_cosine() -> None:
    assert get_lr_multiplier(0, 10, 100) == pytest.approx(0.1)
    assert get_lr_multiplier(9, 10, 100) == pytest.approx(1.0)
    assert get_lr_multiplier(100, 10, 100) == pytest.approx(0.1)
    assert get_lr_multiplier(55, 10, 100) == pytest.approx(0.55)


def test_hf_key_mapping() -> None:
    assert map_hf_key_to_minigpt("h.3.attn.c_attn.weight") == ("blocks.3.attn.c_attn.weight", True)
    assert map_hf_key_to_minigpt("transformer.h.0.ln_1.bias") == ("blocks.0.ln_1.bias", False)
    assert map_hf_key_to_minigpt("wte.weight") == ("wte.weight", False)


def test_overfit_single_batch() -> None:
    torch.manual_seed(0)
    model = LLMModel(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 64, (4, 16))
    y = torch.roll(x, -1, dims=1)
    loss_value = float("inf")
    for _ in range(200):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        opt.step()
        loss_value = loss.item()
        if loss_value < 0.1:
            break
    assert loss_value < 0.1
