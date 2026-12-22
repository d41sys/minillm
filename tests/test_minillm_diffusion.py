import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import create_dataloader
from minillm.eval.leaderboard import score_text
from minillm.models.model import LLMConfig, LLMModel
from minillm.train.diffusion import (
    T_MIN,
    masked_loss,
    sample_diffusion,
    score_text_bound,
    train_diffusion,
)
from minillm.train.train import load_checkpoint, load_model

CPU = torch.device("cpu")
V, MASK = 6, 5  # vocabulary of the stub models; token 5 is [MASK]


class Table(nn.Module):
    """Controlled model: the logits at a position are a table row chosen by the token there."""

    def __init__(self, vocab: int = V, causal: bool = False, hostile: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(causal=causal, vocab_size=vocab, context_length=24)
        self.table = nn.Parameter(torch.randn(vocab, vocab))
        self.hostile = hostile
        self.inputs: list[torch.Tensor] = []

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.inputs.append(idx.clone())
        logits = self.table[idx]
        if self.hostile:  # the mask token is by far the most likely output everywhere
            logits = logits.clone()
            logits[..., MASK] += 1e3
        return logits, None


def hand_loss(
    table: torch.Tensor, clean: torch.Tensor, masked: torch.Tensor, t: list[float]
) -> float:
    total = 0.0
    for b in range(clean.size(0)):
        for i in range(clean.size(1)):
            if masked[b, i]:  # the model saw [MASK] here, so its row is table[MASK]
                row = table[MASK].tolist()
                log_z = math.log(sum(math.exp(v) for v in row))
                total += (log_z - row[int(clean[b, i])]) / t[b]
    return total / clean.numel()


def test_masked_loss_equals_handwritten_inverse_probability_weighted_sum() -> None:
    torch.manual_seed(0)
    model = Table()
    clean = torch.randint(0, MASK, (3, 7))
    t = [0.3, 0.6, 0.9]
    loss = masked_loss(
        model, clean, MASK, t=torch.tensor(t), generator=torch.Generator().manual_seed(4)
    )
    draw = torch.rand(3, 7, generator=torch.Generator().manual_seed(4))
    masked = draw < torch.tensor(t)[:, None]
    assert masked.any() and not masked.all()
    expected = hand_loss(model.table.detach(), clean, masked, t)
    assert loss.item() == pytest.approx(expected, rel=1e-4)
    seen = model.inputs[0]  # unmasked positions are clean, masked ones are [MASK]
    assert torch.equal(seen, torch.where(masked, torch.full_like(clean, MASK), clean))

    # t=None draws one rate per sequence from U(T_MIN, 1) first, then the masks
    gen = torch.Generator().manual_seed(9)
    loss = masked_loss(model, clean, MASK, generator=gen)
    ref = torch.Generator().manual_seed(9)
    rates = T_MIN + (1 - T_MIN) * torch.rand(3, generator=ref)
    masked = torch.rand(3, 7, generator=ref) < rates[:, None]
    expected = hand_loss(model.table.detach(), clean, masked, rates.tolist())
    assert loss.item() == pytest.approx(expected, rel=1e-4)


def test_loss_is_unbiased_for_the_per_token_cross_entropy() -> None:
    model = Table()
    with torch.no_grad():
        model.table.zero_()  # uniform prediction: every token costs log V
    clean = torch.randint(0, MASK, (4000, 8))
    loss = masked_loss(model, clean, MASK, t=0.5, generator=torch.Generator().manual_seed(0))
    assert loss.item() == pytest.approx(math.log(V), rel=0.05)  # without the 1/t it is half


def test_no_mask_draw_gives_zero_loss_with_zero_finite_gradient() -> None:
    model = Table()
    clean = torch.randint(0, MASK, (2, 5))
    loss = masked_loss(model, clean, MASK, t=1e-12, generator=torch.Generator().manual_seed(0))
    assert loss.item() == 0.0 and loss.requires_grad
    loss.backward()
    assert model.table.grad is not None
    assert torch.isfinite(model.table.grad).all() and model.table.grad.abs().sum() == 0


def test_masked_loss_gradient_reaches_only_the_mask_row_of_the_table() -> None:
    model = Table()
    clean = torch.randint(0, MASK, (2, 6))
    masked_loss(model, clean, MASK, t=0.7, generator=torch.Generator().manual_seed(1)).backward()
    grad = model.table.grad
    assert grad is not None and grad[MASK].abs().sum() > 0
    # clean tokens are only inputs: they select rows that are never scored
    assert grad[:MASK].abs().sum() == 0


def test_masked_loss_rejects_bad_inputs() -> None:
    clean = torch.randint(0, MASK, (2, 4))
    with pytest.raises(ValueError, match="causal=False"):
        masked_loss(Table(causal=True), clean, MASK)
    with pytest.raises(ValueError, match="vocabulary"):
        masked_loss(Table(), clean, V)
    with pytest.raises(ValueError, match="already contain"):
        masked_loss(Table(), torch.full((1, 3), MASK), MASK)
    with pytest.raises(ValueError, match="masking rate"):
        masked_loss(Table(), clean, MASK, t=0.0)


class Flat(nn.Module):
    """Bidirectional stub with uniform logits, so every masked token costs exactly ln(vocab)."""

    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(causal=False, vocab_size=vocab, context_length=24)
        self.vocab = vocab

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.zeros(*idx.shape, self.vocab), None


def test_text_bound_matches_the_uniform_model_and_the_ar_score_bookkeeping() -> None:
    tok = BPETokenizer()
    tok.initialize()
    mask = tok.vocab_size  # one extra row for [MASK]
    text = "abcdefghij" * 5  # 50 bytes: windows of 8 leave a short last window
    model = Flat(mask + 1).train()
    kw = {"context_length": 8, "batch_size": 3, "device": CPU}
    r = score_text_bound(model, tok, text, mask_id=mask, draws=400, seed=1, **kw)
    ar = score_text(model, tok, text, **kw)
    assert (r["tokens"], r["bytes"], r["text_sha256"]) == (
        ar["tokens"],
        ar["bytes"],
        ar["text_sha256"],
    )
    assert r["bpb"] == pytest.approx(math.log2(mask + 1), rel=0.05)  # E[sum masked / t] = tokens
    assert model.training
    again = score_text_bound(model, tok, text, mask_id=mask, draws=400, seed=1, **kw)
    other = score_text_bound(model, tok, text, mask_id=mask, draws=400, seed=2, **kw)
    assert again["nll"] == r["nll"] and other["nll"] != r["nll"]
    with pytest.raises(ValueError, match="nonempty"):
        score_text_bound(model, tok, "", mask_id=mask, **kw)
    with pytest.raises(ValueError, match="causal=False"):
        score_text_bound(Table(causal=True), tok, text, mask_id=3, **kw)


def test_sampler_never_emits_the_mask_token_even_when_it_is_the_argmax() -> None:
    torch.manual_seed(0)
    model = Table(hostile=True)
    for temperature in (1.0, 0.0):
        out = sample_diffusion(model, 12, MASK, steps=3, batch_size=4, temperature=temperature)
        assert out.shape == (4, 12) and out.dtype == torch.long
        assert (out != MASK).all() and (out >= 0).all() and (out < V).all()
    assert not out.requires_grad


def test_sampler_is_deterministic_for_a_seed_and_varies_across_seeds() -> None:
    torch.manual_seed(0)
    model = Table(vocab=20)
    a = sample_diffusion(model, 24, 19, steps=6, batch_size=2, seed=3)
    b = sample_diffusion(model, 24, 19, steps=6, batch_size=2, seed=3)
    c = sample_diffusion(model, 24, 19, steps=6, batch_size=2, seed=4)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_sampler_reveals_in_steps_and_conditions_on_clean_positions() -> None:
    torch.manual_seed(0)
    model = Table()
    model.train()
    prefix = torch.tensor([1, 2, 3])
    out = sample_diffusion(model, 11, MASK, steps=4, batch_size=2, seed=1, prefix=prefix)
    assert model.training  # train/eval mode is restored
    assert len(model.inputs) == 4  # 8 masked positions, 2 revealed per pass, no cache
    assert torch.equal(out[:, :3], prefix.expand(2, 3))  # the prefix is never resampled
    first = model.inputs[0]
    assert torch.equal(first[:, :3], prefix.expand(2, 3)) and (first[:, 3:] == MASK).all()
    revealed = [(x != MASK).sum(dim=1) for x in model.inputs]
    assert [int(r[0]) for r in revealed] == [3, 5, 7, 9]  # 2 more each pass
    for before, after in zip(model.inputs, model.inputs[1:], strict=False):
        keep = before != MASK
        assert torch.equal(before[keep], after[keep])  # revealed tokens stay fixed
    assert (out != MASK).all()


def test_sampler_validates_arguments() -> None:
    model = Table()
    with pytest.raises(ValueError, match="steps"):
        sample_diffusion(model, 8, MASK, steps=0)
    with pytest.raises(ValueError, match="length"):
        sample_diffusion(model, 25, MASK, steps=2)  # context_length of the stub is 24
    with pytest.raises(ValueError, match="prefix"):
        sample_diffusion(model, 4, MASK, steps=2, prefix=torch.tensor([MASK]))
    full = sample_diffusion(model, 3, MASK, steps=2, prefix=torch.tensor([0, 1, 2]))
    assert full.tolist() == [[0, 1, 2]]  # nothing to reveal


# The tests below use the real LLMModel and need LLMConfig.causal from the architecture work.
def real(**kw: object) -> LLMModel:
    base = {"vocab_size": 17, "context_length": 8, "d_model": 32, "num_layers": 1, "num_heads": 2}
    torch.manual_seed(0)
    return LLMModel(LLMConfig(**{**base, "causal": False, **kw}))  # type: ignore[arg-type]


def test_real_model_sees_the_future_and_backpropagates_through_masked_loss() -> None:
    model = real().eval()
    ids = torch.randint(0, 16, (1, 8))
    other = ids.clone()
    other[0, -1] = (ids[0, -1] + 1) % 16
    assert not torch.allclose(model(ids)[0][0, 0], model(other)[0][0, 0])  # bidirectional
    model.train()
    loss = masked_loss(model, ids.repeat(4, 1), 16, generator=torch.Generator().manual_seed(0))
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None for p in model.parameters())
    out = sample_diffusion(model, 8, 16, steps=4, batch_size=2, seed=0)
    assert out.shape == (2, 8) and (out < 16).all()


def test_train_diffusion_learns_saves_and_loads_a_bidirectional_checkpoint(tmp_path: Path) -> None:
    ids = list(range(8)) * 20
    loader = create_dataloader(ids, 8, batch_size=4, shuffle=False)
    model = real()
    before = [p.detach().clone() for p in model.parameters()]
    res = train_diffusion(
        model, loader, 16, val_loader=loader, max_steps=60, warmup_steps=5, learning_rate=3e-3,
        eval_interval=20, eval_batches=4, checkpoint_dir=tmp_path, device=CPU, seed=0,
    )  # fmt: skip
    assert [h["step"] for h in res["history"]] == [0.0, 20.0, 40.0, 59.0]
    assert all(math.isfinite(h["train_loss"]) for h in res["history"])
    assert res["final_val_loss"] < 0.9 * res["initial_val_loss"]
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    payload = load_checkpoint(res["checkpoint_path"], real())
    assert payload["objective"] == "masked_diffusion" and payload["mask_id"] == 16
    assert payload["config"]["causal"] is False
    assert load_model(res["checkpoint_path"]).config.causal is False
