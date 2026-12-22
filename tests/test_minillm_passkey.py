import numpy as np
import pytest
import torch
import torch.nn as nn

from minillm.data.bpe import BPETokenizer
from minillm.eval.passkey import PasskeyMixLoader, PasskeyTask, passkey_accuracy

CPU = torch.device("cpu")


def make_task(digits: int = 4) -> tuple[BPETokenizer, PasskeyTask, np.ndarray]:
    tok = BPETokenizer()
    tok.initialize()
    filler = np.asarray(tok.encode("once upon a time there was a little cat. " * 40))
    return tok, PasskeyTask(tok, filler, digits), filler


def test_sequence_has_exact_length_and_the_key_twice() -> None:
    tok, task, _ = make_task()
    for depth in (0.0, 0.5, 1.0):
        ex = task.make(300, depth, np.random.default_rng(1))
        assert len(ex.ids) == 300
        key = tok.decode(ex.ids[ex.start : ex.stop])
        assert len(key) == 4 and key.isdigit()
        assert tok.decode(ex.ids).count(f"The pass key is {key}.") == 2
        assert tok.decode(ex.ids).endswith(f"What is the pass key? The pass key is {key}.")
    with pytest.raises(ValueError, match="shorter"):
        task.make(20, 0.5, np.random.default_rng(1))


def test_depth_moves_the_statement() -> None:
    tok, task, _ = make_task()
    early = tok.decode(task.make(300, 0.0, np.random.default_rng(2)).ids)
    late = tok.decode(task.make(300, 1.0, np.random.default_rng(2)).ids)
    assert early.startswith("The pass key is") and not late.startswith("The pass key is")


class Oracle(nn.Module):
    """Returns the true next token for the examples `passkey_accuracy` will build, shifted by
    `shift` (0 = perfect)."""

    def __init__(self, task: PasskeyTask, length: int, n: int, seed: int, shift: int) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        depths = (0.1, 0.5, 0.9)
        self.table = {}
        for i in range(n):
            e = task.make(length, depths[i % 3], rng)
            self.table[tuple(e.ids[:-1])] = e.ids[1:]
        self.shift, self.vocab = shift, 300

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        logits = torch.zeros(*x.shape, self.vocab)
        for b, row in enumerate(x.tolist()):
            target = self.table[tuple(row)]
            logits[b, torch.arange(len(row)), torch.tensor(target) + self.shift] = 1.0
        return logits, None


def test_accuracy_counts_only_exact_keys() -> None:
    _, task, _ = make_task()
    kw = {"length": 120, "n": 7, "seed": 5}
    for shift, expected in ((0, 1.0), (1, 0.0)):
        oracle = Oracle(task, shift=shift, **kw)
        assert passkey_accuracy(oracle, task, device=CPU, batch_size=3, **kw) == expected


def test_mix_loader_fraction_and_shift() -> None:
    tok, task, filler = make_task()
    ids = np.arange(5000)
    all_key = PasskeyMixLoader(filler, task, 128, 4, 1.0, seed=3)
    x, y = next(iter(all_key))
    assert x.shape == y.shape == (4, 128)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert all("What is the pass key?" in tok.decode(row.tolist()) for row in y)
    none = PasskeyMixLoader(ids, task, 128, 4, 0.0, seed=3)
    x, y = next(iter(none))
    assert torch.equal(x + 1, y) and (x[:, 1:] - x[:, :-1] == 1).all()
    again = PasskeyMixLoader(ids, task, 128, 4, 0.0, seed=3)
    assert torch.equal(next(iter(again))[0], x)
    with pytest.raises(ValueError, match="fraction"):
        PasskeyMixLoader(ids, task, 128, 4, 1.5, seed=0)
