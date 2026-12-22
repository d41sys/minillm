"""Synthetic passkey retrieval: a short key hidden in filler text, asked for at the end.

A sequence is `filler, "The pass key is K. Remember it. ", filler, "What is the pass key? The
pass key is K."` with K a random string of digits. The statement sits at a chosen fraction of the
filler (its depth). A model passes when, given the sequence up to the answer, its greedy choice
at every key token is the right token; that equals greedy generation of the key, because each
earlier key token is the right one. Chance is 10^-digits.

The filler is a random span of real token ids (here TinyStories), so the task is retrieval from
natural text, not from a repeating pattern. Segments are encoded separately and concatenated, so
the key tokens never merge with their neighbours and their positions are known exactly.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from minillm.data.bpe import BPETokenizer

_Ids = npt.NDArray[np.integer[Any]]


@dataclass(frozen=True)
class PasskeyExample:
    ids: list[int]  # exactly `length` tokens
    start: int  # the key's tokens in the answer are ids[start:stop]
    stop: int


class PasskeyTask:
    """Builds passkey sequences over a pool of filler token ids."""

    def __init__(self, tokenizer: BPETokenizer, filler: _Ids, digits: int = 4) -> None:
        if digits < 1:
            raise ValueError("digits must be >= 1")
        self.tok, self.filler, self.digits = tokenizer, filler, digits
        self.ask = tokenizer.encode("What is the pass key? The pass key is ")
        self.stop_mark = tokenizer.encode(".")

    def make(self, length: int, depth: float, rng: np.random.Generator) -> PasskeyExample:
        """One example of exactly `length` tokens; `depth` in [0, 1] places the statement."""
        key = "".join(str(d) for d in rng.integers(0, 10, self.digits))
        said = self.tok.encode(f"The pass key is {key}. Remember it. ")
        answer = self.tok.encode(key)
        fixed = len(said) + len(self.ask) + len(answer) + len(self.stop_mark)
        room = length - fixed
        if room < 0:
            raise ValueError(f"length {length} is shorter than the {fixed} tokens of the task")
        head = round(depth * room)
        span = rng.integers(0, len(self.filler) - room)
        filler = self.filler[span : span + room].tolist()
        ids = [*filler[:head], *said, *filler[head:], *self.ask, *answer, *self.stop_mark]
        start = length - len(answer) - len(self.stop_mark)
        return PasskeyExample(ids, start, start + len(answer))


class PasskeyMixLoader:
    """Endless (x, y) batches of language-model windows in which a fraction are passkey sequences.

    `x = ids[:-1]`, `y = ids[1:]` of `context + 1` tokens, like `SlidingWindowDataset`. Window
    offsets, passkeys and depths come from one generator seeded with `seed`; the loader is one
    endless stream, and iterating it again continues that stream.
    """

    def __init__(
        self,
        train_ids: _Ids,
        task: PasskeyTask,
        context: int,
        batch_size: int,
        fraction: float,
        seed: int,
    ) -> None:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        self.ids, self.task, self.context = train_ids, task, context
        self.batch_size, self.fraction = batch_size, fraction
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            rows = []
            for _ in range(self.batch_size):
                if self.rng.random() < self.fraction:
                    row = self.task.make(self.context + 1, float(self.rng.random()), self.rng).ids
                else:
                    start = int(self.rng.integers(0, len(self.ids) - self.context - 1))
                    row = self.ids[start : start + self.context + 1].tolist()
                rows.append(row)
            batch = torch.tensor(rows, dtype=torch.long)
            yield batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


@torch.no_grad()
def passkey_accuracy(
    model: nn.Module,
    task: PasskeyTask,
    length: int,
    n: int,
    seed: int,
    device: torch.device,
    batch_size: int = 16,
    depths: Sequence[float] = (0.1, 0.5, 0.9),
) -> float:
    """Share of `n` passkey sequences of `length` tokens whose key the model retrieves exactly.

    Depths cycle through `depths`; the model must accept sequences of `length` tokens. The same
    `seed` gives every model the same sequences. Teacher-forced greedy choice at every key token.
    """
    rng = np.random.default_rng(seed)
    examples = [task.make(length, depths[i % len(depths)], rng) for i in range(n)]
    was_training = model.training
    model.eval()
    hits = 0
    try:
        for i in range(0, n, batch_size):
            chunk = examples[i : i + batch_size]
            x = torch.tensor([e.ids[:-1] for e in chunk], device=device)
            logits, _ = model(x)
            for row, e in zip(logits, chunk, strict=True):
                guess = row[e.start - 1 : e.stop - 1].argmax(dim=-1).tolist()
                hits += guess == e.ids[e.start : e.stop]
    finally:
        model.train(was_training)
    return hits / n
