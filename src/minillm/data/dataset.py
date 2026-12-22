"""Dataset utilities and sliding-window token chunking for language modeling."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from minillm.data.bpe import BPETokenizer


class SlidingWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window dataset for next-token prediction.

    Extracts overlapping or non-overlapping windows of length `context_length`
    from a 1D sequence of token IDs.
    Each item is a tuple `(x, y)` where:
    - `x` is the input token sequence of length `context_length`
    - `y` is the target token sequence of length `context_length`, shifted by 1.
    """

    def __init__(
        self,
        ids: Sequence[int] | torch.Tensor | npt.NDArray[np.integer[Any]],
        context_length: int,
        stride: int | None = None,
    ) -> None:
        if isinstance(ids, torch.Tensor):
            self.ids = ids.to(dtype=torch.long).cpu()
        else:
            self.ids = torch.tensor(ids, dtype=torch.long)

        if context_length < 1:
            raise ValueError(f"context_length must be positive, got {context_length}")
        self.context_length = context_length
        self.stride = stride if stride is not None and stride > 0 else context_length
        self._fingerprint: str | None = None

        if len(self.ids) <= self.context_length:
            self.num_samples = 0
        else:
            # We need context_length + 1 tokens to construct input x and target y
            total_tokens = len(self.ids)
            self.num_samples = max(0, (total_tokens - self.context_length - 1) // self.stride + 1)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.num_samples}")
        start = idx * self.stride
        x = self.ids[start : start + self.context_length]
        y = self.ids[start + 1 : start + self.context_length + 1]
        return x, y

    def fingerprint(self) -> str:
        """SHA256 of the token ids, context length and stride, so a resume can tell that the
        training data changed even when its size did not. Hashed once, in bounded chunks."""
        if self._fingerprint is None:
            digest = hashlib.sha256(f"{self.context_length}:{self.stride}:".encode())
            flat = self.ids.contiguous().numpy()
            for i in range(0, len(flat), 1 << 22):
                digest.update(flat[i : i + (1 << 22)].data)
            self._fingerprint = digest.hexdigest()
        return self._fingerprint


def split_val_test(ids: Sequence[int]) -> tuple[list[int], list[int]]:
    """Deterministically cut validation tokens into contiguous val (first half) and test halves."""
    half = len(ids) // 2
    return list(ids[:half]), list(ids[half:])


class ShardSampler(Sampler[int]):
    """One rank's window indices of each epoch, a pure function of `(seed, epoch)`.

    Every rank derives the same permutation (`randperm` seeded `seed + epoch`, like
    `DistributedSampler`) and takes every `world_size`-th index from its own offset, so ranks get
    disjoint windows and the union of one global batch does not depend on the number of ranks.
    Without `pad` the tail that does not divide evenly is dropped; with it a few indices repeat.
    Either way every rank yields the same count, which DDP needs to avoid a hang.
    `seek` positions the next iteration (epoch, windows already consumed) for resuming.
    """

    def __init__(
        self,
        num_samples: int,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        pad: bool = False,
    ) -> None:
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"need 0 <= rank < world_size, got rank={rank} world={world_size}")
        self.num_samples, self.shuffle, self.seed = num_samples, shuffle, seed
        self.rank, self.world_size, self.pad = rank, world_size, pad
        self.per_rank = -(-num_samples // world_size) if pad else num_samples // world_size
        self.epoch = 0
        self._skip = 0

    def seek(self, epoch: int, skip: int = 0) -> None:
        """The next iteration is epoch `epoch`, with this rank's first `skip` windows skipped."""
        self.epoch, self._skip = epoch, skip

    def __len__(self) -> int:
        return self.per_rank

    def __iter__(self) -> Iterator[int]:
        n = self.num_samples
        if self.shuffle:
            gen = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(n, generator=gen).tolist()
        else:
            order = list(range(n))
        total = self.per_rank * self.world_size
        if total > n:  # pad by repeating from the front (cycled if world_size > n)
            order = (order * -(-total // max(1, n)))[:total]
        start, self._skip = self._skip, 0
        yield from order[self.rank : total : self.world_size][start:]


def shard_sampler(loader: object) -> ShardSampler | None:
    """The loader's `ShardSampler` (the only kind whose position can be saved), if it has one."""
    sampler = getattr(loader, "sampler", None)
    return sampler if isinstance(sampler, ShardSampler) else None


def create_dataloader(
    ids: Sequence[int] | torch.Tensor | npt.NDArray[np.integer[Any]],
    context_length: int,
    batch_size: int = 4,
    stride: int | None = None,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    *,
    seed: int | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a DataLoader over a SlidingWindowDataset.

    `batch_size` is per rank. Without `seed` and with one rank, shuffling draws from the global
    torch RNG as before (its position cannot be resumed). Otherwise order comes from a
    `ShardSampler`: deterministic per `(seed, epoch)`, sharded over `world_size` ranks (a missing
    seed means 0 so ranks agree), and seekable, which `train(resume=...)` needs.
    """
    dataset = SlidingWindowDataset(ids, context_length=context_length, stride=stride)
    if seed is None and world_size == 1 and shuffle:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last and len(dataset) >= batch_size,
            num_workers=num_workers,
        )
    sampler = ShardSampler(
        len(dataset), shuffle, 0 if seed is None else seed, rank, world_size, pad=not drop_last
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=drop_last and len(sampler) >= batch_size,
        num_workers=num_workers,
    )


class RandomWindowLoader:
    """Fast random-offset batch loader: O(1) startup with vectorized slicing (no randperm).

    Draws `batch_size` uniform offsets in `[0, len(ids) - context_length)` per yielded batch,
    keeping `ids` in compact integer storage on CPU and casting only each batch to int64.
    """

    def __init__(
        self,
        ids: Sequence[int] | torch.Tensor,
        context_length: int,
        batch_size: int,
        pin_memory: bool = False,
    ) -> None:
        if context_length < 1:
            raise ValueError(f"context_length must be positive, got {context_length}")
        if isinstance(ids, torch.Tensor):
            self.ids = ids.cpu()
        else:
            self.ids = torch.tensor(ids, dtype=torch.long)
        self.context_length = context_length
        self.batch_size = batch_size
        self.pin_memory = pin_memory
        self.max_start = len(self.ids) - context_length
        if self.max_start <= 0:
            raise ValueError(
                f"need more than context_length ({context_length}) tokens, got {len(self.ids)}"
            )
        self._offsets = torch.arange(context_length, dtype=torch.long)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            starts = torch.randint(0, self.max_start, (self.batch_size,))
            idx = starts[:, None] + self._offsets
            x = self.ids[idx].to(dtype=torch.long)
            y = self.ids[idx + 1].to(dtype=torch.long)
            if self.pin_memory:
                x = x.pin_memory()
                y = y.pin_memory()
            yield x, y


class MixedLoader:
    """Training batches with `round(frac * batch_size)` windows from `replay_ids`, the rest from
    `ids`. One pass over `ids` is one epoch (or infinite when `stride == 1`).

    shortcut: an epoch ends when the shorter source runs out, so `replay_ids` should be the larger
    corpus; upgrade if replay is ever smaller than the domain data.
    """

    def __init__(
        self,
        ids: Sequence[int] | torch.Tensor,
        replay_ids: Sequence[int] | torch.Tensor,
        context_length: int,
        batch_size: int,
        frac: float,
        stride: int | None = None,
        pin_memory: bool = False,
    ) -> None:
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"replay fraction must be in [0, 1], got {frac}")
        n_replay = round(frac * batch_size)
        self.loaders: list[Any] = [
            (
                RandomWindowLoader(src, context_length, n, pin_memory=pin_memory)
                if stride == 1
                else create_dataloader(src, context_length, n, stride=stride)
            )
            for src, n in ((ids, batch_size - n_replay), (replay_ids, n_replay))
            if n > 0
        ]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for parts in zip(*self.loaders, strict=False):
            yield torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts])


def hf_rows(
    dataset: str, config: str, split: str, n: int, pause: float = 0.5
) -> Iterator[dict[str, Any]]:
    """The first `n` rows of a Hugging Face dataset split (fewer if it ends), 100 per request,
    from the datasets-server JSON API. The server rate-limits (HTTP 429): wait `pause` seconds
    between requests and back off 15-120 s on errors; raises after 6 failed attempts."""
    for offset in range(0, n, 100):
        query = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": min(100, n - offset),
            }
        )
        for attempt in range(6):
            try:
                req = urllib.request.Request(
                    f"https://datasets-server.huggingface.co/rows?{query}",
                    headers={"User-Agent": "minillm"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    rows = json.loads(resp.read())["rows"]
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(min(120, 15 * 2**attempt))
        time.sleep(pause)
        yield from (r["row"] for r in rows)
        if len(rows) < min(100, n - offset):
            return


_worker_tokenizer: BPETokenizer | None = None


def _init_worker(tokenizer: BPETokenizer) -> None:
    global _worker_tokenizer
    _worker_tokenizer = tokenizer


def _encode_piece(piece: str) -> npt.NDArray[np.uint16]:
    assert _worker_tokenizer is not None
    return np.asarray(_worker_tokenizer.encode(piece, allow_special=True), dtype=np.uint16)


def tokenize_cached(
    tokenizer: BPETokenizer,
    text_path: Path,
    cache_path: Path,
    workers: int = 4,
    piece_chars: int = 4_000_000,
) -> npt.NDArray[np.uint16]:
    """Token IDs (uint16) of a text file of `<|endoftext|>`-ended documents, cached as .npy.

    The pure-Python encoder is slow, so ~`piece_chars` pieces cut at document ends are encoded
    in `workers` processes; the result equals `tokenizer.encode(text, allow_special=True)`.
    The cache is keyed by file name only: delete it when the tokenizer changes.
    """
    if cache_path.exists():
        cached: npt.NDArray[np.uint16] = np.load(cache_path)
        return cached
    if tokenizer.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("uint16 token cache needs vocab_size <= 65536")
    eot = "<|endoftext|>"
    docs = text_path.read_text(encoding="utf-8").split(eot)
    if docs[-1] == "":
        docs.pop()
    pieces: list[str] = []
    group: list[str] = []
    size = 0
    for doc in docs:
        group.append(doc)
        size += len(doc)
        if size >= piece_chars:
            pieces.append(eot.join(group) + eot)
            group, size = [], 0
    if group:
        pieces.append(eot.join(group) + eot)
    with multiprocessing.Pool(workers, _init_worker, (tokenizer,)) as pool:
        ids: npt.NDArray[np.uint16] = np.concatenate(pool.map(_encode_piece, pieces, chunksize=1))
    tmp = cache_path.with_suffix(".tmp.npy")
    np.save(tmp, ids)
    tmp.replace(cache_path)
    return ids
