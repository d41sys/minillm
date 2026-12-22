"""Thin helpers over `torch.distributed` so that one process (no group) needs no special cases.

Lifecycle under `torchrun`: `init_distributed()` -> `get_device()` -> `train(...)` on every rank ->
`destroy_distributed()`. With a single process nothing is initialised and every helper degrades to
its one-rank meaning (rank 0 of 1, reductions are identity).
"""

from __future__ import annotations

import os
import random
from datetime import timedelta
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist


class DistInfo(NamedTuple):
    rank: int
    world_size: int
    local_rank: int


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main() -> bool:
    return rank() == 0


def init_distributed(backend: str | None = None, timeout_seconds: int = 1800) -> DistInfo:
    """Join the process group `torchrun` describes (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_*).

    One process (WORLD_SIZE unset or 1) initialises nothing. Idempotent. The default backend is
    nccl with CUDA, else gloo; with nccl the process also binds to its LOCAL_RANK GPU.
    """
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if is_distributed():
        return DistInfo(dist.get_rank(), dist.get_world_size(), local)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return DistInfo(0, 1, 0)
    if "RANK" not in os.environ:
        raise ValueError("WORLD_SIZE is set but RANK is not: start the job with torchrun")
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    if backend == "nccl":
        torch.cuda.set_device(local)
    dist.init_process_group(backend, timeout=timedelta(seconds=timeout_seconds))
    return DistInfo(dist.get_rank(), world, local)


def destroy_distributed() -> None:
    if is_distributed():
        dist.destroy_process_group()


def barrier() -> None:
    if not is_distributed():
        return
    if dist.get_backend() == "nccl":
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def all_reduce(t: torch.Tensor, op: str = "mean") -> torch.Tensor:
    """Reduce `t` across ranks in place ("mean", "sum" or "max") and return it."""
    if not is_distributed():
        return t
    dist.all_reduce(t, op=dist.ReduceOp.MAX if op == "max" else dist.ReduceOp.SUM)
    if op == "mean":
        t /= dist.get_world_size()
    return t


def gather_objects(obj: Any) -> list[Any]:
    """`obj` from every rank, ordered by rank (collective: all ranks must call)."""
    if not is_distributed():
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def seed_rank_streams() -> None:
    """Give ranks other than 0 their own Python, NumPy and torch RNG streams.

    Rank r > 0 reseeds to `torch.initial_seed() + r` (the seed the caller set, plus its rank), so
    dropout masks differ between ranks; rank 0 and single-process runs keep their streams.
    """
    r = rank()
    if r == 0:
        return
    seed = (torch.initial_seed() + r) % 2**63
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
