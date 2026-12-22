"""DDP on CPU (gloo, two processes) against one process, plus the sharded loader.

The workers are this file run as a script: `python test_minigpt_distributed.py RANK FILE OUT`.
They rendezvous through a file in `tmp_path` (no port, no MASTER_* variables), run a few tiny
trainings, and rank 0 writes what the tests compare. Every wait has a timeout.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist

from minillm.data.dataset import (
    MixedLoader,
    ShardSampler,
    SlidingWindowDataset,
    create_dataloader,
    shard_sampler,
)
from minillm.models.model import LLMConfig, LLMModel
from minillm.train.distributed import gather_objects
from minillm.train.train import _BatchStream, train

CPU = torch.device("cpu")
WORLD = 2
TIMEOUT = 240
IDS = torch.randint(0, 50, (8 * 8 + 1,), generator=torch.Generator().manual_seed(0)).tolist()
DIST_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE")


def _cfg(**kw: Any) -> LLMConfig:
    return LLMConfig(vocab_size=50, context_length=8, d_model=16, num_layers=1, num_heads=2, **kw)


def run_train(
    root: Path,
    cfg: LLMConfig,
    batch: int,
    accum: int,
    *,
    rank: int = 0,
    world: int = 1,
    optim: str = "adamw",
    init_seed: int = 0,
    max_steps: int = 3,
    **kw: Any,
) -> tuple[dict[str, Any], LLMModel]:
    """3 steps of global batch 4 (2 steps per epoch of 8 windows, so an epoch boundary is hit)."""
    torch.manual_seed(init_seed)
    model = LLMModel(cfg)
    loader = create_dataloader(IDS, 8, batch_size=batch, seed=5, rank=rank, world_size=world)
    res = train(
        model, loader, None, max_steps=max_steps, warmup_steps=1, learning_rate=1e-3,
        eval_interval=1, grad_accum_steps=accum, checkpoint_dir=root, device=CPU, optim=optim,
        **kw,
    )  # fmt: skip
    return res, model


def _params(model: LLMModel) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _worker(rank: int, init_file: str, out_dir: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=60),
    )
    try:
        out: dict[str, Any] = {}
        root = out_dir / "runs"
        for name, batch, accum in (("b2a1", 2, 1), ("b1a2", 1, 2)):
            res, model = run_train(root / name, _cfg(), batch, accum, rank=rank, world=WORLD)
            out[name] = {
                "params": _params(model),
                "losses": [row["train_loss"] for row in res["history"]],
                "tokens": res["tokens"],
                "world_size": res["world_size"],
            }
            replicas = gather_objects(_params(model))
            out[name]["replicas_equal"] = _same(replicas[0], replicas[1])
        if rank == 0:
            rng = torch.load(root / "b2a1" / "last.pt", weights_only=True)["train_state"]["rng"]
            out["rng_ranks"] = len(rng)
            out["rng_distinct"] = not torch.equal(rng[0]["torch"], rng[1]["torch"])

        # Dropout on and Muon: interrupted + resumed under DDP must equal uninterrupted, exactly.
        drop, kw = _cfg(dropout=0.1), {"optim": "muon", "max_steps": 4, "rank": rank, "world": 2}
        _, full = run_train(root / "full", drop, 2, 1, **kw)
        part, _ = run_train(root / "part", drop, 2, 1, stop_after=2, **kw)
        done, resumed = run_train(
            root / "part", drop, 2, 1, resume=part["last_checkpoint_path"], init_seed=99, **kw
        )
        out["resume_equal"] = _same(_params(full), _params(resumed))
        out["resume_steps"] = done["steps_run"]

        # A loader that is not sharded would feed every rank the same data: must be refused.
        try:
            train(
                LLMModel(_cfg()), MixedLoader(IDS, IDS, 8, 4, 0.5), None, max_steps=1,
                checkpoint_dir=root / "mixed", device=CPU,
            )  # fmt: skip
        except ValueError as err:
            out["mixed_error"] = str(err)
        else:
            raise AssertionError("MixedLoader was accepted under DDP")

        # MoE experts without tokens and an MTP head: unused parameters must not hang the reducer,
        # and the per-rank route_bias must end identical.
        moe = _cfg(n_experts=4, moe_top_k=1, mtp_depth=1)
        res, model = run_train(root / "moe", moe, 1, 2, rank=rank, world=WORLD, max_steps=2)
        replicas = gather_objects(_params(model))
        out["moe_replicas_equal"] = _same(replicas[0], replicas[1])
        out["moe_route_bias_moved"] = any(
            bool(v.abs().sum() > 0) for k, v in replicas[0].items() if k.endswith("route_bias")
        )

        if rank == 0:
            torch.save(out, out_dir / "result.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _launch(tmp: Path) -> dict[str, Any]:
    out = tmp / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in DIST_ENV}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    cmd = [sys.executable, str(Path(__file__).resolve())]
    procs = [
        subprocess.Popen(
            [*cmd, str(r), str(tmp / "rendezvous"), str(out)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for r in range(WORLD)
    ]
    logs: list[str] = []
    try:
        for p in procs:
            logs.append(p.communicate(timeout=TIMEOUT)[0])
    except subprocess.TimeoutExpired:
        for p in procs:
            p.kill()
        logs = [p.communicate()[0] for p in procs]
        pytest.fail(f"DDP workers hung for {TIMEOUT}s:\n" + "\n".join(logs))
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    for rank, (p, log) in enumerate(zip(procs, logs, strict=True)):
        assert p.returncode == 0, f"rank {rank} failed:\n{log}"
    result: dict[str, Any] = torch.load(out / "result.pt", weights_only=True)
    return result


@pytest.fixture(scope="module")
def ddp(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _launch(tmp_path_factory.mktemp("ddp"))


@pytest.mark.parametrize(("name", "batch", "accum"), [("b2a1", 4, 1), ("b1a2", 2, 2)])
def test_two_processes_match_one_process_at_equal_global_batch(
    ddp: dict[str, Any], tmp_path: Path, name: str, batch: int, accum: int
) -> None:
    res, model = run_train(tmp_path, _cfg(), batch, accum)  # 1 process, global batch 4
    got = ddp[name]
    for key, w in model.state_dict().items():
        assert torch.allclose(got["params"][key], w, atol=1e-5), key
    assert got["losses"] == pytest.approx([r["train_loss"] for r in res["history"]], abs=1e-5)
    assert got["world_size"] == WORLD
    assert got["tokens"] == res["tokens"] == 3 * 4 * 8  # tokens count every rank
    assert got["replicas_equal"]


def test_ranks_keep_distinct_rng_streams_in_the_checkpoint(ddp: dict[str, Any]) -> None:
    assert ddp["rng_ranks"] == WORLD and ddp["rng_distinct"]


def test_ddp_resume_with_dropout_and_muon_is_exact(ddp: dict[str, Any]) -> None:
    assert ddp["resume_equal"] and ddp["resume_steps"] == 2


def test_unsharded_loaders_are_refused_under_ddp(ddp: dict[str, Any]) -> None:
    assert "sharded" in ddp["mixed_error"] and "MixedLoader" in ddp["mixed_error"]


def test_unused_moe_and_mtp_parameters_train_without_hanging(ddp: dict[str, Any]) -> None:
    assert ddp["moe_replicas_equal"] and ddp["moe_route_bias_moved"]


def _epoch_windows(rank: int, world: int, seed: int, epochs: int) -> list[list[tuple[int, ...]]]:
    loader = create_dataloader(IDS, 8, batch_size=1, seed=seed, rank=rank, world_size=world)
    stream = _BatchStream(loader)
    per_epoch = len(loader)
    return [[tuple(stream.next()[0][0].tolist()) for _ in range(per_epoch)] for _ in range(epochs)]


def test_every_epoch_reshuffles_and_ranks_never_overlap() -> None:
    r0 = _epoch_windows(0, 2, seed=3, epochs=3)
    r1 = _epoch_windows(1, 2, seed=3, epochs=3)
    assert r0[0] != r0[1] != r0[2]  # a fresh order each epoch, not the same shard replayed
    for epoch in range(3):
        assert len(r0[epoch]) == len(r1[epoch]) == 4
        assert not set(r0[epoch]) & set(r1[epoch])
        assert len(set(r0[epoch]) | set(r1[epoch])) == 8  # together they cover every window
    again = _epoch_windows(0, 2, seed=3, epochs=3)
    assert again == r0  # the order is a pure function of (seed, epoch)


def test_sampler_pads_or_drops_the_uneven_tail_equally_on_every_rank() -> None:
    dropped = [list(ShardSampler(5, shuffle=False, rank=r, world_size=2)) for r in range(2)]
    assert dropped == [[0, 2], [1, 3]]
    padded = [
        list(ShardSampler(5, shuffle=False, rank=r, world_size=2, pad=True)) for r in range(2)
    ]
    assert padded == [[0, 2, 4], [1, 3, 0]]
    with pytest.raises(ValueError, match="rank"):
        ShardSampler(5, rank=2, world_size=2)


def test_seek_resumes_mid_epoch_and_defaults_stay_unchanged() -> None:
    sampler = ShardSampler(8, shuffle=True, seed=4)
    full = list(sampler)
    sampler.seek(0, 3)
    assert list(sampler) == full[3:]
    assert list(sampler) == full  # the skip applies to one iteration only
    plain = create_dataloader(IDS, 8, batch_size=2, shuffle=False)
    expected = [IDS[i : i + 8 * 2 : 8] for i in range(0, 64, 16)]
    assert [x[:, 0].tolist() for x, _ in plain] == expected
    assert shard_sampler(create_dataloader(IDS, 8, batch_size=2)) is None  # legacy shuffle


def test_dataset_fingerprint_changes_with_tokens_and_stride() -> None:
    base = SlidingWindowDataset(IDS, 8).fingerprint()
    assert base == SlidingWindowDataset(IDS, 8).fingerprint()
    assert base != SlidingWindowDataset([*IDS[:-1], (IDS[-1] + 1) % 50], 8).fingerprint()
    assert base != SlidingWindowDataset(IDS, 8, stride=4).fingerprint()


if __name__ == "__main__":
    _worker(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
