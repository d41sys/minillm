"""Run manifest: what a result needs to be traced back to (code, config, data, machine)."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from minillm.train import distributed

_PACKAGES = ("minillm", "torch", "numpy", "safetensors", "huggingface_hub", "transformers")


def file_sha256(path: str | Path) -> str:
    """SHA256 of a file, read in bounded chunks (the file can be far larger than memory)."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _run(cmd: list[str], cwd: Path | None) -> str | None:
    try:
        done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_state(cwd: str | Path | None = None) -> dict[str, Any]:
    """HEAD commit and whether tracked files have uncommitted changes (None, None outside git)."""
    where = Path(cwd) if cwd is not None else Path(__file__).resolve().parent
    commit = _run(["git", "rev-parse", "HEAD"], where)
    dirty = None
    if commit is not None:
        status = _run(["git", "status", "--porcelain", "--untracked-files=no"], where)
        dirty = None if status is None else bool(status)
    return {"commit": commit, "dirty": dirty}


def hardware() -> dict[str, Any]:
    gpus = [
        {
            "name": torch.cuda.get_device_name(i),
            "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
        }
        for i in range(torch.cuda.device_count())
    ]
    driver = None
    if gpus:
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        out = _run(query, None)
        driver = out.splitlines()[0] if out else None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpus": gpus,
        "cuda_runtime": torch.version.cuda,
        "nvidia_driver": driver,
        "mps": torch.backends.mps.is_available(),
    }


def packages() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def build_manifest(
    config: Mapping[str, Any] | object,
    data_files: Mapping[str, str | Path],
    context: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """A JSON-safe record of one run.

    `config` is a mapping or dataclass of the run's settings; `data_files` maps a name to a file
    whose bytes and SHA256 are recorded (a missing file raises); `context` is any extra detail
    the caller wants kept, e.g. the issue, recipe or parent run. Also records the git commit and
    dirty flag, machine and package versions, command line, seed and world size.
    """
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        settings: Mapping[str, Any] = dataclasses.asdict(config)
    elif isinstance(config, Mapping):
        settings = config
    else:
        settings = vars(config)
    data: dict[str, Any] = {}
    for name, raw in data_files.items():
        path = Path(raw).resolve()
        data[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "command": list(sys.argv),
        "seed": seed,
        "world_size": distributed.world_size(),
        "config": dict(settings),
        "data": data,
        "hardware": hardware(),
        "packages": packages(),
        "context": dict(context) if context is not None else {},
    }
    result: dict[str, Any] = json.loads(json.dumps(manifest, default=str))
    return result


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Write `manifest` as JSON atomically (temporary sibling, then `os.replace`)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(manifest, indent=1, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
