"""Atomic checkpoint saving/loading and RNG state capture for exact training resume."""

from __future__ import annotations

import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import Optimizer

from minillm.models.config import LLMConfig
from minillm.models.model import LLMModel


def _atomic_save(payload: Any, path: Path) -> None:
    """`torch.save` to a temporary sibling, fsync, then `os.replace`: a crash leaves the old file
    or the new one, never a truncated one, and a failed save leaves no temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_checkpoint(
    path: str | Path,
    model: LLMModel,
    optimizer: Optimizer | None,
    step: int,
    val_loss: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save training checkpoint (atomically, unwrapping torch.compile wrappers)."""
    raw: LLMModel = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "step": step,
        "val_loss": val_loss,
        "config": asdict(raw.config),
        "model_state_dict": raw.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra is not None:
        payload.update(extra)
    _atomic_save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
    model: LLMModel,
    optimizer: Optimizer | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load training checkpoint into model and optional optimizer."""
    payload: dict[str, Any] = torch.load(
        path, map_location=device or torch.device("cpu"), weights_only=True
    )
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload


def load_model(path: str | Path, device: torch.device | None = None) -> LLMModel:
    """Rebuild a LLMModel from a checkpoint (config + weights) on `device` (default CPU)."""
    device = device or torch.device("cpu")
    payload: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    model = LLMModel(LLMConfig(**payload["config"])).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model


_DTYPES = ("fp32", "bf16", "fp16")
_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
STATE_VERSION = 1
PROFILE_STEPS = 5  # profiler schedule: 1 wait + 1 warmup + 3 recorded optimizer steps


def last_checkpoint_path(checkpoint_dir: str | Path) -> Path:
    """Where `train` keeps the resumable latest state (`ckpt.pt` is the best-val model)."""
    return Path(checkpoint_dir) / "last.pt"


def capture_rng(device: torch.device) -> dict[str, Any]:
    """Python, NumPy, torch (and this device's CUDA) RNG states, loadable with weights_only."""
    version, internal, gauss = random.getstate()
    _, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": [version, list(internal), gauss],
        "numpy": {
            "keys": torch.from_numpy(np.asarray(keys, dtype=np.int64)),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached": float(cached),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    n = state["numpy"]
    keys = n["keys"].numpy().astype(np.uint32)
    np.random.set_state(("MT19937", keys, n["pos"], n["has_gauss"], n["cached"]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
