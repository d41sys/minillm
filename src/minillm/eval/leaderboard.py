"""Fixed-text bits per byte and an append-only, commit-addressed experiment ledger."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.data.bpe import BPETokenizer
from minillm.posttrain.sft import sft_collate_fn


def git_commit() -> str:
    """Commit of the installed source checkout, not the caller's working directory."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.no_grad()
def score_text(
    model: nn.Module,
    tokenizer: BPETokenizer,
    text: str,
    context_length: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Score every text token once, including a final partial window, using EOS as initial context.

    Each non-overlapping window has at most `context_length` targets. Its first target is
    conditioned on the previous token (EOS for the first window). The score is conditional on
    this boundary convention; compare identical text, context length and tokenizer settings.
    No vocabulary-size correction or UTF-8 replacement decoding enters the byte denominator.
    """
    if not text or context_length < 1 or batch_size < 1:
        raise ValueError("nonempty text, positive context length and batch size required")
    raw = text.encode("utf-8")
    ids = [tokenizer.eos_token_id, *tokenizer.encode(text)]
    if len(ids) < 2:
        raise ValueError("tokenizer produced no text tokens")
    total_nll = 0.0
    was_training = model.training
    model.eval()
    try:
        starts = range(0, len(ids) - 1, context_length)
        pending: list[tuple[torch.Tensor, torch.Tensor]] = []
        for start in starts:
            window = ids[start : start + context_length + 1]
            pending.append((torch.tensor(window[:-1]), torch.tensor(window[1:])))
            if len(pending) == batch_size or start + context_length >= len(ids) - 1:
                x, y = sft_collate_fn(pending)
                logits, _ = model(x.to(device))
                total_nll += F.cross_entropy(
                    logits.float().transpose(1, 2), y.to(device), reduction="sum"
                ).item()
                pending.clear()
    finally:
        model.train(was_training)
    return {
        "bpb": total_nll / (math.log(2) * len(raw)),
        "nll": total_nll,
        "tokens": len(ids) - 1,
        "bytes": len(raw),
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "context_length": context_length,
        "boundary": "nonoverlapping-eos-first-v1",
    }


def append_record(path: str | Path, record: dict[str, Any]) -> None:
    """Append one complete result. Failed trials have no score, never a fabricated zero.

    The caller must be the single rank-zero writer. A JSONL ledger retains rejected/crashed
    trials and supports multiple metrics or datasets without silently ranking unlike runs.
    """
    status = record.get("status")
    if status not in ("keep", "discard", "crash"):
        raise ValueError("status must be keep, discard or crash")
    if not record.get("arm") or not record.get("commit"):
        raise ValueError("arm and source commit are required")
    if not isinstance(record.get("seed"), int):
        raise ValueError("integer seed is required")
    if status == "crash":
        if record.get("bpb") is not None:
            raise ValueError("crashed trials must have bpb=null")
    else:
        bpb = record.get("bpb")
        if not isinstance(bpb, (int, float)) or not math.isfinite(bpb) or bpb < 0:
            raise ValueError("successful trials require finite nonnegative bpb")
        if not record.get("text_sha256") or not record.get("boundary"):
            raise ValueError("scored text hash and boundary convention are required")
    line = json.dumps(record, allow_nan=False, sort_keys=True) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(line)
