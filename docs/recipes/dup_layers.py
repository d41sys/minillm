"""Unshared deeper model from a checkpoint: copy layers [start, end) in after themselves.

An 8-layer model with `--start 2 --end 6` becomes 12 layers, in the order 0..5, 2..5, 6, 7: the
same sequence of layer executions that `--loop-count 2 --loop-start 2 --loop-end 6` runs, but
with the second pass stored as its own parameters (and no gates). Only a plain dense model
(single stream, no MoE, value embeddings, n-grams or loop) is accepted.

    python docs/recipes/dup_layers.py runs/loop-base/last.pt runs/loop-dup/init.pt --start 2 --end 6
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from minigpt.model import GPTConfig, GPTModel


def duplicate_layers(payload: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """New checkpoint payload whose layer order is [0, end) then [start, end) then [end, L)."""
    cfg = GPTConfig(**payload["config"])
    if not 0 <= start < end <= cfg.num_layers:
        raise ValueError("need 0 <= start < end <= num_layers")
    order = [*range(end), *range(start, end), *range(end, cfg.num_layers)]
    state = payload["model_state_dict"]
    out = {k: v for k, v in state.items() if not k.startswith("blocks.")}
    for new, old in enumerate(order):
        prefix = f"blocks.{old}."
        for k, v in state.items():
            if k.startswith(prefix):
                out[f"blocks.{new}.{k[len(prefix) :]}"] = v.clone()
    new_cfg = replace(cfg, num_layers=len(order))
    GPTModel(new_cfg).load_state_dict(out)  # strict: fails for anything beyond a plain dense model
    return {
        "step": payload.get("step", 0),
        "val_loss": payload.get("val_loss", float("nan")),
        "config": asdict(new_cfg),
        "model_state_dict": out,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    args = p.parse_args()
    payload = torch.load(args.src, map_location="cpu", weights_only=True)
    out = duplicate_layers(payload, args.start, args.end)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    print(f"{args.dst}: {out['config']['num_layers']} layers")


if __name__ == "__main__":
    main()
