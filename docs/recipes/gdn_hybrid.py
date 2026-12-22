"""Issue #69: gated-delta / attention 3:1 hybrid against attention only. See gdn-hybrid.md.

PYTHONPATH=src python docs/recipes/gdn_hybrid.py [--seeds 0 1 2 3]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import arch_exp
from arch_exp import (
    Corpus,
    contrast,
    load_corpus,
    paired_values,
    run_study,
)
from minigpt.model import GPTModel
from minigpt.passkey import PasskeyMixLoader, PasskeyTask, passkey_accuracy
from minigpt.train import get_device

# The gated-delta scan is a Python loop over time steps, so cost grows with the context length and
# not with the batch: train on 64-token windows, 64 per step, and test recall at 64 and 256 tokens.
CONTEXT, BATCH = 64, 64
arch_exp.CONTEXT, arch_exp.BATCH = CONTEXT, BATCH
STEPS = 1500
LONG = 4 * CONTEXT
PASSKEY_FRACTION = 0.5  # share of training windows that are passkey sequences
PASSKEY_N = 200
PASSKEY_SEED = 777
DIMS = {"d_model": 384, "num_layers": 4, "num_heads": 6}
ARMS: dict[str, dict[str, Any]] = {
    "attention": {"flags": {}, "dims": DIMS},
    "gdn_hybrid": {"flags": {"attn_type": "gdn"}, "dims": DIMS | {"d_ff": 928}},
}


def make_post(corpus: Corpus) -> Any:
    """Passkey accuracy of the final-step model at the training length and at four times it."""

    def post(model: GPTModel, split: str) -> dict[str, Any]:
        filler = corpus.val_ids if split == "val" else corpus.test_ids
        task = PasskeyTask(corpus.tokenizer, filler)
        device = get_device()
        out: dict[str, Any] = {}
        long = GPTModel(replace(model.config, context_length=LONG)).to(device)
        long.load_state_dict(model.state_dict())  # RoPE and masks are rebuilt, not stored
        for name, net, length in (("passkey_train", model, CONTEXT), ("passkey_4x", long, LONG)):
            out[name] = passkey_accuracy(net, task, length, PASSKEY_N, PASSKEY_SEED, device)
        return out

    return post


def make_loader(corpus: Corpus) -> Any:
    """A fresh passkey-mixed training stream for every run, seeded by the run's seed."""
    task = PasskeyTask(corpus.tokenizer, corpus.train_ids)

    def loader(seed: int) -> PasskeyMixLoader:
        return PasskeyMixLoader(corpus.train_ids, task, CONTEXT, BATCH, PASSKEY_FRACTION, seed)

    return loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/gdn-hybrid.jsonl")
    parser.add_argument("--work", default="runs/gdn-hybrid")
    args = parser.parse_args()
    ledger = Path(args.ledger)
    corpus = load_corpus()
    chosen = run_study(
        corpus,
        ARMS,
        seeds=args.seeds,
        ledger=ledger,
        work=Path(args.work),
        steps=STEPS,
        post=make_post(corpus),
        train_loader=make_loader(corpus),
    )
    summary: dict[str, Any] = {"learning_rates": chosen, "contrasts": {}}
    for metric in ("bpb", "passkey_train", "passkey_4x"):
        high = metric != "bpb"
        summary["contrasts"][metric] = contrast(
            ledger, chosen, "gdn_hybrid", "attention", metric, high, 0.05 if high else 0.0
        )
    summary["measurements"] = {
        a: {
            k: paired_values(ledger, a, chosen[a], k)
            for k in ("params", "tokens_per_second", "cuda_peak_bytes")
        }
        for a in ARMS
    }
    print(json.dumps(summary, indent=1))
    ledger.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
