"""Issue #70: dense against mixture-of-experts at equal active and at equal total parameters.

PYTHONPATH=src python docs/recipes/moe_dense.py [--seeds 0 1 2 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from arch_exp import contrast, load_corpus, paired_values, read_ledger, run_study
from minigpt.model import GPTModel, MoEFeedForward

STEPS = 2000
BASE = {"d_model": 384, "num_layers": 6, "num_heads": 6}
MOE = {"n_experts": 8, "n_shared_experts": 1, "moe_top_k": 2, "moe_d_ff": 336}
ARMS: dict[str, dict[str, Any]] = {
    "dense_active": {"flags": {}, "dims": BASE},  # d_ff 1024: active parameters of the MoE
    "moe": {"flags": MOE, "dims": BASE},
    "dense_total": {"flags": {}, "dims": BASE | {"d_ff": 3008}},  # total parameters of the MoE
}


def balance(model: GPTModel, split: str) -> dict[str, Any]:
    """Expert load in the last training step: per layer, busiest expert over the mean load and
    the number of experts that got under a tenth of the mean."""
    layers = [b.mlp.last_load for b in model.blocks if isinstance(b.mlp, MoEFeedForward)]
    if not layers:
        return {}
    return {
        "moe_max_over_mean": [float(x.max() / x.mean()) for x in layers],
        "moe_starved": [int((x < 0.1 * x.mean()).sum()) for x in layers],
        "moe_load": [x.tolist() for x in layers],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/moe-dense.jsonl")
    parser.add_argument("--work", default="runs/moe-dense")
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
        post=balance,
    )
    summary: dict[str, Any] = {"learning_rates": chosen}
    summary["contrasts"] = {
        "moe vs dense_active (equal active)": contrast(ledger, chosen, "moe", "dense_active"),
        "moe vs dense_total (equal total)": contrast(ledger, chosen, "moe", "dense_total"),
    }
    rows = [r for r in read_ledger(ledger) if r["split"] == "test" and r["status"] == "keep"]
    summary["measurements"] = {
        a: {
            "params": next(r["params"] for r in rows if r["arm"] == a),
            "active_params": next(r["active_params"] for r in rows if r["arm"] == a),
            "tokens_per_second": paired_values(ledger, a, chosen[a], "tokens_per_second"),
            "cuda_peak_bytes": paired_values(ledger, a, chosen[a], "cuda_peak_bytes"),
            "flops_per_token": next(r["flops_per_token"] for r in rows if r["arm"] == a),
            **(
                {
                    k: paired_values(ledger, a, chosen[a], k)
                    for k in ("moe_max_over_mean", "moe_starved")
                }
                if a == "moe"
                else {}
            ),
        }
        for a in ARMS
    }
    print(json.dumps(summary, indent=1))
    Path(args.ledger).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
