"""Issue #72: BitNet b1.58 ternary weights against full precision at equal parameters and at
equal bits of weight storage. See bitnet.md.

    PYTHONPATH=src python docs/recipes/bitnet.py [--seeds 0 1 2 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from arch_exp import contrast, load_corpus, paired_values, read_ledger, run_study
from minigpt.model import GPTModel
from minigpt.quantization import quant_stats

STEPS = 2000
BASE = {"d_model": 384, "num_layers": 6, "num_heads": 6}
ARMS: dict[str, dict[str, Any]] = {
    "fp": {"flags": {}, "dims": BASE},
    "ternary": {"flags": {"weight_quant": "ternary", "activation_bits": 8}, "dims": BASE},
    # width chosen so that 32 bits x parameters is within 5% of the ternary model's size in bits
    "fp_small": {"flags": {}, "dims": {"d_model": 104, "num_layers": 6, "num_heads": 2}},
}


def storage(model: GPTModel, split: str) -> dict[str, Any]:
    """Size in bits by the repo's convention (ternary weights log2 3 bits, everything else 32) and
    the share of quantised weights that are exactly zero."""
    stats = quant_stats(model)
    return {"bits": stats["bits"], "zero_fraction": stats["zero_fraction"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/bitnet.jsonl")
    parser.add_argument("--work", default="runs/bitnet")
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
        post=storage,
    )
    summary: dict[str, Any] = {"learning_rates": chosen}
    summary["contrasts"] = {
        "ternary vs fp (equal parameters)": contrast(ledger, chosen, "ternary", "fp"),
        "ternary vs fp_small (equal bits)": contrast(ledger, chosen, "ternary", "fp_small"),
        "fp_small vs fp": contrast(ledger, chosen, "fp_small", "fp"),
    }
    rows = [r for r in read_ledger(ledger) if r["split"] == "test" and r["status"] == "keep"]
    summary["measurements"] = {
        a: {
            "params": next(r["params"] for r in rows if r["arm"] == a),
            "bits": paired_values(ledger, a, chosen[a], "bits"),
            "zero_fraction": paired_values(ledger, a, chosen[a], "zero_fraction"),
            "tokens_per_second": paired_values(ledger, a, chosen[a], "tokens_per_second"),
        }
        for a in ARMS
    }
    print(json.dumps(summary, indent=1))
    Path(args.ledger).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
