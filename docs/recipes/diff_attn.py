"""Issue #75: differential attention as an exploratory comparator, with an A/A negative control.
See diff-attn.md.

    PYTHONPATH=src python docs/recipes/diff_attn.py [--seeds 0 1 2 3]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from arch_exp import CONTEXT, Corpus, contrast, load_corpus, paired_values, run_study
from minigpt.leaderboard import score_text
from minigpt.model import GPTModel
from minigpt.train import get_device

STEPS = 2000
BASE = {"d_model": 384, "num_layers": 6, "num_heads": 6}
AA_OFFSET = 1000  # the A/A copy runs seeds 1000 + s and searches its rate with seed 1100
ARMS: dict[str, dict[str, Any]] = {
    "baseline": {"flags": {}, "dims": BASE},
    "baseline_aa": {"flags": {}, "dims": BASE, "offset": AA_OFFSET},
    "differential": {"flags": {"attn_type": "differential"}, "dims": BASE},
}
CHECK_WINDOWS, CACHE_PREFILL, CACHE_LEN = 8, 32, 96


def make_post(corpus: Corpus) -> Any:
    """Evaluation-only measurements on the final-step model: a second score of the same text with
    another batch size (repeated evaluation), manual against fused (SDPA) attention in float32
    and under bf16 autocast, and cached against full forward."""

    def post(model: GPTModel, split: str) -> dict[str, Any]:
        device = get_device()
        ids = corpus.test_ids if split == "test" else corpus.val_ids
        x = torch.tensor(ids[: CHECK_WINDOWS * CONTEXT].reshape(CHECK_WINDOWS, CONTEXT)).to(device)
        manual = GPTModel(replace(model.config, use_sdpa=False)).to(device)
        manual.load_state_dict(model.state_dict())
        model.eval()
        manual.eval()
        out: dict[str, Any] = {}
        text = corpus.texts[split]
        again = score_text(model, corpus.tokenizer, text, CONTEXT, 4, device)
        out["bpb_rescored_batch4"] = again["bpb"]
        with torch.no_grad():
            for name, amp in (("fp32", False), ("bf16", True)):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    fused, plain = model(x)[0].float(), manual(x)[0].float()
                out[f"sdpa_vs_manual_{name}_max_logit_diff"] = float((fused - plain).abs().max())
                ce = F.cross_entropy
                tgt = x[:, 1:]
                out[f"sdpa_vs_manual_{name}_nll_diff"] = float(
                    ce(fused[:, :-1].transpose(1, 2), tgt) - ce(plain[:, :-1].transpose(1, 2), tgt)
                )
            full = model(x[:2, :CACHE_LEN])[0]
            cache = model.new_cache()
            parts = [model(x[:2, :CACHE_PREFILL], cache=cache)[0]]
            parts += [
                model(x[:2, i : i + 1], cache=cache)[0] for i in range(CACHE_PREFILL, CACHE_LEN)
            ]
            out["cache_vs_full_max_logit_diff"] = float(
                (torch.cat(parts, dim=1) - full).abs().max()
            )
            out["logit_abs_mean"] = float(full.abs().mean())
        model.train()
        return out

    return post


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/diff-attn.jsonl")
    parser.add_argument("--work", default="runs/diff-attn")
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
    )
    summary: dict[str, Any] = {"learning_rates": chosen}
    summary["contrasts"] = {
        "baseline_aa vs baseline (A/A, negative control)": contrast(
            ledger, chosen, "baseline_aa", "baseline"
        ),
        "differential vs baseline": contrast(ledger, chosen, "differential", "baseline"),
        "differential vs baseline_aa": contrast(ledger, chosen, "differential", "baseline_aa"),
    }
    keys = (
        "params",
        "tokens_per_second",
        "cuda_peak_bytes",
        "bpb_rescored_batch4",
        "sdpa_vs_manual_fp32_max_logit_diff",
        "sdpa_vs_manual_bf16_max_logit_diff",
        "sdpa_vs_manual_fp32_nll_diff",
        "sdpa_vs_manual_bf16_nll_diff",
        "cache_vs_full_max_logit_diff",
        "logit_abs_mean",
    )
    summary["measurements"] = {
        a: {k: paired_values(ledger, a, chosen[a], k) for k in keys} for a in ARMS
    }
    print(json.dumps(summary, indent=1))
    Path(args.ledger).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
