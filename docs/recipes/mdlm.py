"""Issue #71: masked diffusion language model against the autoregressive model at equal
parameters, tokens and steps. See mdlm.md.

    PYTHONPATH=src python docs/recipes/mdlm.py [--seeds 0 1 2 3]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from arch_exp import (
    BATCH,
    CONTEXT,
    SCORE_BATCH,
    Corpus,
    contrast,
    finite_or_none,
    load_corpus,
    make_config,
    paired_values,
    run_arm,
    run_key,
    tune_lr,
)
from minigpt.cli import seed_everything
from minigpt.data import create_dataloader
from minigpt.diffusion import sample_diffusion, score_text_bound, train_diffusion
from minigpt.leaderboard import append_record, git_commit
from minigpt.model import GPTModel, count_parameters
from minigpt.train import get_device

STEPS = 2000
DRAWS = 16  # masking rates per window of the bound
DIMS = {"d_model": 384, "num_layers": 6, "num_heads": 6}
SAMPLE_STEPS = (8, 32, 128)
SAMPLE_N, SAMPLE_LEN = 64, 128
ARMS: dict[str, dict[str, Any]] = {
    "ar": {"flags": {}, "dims": DIMS},
    "mdlm": {"flags": {"causal": False}, "dims": DIMS},
}


def mask_id(corpus: Corpus) -> int:
    return corpus.tokenizer.vocab_size  # one extra embedding row, in both arms


def with_mask_row(corpus: Corpus, spec: dict[str, Any]) -> dict[str, Any]:
    return spec | {"dims": spec["dims"] | {"vocab_size": mask_id(corpus) + 1}}


def run_mdlm(
    corpus: Corpus,
    *,
    arm: str,
    flags: dict[str, Any],
    dims: dict[str, int],
    lr: float,
    seed: int,
    steps: int,
    split: str,
    ledger: Path,
    work: Path,
    keep_model: bool = False,
    **_: Any,
) -> tuple[dict[str, Any], GPTModel | None]:
    """Train with the masked-diffusion loss, score the final-step model's NELBO bound."""
    device = get_device()
    seed_everything(seed)
    model = GPTModel(make_config(corpus, dims, flags))
    loader = create_dataloader(corpus.train_ids, CONTEXT, BATCH, stride=1, shuffle=True, seed=seed)
    val = create_dataloader(corpus.val_ids, CONTEXT, BATCH, shuffle=False, drop_last=False)
    key = run_key(arm, lr, seed, split)
    ckpt = work / key.replace("|", "_").replace("=", "")
    t0 = time.perf_counter()
    res = train_diffusion(
        model,
        loader,
        mask_id(corpus),
        val,
        max_steps=steps,
        warmup_steps=max(1, steps // 20),
        learning_rate=lr,
        eval_interval=max(1, steps // 5),
        checkpoint_dir=ckpt,
        device=device,
        bf16=True,
        seed=seed,
    )
    wall = time.perf_counter() - t0
    text = corpus.texts[split]
    args = (model, corpus.tokenizer, text, CONTEXT, SCORE_BATCH, device, mask_id(corpus))
    score = score_text_bound(*args, draws=DRAWS, seed=0)
    repeat = score_text_bound(*args, draws=DRAWS, seed=1)  # same model, other masking draws
    record: dict[str, Any] = {
        "key": key,
        "arm": arm,
        "seed": seed,
        "split": split,
        "lr": lr,
        "optim": "adamw",
        "steps": steps,
        "batch": BATCH,
        "context": CONTEXT,
        "dims": dims,
        "flags": flags,
        "params": count_parameters(model),
        "active_params": count_parameters(model, active=True),
        "commit": git_commit(),
        "wall_seconds": wall,
        "tokens_per_second_with_eval": steps * BATCH * CONTEXT / wall,
        "history": res["history"],
        "initial_val_loss": res["initial_val_loss"],
        "bpb_bound_repeat_seed1": repeat["bpb"],
        "status": "keep",
    }
    record |= score | {"seed": seed, "draws_seed": score["seed"]}  # `score` carries the draws' seed
    append_record(ledger, finite_or_none(record))
    shutil.rmtree(ckpt, ignore_errors=True)
    print(f"{key}: bound bpb={score['bpb']:.4f} (repeat {repeat['bpb']:.4f})", flush=True)
    return record, (model if keep_model else None)


@torch.no_grad()
def judge(ar: GPTModel, ids: torch.Tensor) -> float:
    """Mean negative log-likelihood (nats per token) the AR model assigns to `ids` (B, L)."""
    ar.eval()
    logits, _ = ar(ids[:, :-1])
    ce = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:])
    return float(ce)


def unigram_entropy(ids: torch.Tensor) -> float:
    """Mean over sequences of the entropy (nats) of the token histogram: repetition collapse
    shows up as low entropy with a low judged loss."""
    out = []
    for row in ids.tolist():
        counts = np.bincount(row)
        p = counts[counts > 0] / len(row)
        out.append(float(-(p * np.log(p)).sum()))
    return float(np.mean(out))


def sample_eval(
    corpus: Corpus, ar: GPTModel, md: GPTModel, seed: int, out_path: Path
) -> dict[str, Any]:
    """Samples of the diffusion model at 8, 32 and 128 steps, judged by the same-seed AR model,
    next to real held-out windows and the AR model's own samples."""
    device = get_device()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(corpus.test_ids) - SAMPLE_LEN, SAMPLE_N)
    real = torch.tensor(np.stack([corpus.test_ids[s : s + SAMPLE_LEN] for s in starts])).to(device)
    eos = torch.full((SAMPLE_N, 1), corpus.tokenizer.eos_token_id, device=device)
    torch.manual_seed(seed)
    own = ar.generate(eos, SAMPLE_LEN - 1)  # includes the EOS prompt token
    rows: dict[str, Any] = {
        "real": {"judge_nll": judge(ar, real), "entropy": unigram_entropy(real)},
        "ar": {
            "judge_nll": judge(ar, own),
            "entropy": unigram_entropy(own),
            "out_of_vocab": int((own >= mask_id(corpus)).sum()),
        },
    }
    own_ids = [i for i in own[0].tolist() if i < mask_id(corpus)]  # the [MASK] row is untrained
    texts = {"ar": corpus.tokenizer.decode(own_ids)}
    for steps in SAMPLE_STEPS:
        t0 = time.perf_counter()
        ids = sample_diffusion(md, SAMPLE_LEN, mask_id(corpus), steps, SAMPLE_N, seed=seed)
        rows[f"mdlm_{steps}"] = {
            "judge_nll": judge(ar, ids),
            "entropy": unigram_entropy(ids),
            "seconds": time.perf_counter() - t0,
        }
        texts[f"mdlm_{steps}"] = corpus.tokenizer.decode(ids[0].tolist())
    record = {"seed": seed, "length": SAMPLE_LEN, "n": SAMPLE_N, "rows": rows, "text": texts}
    with out_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(finite_or_none(record), sort_keys=True) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/mdlm.jsonl")
    parser.add_argument("--work", default="runs/mdlm")
    args = parser.parse_args()
    ledger, work = Path(args.ledger), Path(args.work)
    samples = ledger.with_name("mdlm-samples.jsonl")
    corpus = load_corpus()
    specs = {a: with_mask_row(corpus, s) for a, s in ARMS.items()}
    chosen: dict[str, float] = {}
    for arm, spec in specs.items():
        runner = run_mdlm if arm == "mdlm" else None
        chosen[arm] = tune_lr(
            corpus, arm=arm, ledger=ledger, work=work, steps=STEPS, runner=runner, **spec
        )
        print(f"{arm}: best learning rate {chosen[arm]:g}", flush=True)
    lines = samples.read_text().splitlines() if samples.exists() else []
    done = {json.loads(line)["seed"] for line in lines}
    for seed in args.seeds:
        if seed in done:  # the pair and its samples were finished before an interruption
            continue
        models: dict[str, GPTModel | None] = {}
        for arm, spec in specs.items():
            run = run_mdlm if arm == "mdlm" else run_arm
            _, models[arm] = run(
                corpus,
                arm=arm,
                lr=chosen[arm],
                seed=seed,
                steps=STEPS,
                split="test",
                ledger=ledger,
                work=work,
                keep_model=True,
                **spec,
            )
        ar_model, md_model = models["ar"], models["mdlm"]
        assert ar_model is not None and md_model is not None
        sample_eval(corpus, ar_model, md_model, seed, samples)
    summary: dict[str, Any] = {"learning_rates": chosen}
    summary["contrast"] = contrast(ledger, chosen, "mdlm", "ar")
    summary["bound_repeat_spread"] = {
        a: paired_values(ledger, a, chosen[a], "bpb_bound_repeat_seed1") for a in ("mdlm",)
    }
    summary["tokens_per_second"] = {
        a: paired_values(ledger, a, chosen[a], "tokens_per_second") for a in ("ar",)
    }
    summary["samples"] = [json.loads(line) for line in samples.read_text().splitlines()]
    print(json.dumps(summary, indent=1)[:4000])
    ledger.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
