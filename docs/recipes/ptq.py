"""Post-training fake quantization of one trained checkpoint: bits per byte, size, speed.

Loads the checkpoint with `weight_quant` set to each mode (no training), scores the fixed text
with `leaderboard.score_text` and appends one ledger row per mode (`ptq-<mode>`, seed 0: the
result is deterministic given the checkpoint, there is no seed to vary). Also records the share
of zero weights and the idealised packed size (`quantization.quant_stats`) and the forward
throughput of the fake-quantized float model on this device (a descriptive single measurement:
fake quantization adds operations and is not a deployment speed).

    python docs/recipes/ptq.py runs/loop-base/last.pt data/heldout_tinystories.txt runs/quant.jsonl

Optional fifth and sixth arguments, an arm-name prefix and the training seed of the checkpoint,
score a checkpoint that has its own seed: the arguments `post- 10` write rows `post-fp`,
`post-ptq-int8`, ... with seed 10.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from minigpt.bpe import BPETokenizer
from minigpt.leaderboard import append_record, git_commit, score_text
from minigpt.manifest import file_sha256
from minigpt.model import GPTModel, count_parameters, load_continued
from minigpt.quantization import quant_stats

MODES = ("none", "int8", "int4", "ternary")


def forward_tokens_per_second(
    model: GPTModel, device: torch.device, batch: int = 32, repeats: int = 7
) -> float:
    """Median over `repeats` of one forward pass of a (batch, context) block of fixed ids."""
    ids = torch.arange(batch * model.config.context_length, device=device)
    x = (ids % model.config.vocab_size).view(batch, -1)
    times = []
    with torch.no_grad():
        for i in range(repeats + 2):  # two warm-ups
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= 2:
                times.append(time.perf_counter() - t0)
    return float(x.numel() / statistics.median(times))


def main() -> None:
    ckpt, text_path, ledger = sys.argv[1:4]
    prefix = sys.argv[4] if len(sys.argv) > 4 else ""
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(Path("runs/tokenizer.json"))
    text = Path(text_path).read_text(encoding="utf-8")
    for mode in MODES:
        overrides = {} if mode == "none" else {"weight_quant": mode}
        model, _ = load_continued(ckpt, **overrides)
        model.to(device).eval()
        res = score_text(model, tok, text, model.config.context_length, 8, device)
        stats = quant_stats(model)
        res.update(
            arm=prefix + ("fp" if mode == "none" else f"ptq-{mode}"),
            seed=seed,
            commit=git_commit(),
            status="keep",
            checkpoint=ckpt,
            checkpoint_sha256=file_sha256(ckpt),
            params=count_parameters(model),
            weight_quant=mode,
            zero_fraction=stats["zero_fraction"],
            quantized_params=stats["quantized_params"],
            ideal_bits=stats["bits"],
            forward_tokens_per_second=forward_tokens_per_second(model, device),
        )
        append_record(ledger, res)
        print(json.dumps({k: res[k] for k in ("arm", "bpb", "zero_fraction", "ideal_bits")}))
        print(f"  forward {res['forward_tokens_per_second']:,.0f} tokens/s (fake quantization)")


if __name__ == "__main__":
    main()
