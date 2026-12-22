"""Batched-generation and MTP-speculative-decoding benchmark of one checkpoint, as JSON.

Prompts are the first `n` tokens of held-out stories (fixed text file, mixed lengths); nothing is
random. Batched: `benchmark_batches` at batch 1, 8 and 32 (greedy, no EOS, one warm-up, median of
`REPEATS`). Speculative: `benchmark_speculative` over prompt lengths x depths x temperatures, three
prompts per cell; at temperature 0 every cell must report `tokens_match` true.

    python docs/recipes/inference_bench.py runs/mtp/last.pt data/ts_heldout.txt out.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from minigpt.bpe import BPETokenizer
from minigpt.inference import benchmark_batches, benchmark_speculative
from minigpt.model import load_continued

PROMPT_TOKENS = (16, 64, 128)
TEMPERATURES = (0.0, 0.7)
NEW_TOKENS = 128
REPEATS = 5


def stories(text: str, n: int) -> list[str]:
    return [s for s in text.split("\n\n") if len(s) > 800][:n]


def main() -> None:
    ckpt, text_path, out_path = sys.argv[1:4]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(Path("runs/tokenizer.json"))
    model, _ = load_continued(ckpt)
    model.to(device).eval()
    cfg = model.config
    ids = [tok.encode(s) for s in stories(Path(text_path).read_text(encoding="utf-8"), 64)]
    pool = [x[: PROMPT_TOKENS[i % len(PROMPT_TOKENS)]] for i, x in enumerate(ids)]  # 16/64/128 mix
    out: dict[str, object] = {
        "checkpoint": ckpt,
        "mtp_depth": cfg.mtp_depth,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "new_tokens": NEW_TOKENS,
        "prompts": len(pool),
    }
    rows = benchmark_batches(model, pool, max_new_tokens=NEW_TOKENS, pad_id=0, repeats=REPEATS)
    out["batched"] = [
        asdict(r) | {"pad_share": r.padded_prompt_tokens / r.prompt_tokens} for r in rows
    ]
    cells = []
    for length in PROMPT_TOKENS:
        for depth in range(1, cfg.mtp_depth + 1):
            for temp in TEMPERATURES:
                for k in range(3):
                    prompt = [x for x in ids if len(x) >= length][k][:length]
                    res = benchmark_speculative(
                        model, prompt, NEW_TOKENS, temperature=temp, seed=k, depth=depth,
                        repeats=REPEATS,
                    )  # fmt: skip
                    st = res.stats
                    cells.append(
                        {
                            "prompt_tokens": length, "depth": depth, "temperature": temp,
                            "prompt": k, "tokens_match": res.tokens_match,
                            "plain_seconds": res.plain_seconds,
                            "speculative_seconds": res.speculative_seconds,
                            "plain_over_speculative": res.plain_over_speculative,
                            "acceptance_rate": st.acceptance_rate,
                            "judged_acceptance_rate": st.judged_acceptance_rate,
                            "tokens_per_target_forward": st.tokens_per_target_forward,
                            "drafted": st.drafted, "accepted": st.accepted,
                            "rejected": st.rejected, "verify_forwards": st.verify_forwards,
                            "draft_forwards": st.draft_forwards,
                            "plain_steps": st.plain_steps,
                        }
                    )  # fmt: skip
                    print(json.dumps(cells[-1]), flush=True)
    out["speculative"] = cells
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
