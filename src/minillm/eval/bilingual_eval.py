"""Validate a bilingual checkpoint without training or reading the test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from minillm.data.bpe import BPETokenizer
from minillm.eval.leaderboard import score_text
from minillm.models.model import LLMModel
from minillm.train.train import load_model

_PROMPTS = {
    "en": ("The history of the city", "In this article, we"),
    "vi": ("Hà Nội là", "Trong bài viết này, chúng tôi"),
}
_MAX_NEW_TOKENS = 60
_SAMPLE_SEED = 0


def _repeated_trigram_fraction(ids: list[int]) -> float:
    count = len(ids) - 2
    if count <= 0:
        return 0.0
    unique = set(zip(ids, ids[1:], ids[2:], strict=False))
    return 1.0 - len(unique) / count


def validate_model(
    model: LLMModel,
    tokenizer: BPETokenizer,
    run_dir: Path,
    device: torch.device,
    batch_size: int,
    *,
    max_new_tokens: int = _MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Score each validation language and diagnose free-running repetition on fixed prompts."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("checkpoint and tokenizer vocabulary sizes differ")
    scores = {}
    samples = []
    sample_device = device if device.type == "cuda" else torch.device("cpu")
    for lang, prompts in _PROMPTS.items():
        text = (run_dir / f"{lang}.val.txt").read_bytes().decode("utf-8")
        scores[lang] = score_text(
            model, tokenizer, text, model.config.context_length, batch_size, device
        )
        for prompt in prompts:
            prefix = torch.tensor([tokenizer.encode(prompt)], device=device)
            for mode, temperature, top_k in (("greedy", 0.0, None), ("sampled", 0.8, 40)):
                generator = (
                    torch.Generator(device=sample_device).manual_seed(_SAMPLE_SEED)
                    if top_k is not None
                    else None
                )
                output = model.generate(
                    prefix,
                    max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    eos_token_id=tokenizer.eos_token_id,
                    generator=generator,
                )
                ids: list[int] = output[0, prefix.size(1) :].tolist()
                ended = bool(ids and ids[-1] == tokenizer.eos_token_id)
                if ended:
                    ids.pop()
                samples.append(
                    {
                        "language": lang,
                        "prompt": prompt,
                        "mode": mode,
                        "temperature": temperature,
                        "top_k": top_k,
                        "seed": _SAMPLE_SEED if generator is not None else None,
                        "continuation": tokenizer.decode(ids),
                        "generated_tokens": len(ids),
                        "ended_with_eos": ended,
                        "repeated_trigram_fraction": _repeated_trigram_fraction(ids),
                    }
                )
    return {"scores": scores, "max_new_tokens": max_new_tokens, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="prepared bilingual run directory"
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint from that run")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=_MAX_NEW_TOKENS)
    args = parser.parse_args()
    device = torch.device(args.device)
    tokenizer = BPETokenizer.load(args.run_dir / "tokenizer.json")
    model = load_model(args.checkpoint, device=device)
    report = validate_model(
        model, tokenizer, args.run_dir, device, args.batch_size, max_new_tokens=args.max_new_tokens
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
