"""Train matched English-only and English/Vietnamese GPTs; score fixed held-out text."""

from __future__ import annotations

import argparse
import gc
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from minillm.data.bilingual import load_texts, mix_documents, tokenizer_report
from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import SlidingWindowDataset, create_dataloader, tokenize_cached
from minillm.data.hygiene import CleanConfig, clean_jsonl
from minillm.eval.bilingual_eval import validate_model
from minillm.eval.leaderboard import git_commit, score_text
from minillm.models.model import LLMConfig, LLMModel, count_parameters
from minillm.train.manifest import build_manifest, file_sha256, write_manifest
from minillm.train.train import get_device, load_model, train

_SELECTION_BATCHES = 20


def _document_file(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(text + "<|endoftext|>")


def prepare_training(
    data: Path, out: Path, *, vocab_size: int, tokenizer_bytes: int, workers: int
) -> dict[str, Any]:
    """One tokenizer and immutable corpora shared by every arm and training seed."""
    metadata_path = out / "prepared.json"
    if metadata_path.exists():
        metadata: dict[str, Any] = json.loads(metadata_path.read_text())
        for name, digest in metadata["checksums"].items():
            if file_sha256(out / name) != digest:
                raise ValueError(f"prepared artifact changed: {name}")
        return metadata
    reference = out / "references.jsonl"
    with reference.open("w", encoding="utf-8") as handle:
        for lang in ("en", "vi"):
            for split in ("val", "test"):
                handle.write((data / f"{lang}.{split}.jsonl").read_text(encoding="utf-8"))
    docs: dict[str, list[str]] = {}
    for lang in ("en", "vi"):
        destination = out / f"{lang}.clean.jsonl"
        clean_jsonl(
            data / f"{lang}.train.jsonl",
            destination,
            out / f"{lang}.hygiene.json",
            reference_path=reference,
            config=CleanConfig(),
        )
        docs[lang] = load_texts(destination)
    shared = set(docs["en"]) & set(docs["vi"])
    docs["vi"] = [text for text in docs["vi"] if text not in shared]
    if not docs["en"] or not docs["vi"]:
        raise ValueError("hygiene left no training documents in at least one language")
    available = ["\n\n".join(docs[lang]).encode("utf-8") for lang in ("en", "vi")]
    budget = min(tokenizer_bytes, *(len(text) for text in available))
    corpus = "\n\n".join(text[:budget].decode("utf-8", errors="ignore") for text in available)
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, target_vocab_size=vocab_size)
    tokenizer.save(out / "tokenizer.json")
    corpora = {"english": docs["en"], "mixed": mix_documents(docs["en"], docs["vi"], seed=0)}
    vi_set = set(docs["vi"])
    mixed_vi_bytes = sum(len(text.encode()) for text in corpora["mixed"] if text in vi_set)
    mixed_bytes = sum(len(text.encode()) for text in corpora["mixed"])
    for arm, texts in corpora.items():
        _document_file(out / f"{arm}.train.txt", texts)
        tokenize_cached(tokenizer, out / f"{arm}.train.txt", out / f"{arm}.ids.npy", workers)
    for lang in ("en", "vi"):
        for split in ("val", "test"):
            texts = load_texts(data / f"{lang}.{split}.jsonl")
            (out / f"{lang}.{split}.txt").write_text("\n\n".join(texts), encoding="utf-8")
        _document_file(out / f"{lang}.val.tokens.txt", load_texts(data / f"{lang}.val.jsonl"))
        tokenize_cached(tokenizer, out / f"{lang}.val.tokens.txt", out / f"{lang}.val.npy", workers)
    metadata = {
        "tokenizer_vocabulary": tokenizer.vocab_size,
        "tokenizer_training_bytes_per_language_before_utf8_boundary_trim": budget,
        "cross_language_exact_documents_removed_from_vi": len(shared),
        "mixed_vi_byte_fraction_excluding_separators": mixed_vi_bytes / mixed_bytes,
        "tokenizer_metrics": {
            lang: tokenizer_report(tokenizer, load_texts(data / f"{lang}.val.jsonl"))
            for lang in ("en", "vi")
        },
        "training_tokens": {
            arm: int(np.load(out / f"{arm}.ids.npy", mmap_mode="r").size) for arm in corpora
        },
        "mixed_language_tokens_excluding_eos": {
            lang: sum(
                len(tokenizer.encode(text))
                for text in corpora["mixed"]
                if (text in vi_set) == (lang == "vi")
            )
            for lang in ("en", "vi")
        },
        "checksums": {
            path.name: file_sha256(path)
            for path in sorted(out.iterdir())
            if path.is_file() and path.name != "settings.json"
        },
    }
    write_manifest(metadata_path, metadata)
    return metadata


def _selection_loader(
    out: Path, context: int, batch_size: int
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    datasets = [
        SlidingWindowDataset(np.load(out / f"{lang}.val.npy"), context) for lang in ("en", "vi")
    ]
    count = min(_SELECTION_BATCHES * batch_size // 2, *(len(ds) for ds in datasets))
    if not count:
        raise ValueError(f"each validation language needs at least {context + 1} tokens")
    subsets = [Subset(ds, [i * len(ds) // count for i in range(count)]) for ds in datasets]
    return DataLoader(ConcatDataset(subsets), batch_size=batch_size)


def train_bilingual(
    data_dir: str | Path,
    run_dir: str | Path,
    *,
    steps: int = 3000,
    seeds: tuple[int, ...] = (0, 1, 2, 3),
    context: int = 256,
    width: int = 256,
    layers: int = 6,
    heads: int = 8,
    vocab_size: int = 2048,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    dtype: str = "bf16",
    tokenizer_bytes: int = 1_000_000,
    workers: int = 4,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if steps < 1 or not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("need positive steps and distinct nonnegative seeds")
    if tokenizer_bytes < 1 or workers < 1:
        raise ValueError("tokenizer_bytes and workers must be positive")
    data, out = Path(data_dir), Path(run_dir)
    files = {
        f"{lang}.{split}": data / f"{lang}.{split}.jsonl"
        for lang in ("en", "vi")
        for split in ("train", "val", "test")
    }
    config = LLMConfig(
        vocab_size=vocab_size,
        context_length=context,
        d_model=width,
        num_layers=layers,
        num_heads=heads,
        dropout=0.1,
        use_sdpa=True,
    )
    settings = {
        "config": asdict(config),
        "steps": steps,
        "seeds": list(seeds),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dtype": dtype,
        "tokenizer_bytes": tokenizer_bytes,
        "checkpoint_selection": "balanced-windows-v1",
        "source_commit": git_commit(),
        "source_sha256": {name: file_sha256(path) for name, path in files.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    settings_path = out / "settings.json"
    if not settings_path.exists() and any(out.iterdir()):
        raise ValueError("output directory is not empty and has no matching run settings")
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("run settings/data/source commit changed; use a new output directory")
    write_manifest(settings_path, settings)
    prepared = prepare_training(
        data, out, vocab_size=vocab_size, tokenizer_bytes=tokenizer_bytes, workers=workers
    )
    tokenizer = BPETokenizer.load(out / "tokenizer.json")
    config.vocab_size = tokenizer.vocab_size
    device = device or get_device()
    test_texts = {
        lang: (out / f"{lang}.test.txt").read_bytes().decode("utf-8") for lang in ("en", "vi")
    }
    results: dict[str, Any] = {"prepared": prepared, "runs": []}
    validation = _selection_loader(out, context, batch_size)
    for arm in ("english", "mixed"):
        ids = np.load(out / f"{arm}.ids.npy", mmap_mode="r")
        for seed in seeds:
            directory = out / f"{arm}.s{seed}"
            result_path = directory / "result.json"
            if result_path.exists():
                results["runs"].append(json.loads(result_path.read_text()))
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = LLMModel(config)
            directory.mkdir(exist_ok=True)
            write_manifest(
                directory / "manifest.json",
                build_manifest(
                    config,
                    {
                        **files,
                        "tokenizer": out / "tokenizer.json",
                        "training_text": out / f"{arm}.train.txt",
                    },
                    context={"arm": arm, "settings": settings},
                    seed=seed,
                ),
            )
            resume = directory / "last.pt"
            metrics = train(
                model,
                create_dataloader(ids, context, batch_size, seed=seed),
                validation,
                max_steps=steps,
                warmup_steps=min(100, max(0, steps // 10)),
                learning_rate=learning_rate,
                eval_interval=max(1, min(100, steps)),
                eval_batches=_SELECTION_BATCHES,
                checkpoint_dir=directory,
                device=device,
                dtype=dtype,
                resume=resume if resume.exists() else None,
            )
            del model
            gc.collect()
            final = load_model(directory / "last.pt", device=device)
            scores = {
                lang: score_text(final, tokenizer, test_texts[lang], context, batch_size, device)
                for lang in ("en", "vi")
            }
            record = {
                "arm": arm,
                "seed": seed,
                "parameters": count_parameters(final),
                "training": metrics,
                "validation": validate_model(final, tokenizer, out, device, batch_size),
                "test": scores,
            }
            write_manifest(result_path, record)
            results["runs"].append(record)
            print(
                json.dumps(
                    {
                        "arm": arm,
                        "seed": seed,
                        "bpb": {lang: scores[lang]["bpb"] for lang in scores},
                    }
                ),
                flush=True,
            )
            del final
            gc.collect()
    results["comparison"] = {}
    for lang in ("en", "vi"):
        by_arm = {
            arm: {
                row["seed"]: float(row["test"][lang]["bpb"])
                for row in results["runs"]
                if row["arm"] == arm
            }
            for arm in ("english", "mixed")
        }
        delta = [by_arm["mixed"][seed] - by_arm["english"][seed] for seed in seeds]
        mean_delta = sum(delta) / len(delta)
        wider_range = max(max(scores.values()) - min(scores.values()) for scores in by_arm.values())
        verdict = "insufficient_seeds"
        if len(seeds) >= 4:
            verdict = "no_measurable_difference"
            if all(value < 0 for value in delta) and -mean_delta > wider_range:
                verdict = "mixed_lower_bpb"
            elif all(value > 0 for value in delta) and mean_delta > wider_range:
                verdict = "mixed_higher_bpb"
        results["comparison"][lang] = {
            "per_seed_delta_mixed_minus_english": dict(zip(seeds, delta, strict=True)),
            "mean_delta": mean_delta,
            "wider_seed_range": wider_range,
            "verdict": verdict,
        }
    write_manifest(out / "summary.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", default="0,1,2,3")
    for flag, default in (
        ("context", 256),
        ("width", 256),
        ("layers", 6),
        ("heads", 8),
        ("vocab-size", 2048),
        ("batch-size", 32),
        ("tokenizer-bytes", 1_000_000),
        ("workers", 4),
    ):
        parser.add_argument("--" + flag, type=int, default=default)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    values = vars(args).copy()
    values["seeds"] = tuple(int(seed) for seed in args.seeds.split(","))
    values["run_dir"] = values.pop("out")
    values["device"] = torch.device(args.device) if args.device else None
    train_bilingual(**values)


if __name__ == "__main__":
    main()
