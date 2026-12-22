"""Small, provenance-preserving English/Vietnamese corpora for from-scratch experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import hf_rows

SOURCES = {
    "en": ("HuggingFaceFW/fineweb", "sample-10BT", "train"),
    "vi": ("HuggingFaceFW/fineweb-2", "vie_Latn", "train"),
}
LICENCE = "ODC-By 1.0; underlying website rights and Common Crawl terms also apply"


def text_split(text: str) -> str:
    """Identical NFC text always goes to one document-level split, regardless of its source."""
    bucket = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "test" if bucket < 5 else "val" if bucket < 10 else "train"


def prepare_language(
    rows: Iterable[dict[str, Any]], out: Path, language: str, max_bytes: int
) -> dict[str, Any]:
    """Keep original source metadata, NFC text and deterministic 90/5/5 document splits.

    This is a bounded prefix sample, not a random sample of the web. Exact duplicates are
    removed before splitting. Near-duplicate/quality filtering is a separate hygiene step.
    """
    if language not in SOURCES or max_bytes < 1:
        raise ValueError("language must be en/vi and max_bytes must be positive")
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / f"{language}.{name}.jsonl" for name in ("train", "val", "test")}
    if any(path.exists() for path in paths.values()):
        raise ValueError(f"{language} outputs already exist; use a new output directory")
    seen: set[str] = set()
    counts = dict.fromkeys(paths, 0)
    sizes = dict.fromkeys(paths, 0)
    duplicates = nfc_changed = 0
    handles = {
        name: path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8")
        for name, path in paths.items()
    }
    try:
        for row in rows:
            original = row.get("text")
            if not isinstance(original, str):
                raise ValueError("source row is missing string text")
            text = unicodedata.normalize("NFC", original)
            if not text.strip():
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            size = len(text.encode("utf-8"))
            if sum(sizes.values()) + size > max_bytes:
                break
            seen.add(digest)
            split = text_split(text)
            record = {
                "text": text,
                "language": language,
                "text_sha256": digest,
                "source": SOURCES[language][0],
                "source_id": row.get("id"),
                "url": row.get("url"),
                "dump": row.get("dump"),
                "licence": LICENCE,
            }
            handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
            sizes[split] += size
            nfc_changed += text != original
        for handle in handles.values():
            handle.close()
        if not counts["train"] or not counts["val"] or not counts["test"]:
            raise ValueError("too few documents to populate train/val/test; request more rows")
        for path in paths.values():
            path.with_suffix(".jsonl.tmp").replace(path)
    finally:
        for name, handle in handles.items():
            handle.close()
            paths[name].with_suffix(".jsonl.tmp").unlink(missing_ok=True)
    return {
        "documents": counts,
        "bytes": sizes,
        "exact_duplicates": duplicates,
        "nfc_changed_documents": nfc_changed,
        "source": SOURCES[language],
        "sampling": "bounded prefix; not random",
        "licence": LICENCE,
    }


def load_texts(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]


def mix_documents(
    english: list[str], vietnamese: list[str], vi_fraction: float = 0.2, seed: int = 0
) -> list[str]:
    """Deterministic mixture with a Vietnamese UTF-8 byte quota, without repeating documents."""
    if not english or not vietnamese or not 0 < vi_fraction < 1:
        raise ValueError(
            "need both languages and a Vietnamese byte fraction strictly between 0 and 1"
        )
    rng = random.Random(seed)
    en = list(dict.fromkeys(english))
    en_set = set(en)
    vi = list(dict.fromkeys(text for text in vietnamese if text not in en_set))
    if not vi:
        raise ValueError("need distinct Vietnamese documents after cross-language deduplication")
    rng.shuffle(en)
    rng.shuffle(vi)
    en_total = sum(len(text.encode("utf-8")) for text in en)
    vi_total = sum(len(text.encode("utf-8")) for text in vi)
    budget = min(en_total / (1 - vi_fraction), vi_total / vi_fraction)
    chosen: list[str] = []
    for documents, quota in ((en, budget * (1 - vi_fraction)), (vi, budget * vi_fraction)):
        used = 0
        for text in documents:
            size = len(text.encode("utf-8"))
            if used + size > quota:
                continue
            chosen.append(text)
            used += size
        if used == 0:
            raise ValueError("byte budget is too small for a document from each language")
    rng.shuffle(chosen)
    return chosen


def tokenizer_report(tokenizer: BPETokenizer, texts: list[str]) -> dict[str, float | int]:
    """Metrics on exact NFC input text, never NFKC-normalised round-trip comparisons."""
    if not texts or any(not text for text in texts):
        raise ValueError("need nonempty texts")
    ids = [tokenizer.encode(text) for text in texts]
    tokens = sum(map(len, ids))
    n_bytes = sum(len(text.encode("utf-8")) for text in texts)
    chars = sum(map(len, texts))
    syllables = sum(len(text.split()) for text in texts)
    fallback = sum(len(tokenizer.vocab[token]) == 1 for row in ids for token in row)
    return {
        "documents": len(texts),
        "tokens": tokens,
        "bytes": n_bytes,
        "characters": chars,
        "tokens_per_1000_bytes": 1000 * tokens / n_bytes,
        "tokens_per_1000_characters": 1000 * tokens / chars,
        "tokens_per_space_delimited_unit": tokens / max(1, syllables),
        "single_byte_token_fraction": fallback / max(1, tokens),
        "exact_roundtrip_fraction": sum(
            tokenizer.decode(row) == text for text, row in zip(texts, ids, strict=True)
        )
        / len(texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=6000, help="maximum rows per language")
    parser.add_argument("--max-mb", type=int, default=50, help="maximum NFC text MB per language")
    args = parser.parse_args()
    if args.documents < 1 or args.max_mb < 1:
        parser.error("--documents and --max-mb must be positive")
    report: dict[str, Any] = {
        lang: prepare_language(
            hf_rows(*source, args.documents), args.out, lang, args.max_mb * 10**6
        )
        for lang, source in SOURCES.items()
    }
    report["acquisition"] = {
        "retrieved_at": datetime.now(UTC).isoformat(),
        "normalization": "NFC",
        "split": "SHA256(NFC text) modulo 100: test 0-4, val 5-9, train 10-99",
        "max_requested_rows_per_language": args.documents,
        "max_text_bytes_per_language": args.max_mb * 10**6,
        "checksums": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(args.out.glob("*.jsonl"))
        },
    }
    (args.out / "sources.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
