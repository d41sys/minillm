"""Document splitting, Unicode preservation and byte-mixture contracts."""

import json
import unicodedata
from pathlib import Path

import pytest

from minillm.data.bilingual import mix_documents, prepare_language, text_split, tokenizer_report
from minillm.data.bpe import BPETokenizer


def test_nfc_duplicates_cannot_cross_document_splits(tmp_path: Path) -> None:
    texts = [f"Văn bản tiếng Việt số {i}. Việt Nam có nhiều tỉnh thành." for i in range(200)]
    rows = [{"text": text, "id": str(i)} for i, text in enumerate(texts)]
    rows.append({"text": unicodedata.normalize("NFD", texts[0]), "id": "nfd-copy"})
    report = prepare_language(rows, tmp_path, "vi", 10**6)
    assert report["exact_duplicates"] == 1
    kept: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        records = [
            json.loads(line) for line in (tmp_path / f"vi.{split}.jsonl").read_text().splitlines()
        ]
        kept[split] = {row["text"] for row in records}
        assert all(unicodedata.is_normalized("NFC", row["text"]) for row in records)
        assert all(text_split(row["text"]) == split for row in records)
        assert all(row["source_id"] is not None and "ODC-By" in row["licence"] for row in records)
    assert not kept["train"] & kept["test"]
    assert not kept["train"] & kept["val"]
    assert set.union(*kept.values()) == set(texts)
    with pytest.raises(ValueError, match="already exist"):
        prepare_language(rows, tmp_path, "vi", 10**6)


def test_failed_preparation_leaves_no_partial_dataset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="too few documents"):
        prepare_language([{"text": "một dòng"}], tmp_path, "vi", 10**6)
    assert not list(tmp_path.iterdir())


def test_mixture_is_byte_weighted_without_document_repetition() -> None:
    en = [f"English {i:03d}" for i in range(100)]  # each is 11 bytes
    vi = [f"Việt {i:03d}" for i in range(100)]  # each is 10 bytes
    original = en.copy(), vi.copy()
    mixed = mix_documents(en, vi, 0.2, seed=7)
    assert mixed == mix_documents(en, vi, 0.2, seed=7)
    assert mixed != mix_documents(en, vi, 0.2, seed=8)
    vi_set = set(vi)
    vi_bytes = sum(len(text.encode()) for text in mixed if text in vi_set)
    total_bytes = sum(len(text.encode()) for text in mixed)
    assert vi_bytes / total_bytes == pytest.approx(0.2, abs=0.01)
    assert len(mixed) == len(set(mixed))
    assert (en, vi) == original


def test_unicode_tokenizer_metrics_use_utf8_bytes() -> None:
    tokenizer = BPETokenizer()
    tokenizer.initialize()
    texts = ["Việt Nam", "English words"]
    report = tokenizer_report(tokenizer, texts)
    n_bytes = sum(len(text.encode()) for text in texts)
    assert report["tokens"] == n_bytes
    assert report["tokens_per_1000_bytes"] == 1000
    assert report["tokens_per_1000_characters"] > 1000
    assert report["single_byte_token_fraction"] == 1
    assert report["exact_roundtrip_fraction"] == 1


def test_mixture_deduplicates_within_and_between_language_pools() -> None:
    mixed = mix_documents(["alpha", "beta", "alpha"], ["alpha", "gamma", "gamma"], 0.5)
    assert len(mixed) == len(set(mixed))
    assert mixed.count("gamma") == 1
    with pytest.raises(ValueError, match="distinct Vietnamese"):
        mix_documents(["alpha", "beta"], ["alpha"], 0.5)
