"""Train both real tiny models: language mixing and fixed-byte scoring must reach consumers."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from minillm.data.bpe import BPETokenizer
from minillm.eval.bilingual_eval import _repeated_trigram_fraction, validate_model
from minillm.train.bilingual_train import _selection_loader, train_bilingual
from minillm.train.train import evaluate_loss, load_model


def _data(root: Path) -> Path:
    root.mkdir()
    for lang, prefix in (("en", "English"), ("vi", "Việt")):
        for split, n in (("train", 12), ("val", 2), ("test", 2)):
            rows = [
                {
                    "text": " ".join(f"{prefix}{split}{i}{letter}" for letter in "abcdef")
                    + ("\r\nfinish" if split == "test" else "")
                }
                for i in range(n)
            ]
            (root / f"{lang}.{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
    return root


def _options() -> dict[str, Any]:
    return {
        "steps": 2,
        "seeds": (0,),
        "context": 8,
        "width": 16,
        "layers": 1,
        "heads": 2,
        "vocab_size": 280,
        "batch_size": 2,
        "dtype": "fp32",
        "tokenizer_bytes": 1000,
        "workers": 1,
        "device": torch.device("cpu"),
    }


def test_real_mixed_model_differs_and_scores_exact_test_bytes(tmp_path: Path) -> None:
    data, out = _data(tmp_path / "data"), tmp_path / "run"
    result = train_bilingual(data, out, **_options())
    cpu = torch.device("cpu")
    best_path = out / "mixed.s0/ckpt.pt"
    best = load_model(best_path)
    checkpoint = torch.load(best_path, weights_only=True)
    assert checkpoint["val_loss"] == pytest.approx(
        evaluate_loss(best, _selection_loader(out, 8, 2), cpu)
    )
    english = load_model(out / "english.s0/last.pt", device=torch.device("cpu"))
    mixed = load_model(out / "mixed.s0/last.pt", device=torch.device("cpu"))
    assert not torch.equal(english.wte.weight, mixed.wte.weight)
    for run in result["runs"]:
        for lang in ("en", "vi"):
            raw = (out / f"{lang}.test.txt").read_bytes()
            assert b"\r\n" in raw
            assert run["test"][lang]["text_sha256"] == hashlib.sha256(raw).hexdigest()
            assert run["test"][lang]["bytes"] == len(raw)
            validation = run["validation"]["scores"][lang]
            assert (
                validation["text_sha256"]
                == hashlib.sha256((out / f"{lang}.val.txt").read_bytes()).hexdigest()
            )
        samples = run["validation"]["samples"]
        prompts = {(r["language"], r["prompt"]) for r in samples}
        assert len(prompts) == 4
        assert sorted(r["mode"] for r in samples) == ["greedy"] * 4 + ["sampled"] * 4
        assert {(r["language"], r["prompt"], r["mode"]) for r in samples} == {
            (*prompt, mode) for prompt in prompts for mode in ("greedy", "sampled")
        }
        assert result["comparison"]["vi"]["verdict"] == "insufficient_seeds"
    (data / "vi.test.jsonl").write_text('{"text":"a different held-out test"}\n')
    with pytest.raises(ValueError, match="settings/data/source commit changed"):
        train_bilingual(data, out, **_options())
    # Standalone validation must still work without the prepared test texts.
    for lang in ("en", "vi"):
        (out / f"{lang}.test.txt").unlink()
    torch.manual_seed(123)
    state = torch.get_rng_state()
    validation = validate_model(
        mixed, BPETokenizer.load(out / "tokenizer.json"), out, torch.device("cpu"), 2
    )
    assert validation == result["runs"][1]["validation"]
    assert torch.equal(torch.get_rng_state(), state)
    tokenizer = BPETokenizer.load(out / "tokenizer.json")
    short = validate_model(mixed, tokenizer, out, torch.device("cpu"), 2, max_new_tokens=1)
    assert any(not row["ended_with_eos"] for row in short["samples"])
    for row in short["samples"]:
        assert row["generated_tokens"] == int(not row["ended_with_eos"])
    with pytest.raises(ValueError, match="max_new_tokens must be positive"):
        validate_model(mixed, tokenizer, out, torch.device("cpu"), 2, max_new_tokens=0)


@pytest.mark.parametrize(
    ("ids", "expected"), [([1, 2], 0.0), ([1, 2, 3, 4], 0.0), ([7, 7, 7, 7], 0.5)]
)
def test_repetition_counts_repeated_trigram_occurrences(ids: list[int], expected: float) -> None:
    assert _repeated_trigram_fraction(ids) == expected


@pytest.mark.parametrize(("vi_tokens", "batch_size", "windows"), [(120, 2, 20), (7, 4, 3)])
def test_selection_budget_scores_equal_windows_from_each_language(
    tmp_path: Path, vi_tokens: int, batch_size: int, windows: int
) -> None:
    np.save(tmp_path / "en.val.npy", np.zeros(200, dtype=np.int64))
    np.save(tmp_path / "vi.val.npy", np.ones(vi_tokens, dtype=np.int64))
    batches = list(_selection_loader(tmp_path, context=2, batch_size=batch_size))
    assert len(batches) <= 20
    labels = torch.cat([y for _, y in batches])
    assert torch.equal(labels, torch.arange(2).repeat_interleave(windows)[:, None].expand(-1, 2))


def test_selection_rejects_missing_language_windows(tmp_path: Path) -> None:
    np.save(tmp_path / "en.val.npy", np.zeros(10, dtype=np.int64))
    np.save(tmp_path / "vi.val.npy", np.ones(2, dtype=np.int64))
    with pytest.raises(ValueError, match="each validation language"):
        _selection_loader(tmp_path, context=2, batch_size=2)


def test_nonempty_output_directory_is_not_overwritten(tmp_path: Path) -> None:
    data, out = _data(tmp_path / "data"), tmp_path / "occupied"
    out.mkdir()
    sentinel = out / "tokenizer.json"
    sentinel.write_text("keep this unrelated tokenizer")
    with pytest.raises(ValueError, match="not empty"):
        train_bilingual(data, out, **_options())
    assert sentinel.read_text() == "keep this unrelated tokenizer"
