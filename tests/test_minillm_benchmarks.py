import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import minillm.data.dataset as data
from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import hf_rows, tokenize_cached
from minillm.eval.evaluate import (
    compare_benchmarks,
    ids_fingerprint,
    item_id,
    score_multiple_choice,
    to_mc_item,
)
from minillm.eval.stats import paired_difference


class Favour(nn.Module):
    """Logits that put most of the mass on byte `fav` at every position."""

    def __init__(self, fav: int, vocab: int) -> None:
        super().__init__()
        self.fav, self.vocab = fav, vocab

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
        logits = torch.zeros(*idx.shape, self.vocab)
        logits[..., self.fav] = 10.0
        return logits, None


def test_scorer_on_a_hand_made_set() -> None:
    tok = BPETokenizer()
    tok.initialize()
    model = Favour(ord("a"), tok.vocab_size)
    items = [("Q:", ["a", "b"], 0), ("Q:", ["b", "a"], 1), ("Q:", ["b", "a"], 0)]
    r = score_multiple_choice(model, tok, items, torch.device("cpu"), max_length=16)
    assert r["correct"] == [1, 1, 0] and r["n"] == 3
    assert r["acc"] == pytest.approx(2 / 3) and r["chance"] == 0.5
    assert r["stderr"] == pytest.approx(math.sqrt(2 / 3 * 1 / 3 / 3))
    # an option longer than the window is cut to its last tokens, the scorer still runs
    long = [("Q:", ["a" * 40, "b" * 40], 0)]
    assert score_multiple_choice(model, tok, long, torch.device("cpu"), 16)["acc"] == 1.0


def test_rows_become_items() -> None:
    arc = {
        "question": "Which is wet?",
        "choices": {"text": ["sand", "water"], "label": ["A", "B"]},
        "answerKey": "B",
    }
    assert to_mc_item("arc_easy", arc) == ("Question: Which is wet?\nAnswer:", ["sand", "water"], 1)
    obqa = {"question_stem": "A cat", "choices": arc["choices"], "answerKey": "A"}
    assert to_mc_item("openbookqa", obqa) == ("A cat", ["sand", "water"], 0)
    piqa = {"goal": "g", "sol1": "x", "sol2": "y", "label": 1}
    assert to_mc_item("piqa", piqa) == ("Question: g\nAnswer:", ["x", "y"], 1)
    hella = {
        "activity_label": "Baking",
        "ctx_a": "A man mixes.",
        "ctx_b": "then he [step] adds",
        "endings": ["flour [title] eggs", "none"],
        "label": "0",
    }
    ctx, endings, label = to_mc_item("hellaswag", hella)
    assert ctx == "Baking: A man mixes. Then he adds" and endings == ["flour. eggs", "none"]
    assert label == 0


def test_tokenize_cached_equals_encode(tmp_path: Path) -> None:
    text = "".join(f"story {i} the cat sat on the mat<|endoftext|>" for i in range(30))
    tok = BPETokenizer()
    tok.train(text.replace("<|endoftext|>", "\n"), target_vocab_size=300)
    src = tmp_path / "t.txt"
    src.write_text(text, encoding="utf-8")
    ids = tokenize_cached(tok, src, tmp_path / "t.npy", workers=2, piece_chars=100)
    assert ids.tolist() == tok.encode(text, allow_special=True)
    src.unlink()  # the second call reads the cache
    assert tokenize_cached(tok, src, tmp_path / "t.npy").tolist() == ids.tolist()


def test_hf_rows_pages_by_100(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    class Resp:
        def __init__(self, n: int) -> None:
            self.n = n

        def __enter__(self) -> "Resp":
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"rows": [{"row": {"i": i}} for i in range(self.n)]}).encode()

    def fake_urlopen(req: Any, timeout: int) -> Resp:
        urls.append(req.full_url)
        return Resp(100 if "offset=0" in req.full_url else 20)  # the split ends at 120 rows

    monkeypatch.setattr(data.urllib.request, "urlopen", fake_urlopen)
    assert len(list(hf_rows("d", "c", "s", 500, pause=0))) == 120
    assert len(urls) == 2 and "length=100" in urls[1]


def test_scorer_returns_aligned_per_item_hits_and_stable_ids() -> None:
    tok = BPETokenizer()
    tok.initialize()
    model = Favour(ord("a"), tok.vocab_size)
    items = [("Q:", ["a", "b"], 0), ("Q:", ["b", "a"], 1), ("Q:", ["b", "a"], 0)]
    cpu = torch.device("cpu")
    r = score_multiple_choice(model, tok, items, cpu, max_length=16)
    assert r["correct_norm"] == [1, 1, 0] and r["acc_norm"] == pytest.approx(2 / 3)
    assert len(r["ids"]) == 3 and len(set(r["ids"])) == 3
    assert r["ids"] == [item_id(item) for item in items]
    assert r["fingerprint"] == ids_fingerprint(r["ids"])
    # a json round trip (the benchmark cache) turns tuples into lists but keeps the ids
    cached = json.loads(json.dumps(items))
    assert score_multiple_choice(model, tok, cached, cpu, 16)["ids"] == r["ids"]
    # the same items in another order are a different benchmark
    flipped = score_multiple_choice(model, tok, items[::-1], cpu, 16)
    assert flipped["fingerprint"] != r["fingerprint"] and flipped["ids"] == r["ids"][::-1]
    # an item with another label is another item
    assert item_id(("Q:", ["a", "b"], 1)) != item_id(("Q:", ["a", "b"], 0))


def test_scorer_rejects_an_empty_benchmark() -> None:
    tok = BPETokenizer()
    tok.initialize()
    model = Favour(ord("a"), tok.vocab_size)
    with pytest.raises(ValueError, match="no items"):
        score_multiple_choice(model, tok, [], torch.device("cpu"), max_length=16)


def _result(ids: list[str], hits: list[int], hits_norm: list[int]) -> dict[str, Any]:
    n = len(ids)
    return {
        "n": n,
        "acc": sum(hits) / n,
        "acc_norm": sum(hits_norm) / n,
        "correct": hits,
        "correct_norm": hits_norm,
        "ids": ids,
        "fingerprint": ids_fingerprint(ids),
    }


def _save(path: Path, results: dict[str, dict[str, Any]]) -> Path:
    path.write_text(json.dumps(results), encoding="utf-8")
    return path


IDS = ["a", "b", "c", "d"]


def test_compare_benchmarks_pairs_raw_and_normalised_hits(tmp_path: Path) -> None:
    base = _save(tmp_path / "base.json", {"arc_easy": _result(IDS, [0, 0, 1, 0], [0, 0, 0, 0])})
    arm = _save(tmp_path / "arm.json", {"arc_easy": _result(IDS, [1, 0, 1, 1], [1, 1, 0, 0])})
    out = compare_benchmarks(base, arm)
    assert list(out) == ["arc_easy"]
    assert out["arc_easy"]["acc"] == paired_difference([1, 0, 1, 1], [0, 0, 1, 0])
    assert out["arc_easy"]["acc"].mean == pytest.approx(0.5)
    assert out["arc_easy"]["acc_norm"].mean == pytest.approx(0.5)
    assert out["arc_easy"]["acc_norm"].se == pytest.approx(math.sqrt(1 / 3 / 4))
    # swapping the files flips the sign: the arm is the second file
    assert compare_benchmarks(arm, base)["arc_easy"]["acc"].mean == pytest.approx(-0.5)


def test_compare_benchmarks_defaults_to_common_tasks(tmp_path: Path) -> None:
    one = _result(IDS, [1, 0, 1, 0], [1, 0, 1, 0])
    base = _save(tmp_path / "base.json", {"arc_easy": one, "piqa": one})
    arm = _save(tmp_path / "arm.json", {"arc_easy": one, "openbookqa": one})
    assert list(compare_benchmarks(base, arm)) == ["arc_easy"]
    with pytest.raises(ValueError, match="piqa"):
        compare_benchmarks(base, arm, tasks=["piqa"])
    only = _save(tmp_path / "only.json", {"hellaswag": one})
    with pytest.raises(ValueError, match="no benchmark task"):
        compare_benchmarks(base, only)


def test_compare_benchmarks_rejects_results_that_do_not_line_up(tmp_path: Path) -> None:
    good = _result(IDS, [1, 0, 1, 0], [1, 0, 1, 0])
    base = _save(tmp_path / "base.json", {"t": good})

    def arm_with(result: dict[str, Any]) -> Path:
        return _save(tmp_path / "arm.json", {"t": result})

    reordered = _result(IDS[::-1], [1, 0, 1, 0], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="different items"):
        compare_benchmarks(base, arm_with(reordered))
    shorter = _result(IDS[:3], [1, 0, 1], [1, 0, 1])
    with pytest.raises(ValueError, match="different items"):
        compare_benchmarks(base, arm_with(shorter))
    old = {k: v for k, v in good.items() if k not in ("ids", "fingerprint", "correct_norm")}
    with pytest.raises(ValueError, match="rerun"):
        compare_benchmarks(base, arm_with(old))
    with pytest.raises(ValueError, match="acc"):  # stored accuracy disagrees with the hits
        compare_benchmarks(base, arm_with({**good, "acc": 0.9}))
    with pytest.raises(ValueError, match="lengths"):
        compare_benchmarks(base, arm_with({**good, "correct": [1, 0, 1]}))
    with pytest.raises(ValueError, match="fingerprint"):
        compare_benchmarks(base, arm_with({**good, "fingerprint": "0" * 16}))
