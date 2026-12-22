import hashlib
import json
import random
import string
from pathlib import Path
from typing import Any

import pytest

from minillm.data.hygiene import (
    CleanConfig,
    HygieneError,
    band_shape,
    clean_jsonl,
    format_summary,
    jaccard,
    normalize_text,
    shingles,
)

BETA = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho"
COMMA = "\uff0c"  # fullwidth comma and ideographic full stop, escaped: ruff flags them literally
STOP = "\u3002"


def write_jsonl(path: Path, rows: list[Any]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(
    tmp_path: Path,
    rows: list[Any],
    reference: list[Any] | None = None,
    **cfg: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    src, out, rep = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    write_jsonl(src, rows)
    ref: Path | None = None
    if reference is not None:
        ref = tmp_path / "ref.jsonl"
        write_jsonl(ref, reference)
    report = clean_jsonl(src, out, rep, reference_path=ref, config=CleanConfig(**cfg))
    assert json.loads(rep.read_text(encoding="utf-8")) == report
    return read_jsonl(out), report


def random_doc(seed: int, words: int = 60) -> str:
    rng = random.Random(seed)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(words))


def test_normalize_text_folds_case_width_and_whitespace() -> None:
    messy = "  \uff28ello\u3000WORLD\n\t\uff12\uff10\uff12\uff14 "  # fullwidth letters and space
    assert normalize_text(messy) == "hello world 2024"


def test_shingles_and_jaccard() -> None:
    assert shingles("abcdef", 5) == {"abcde", "bcdef"}
    assert shingles("ab", 5) == {"ab"}  # shorter than the shingle: the text itself
    assert jaccard({"a", "b", "c"}, {"b", "c", "d"}) == 0.5


def test_band_shape_targets_recall_at_threshold() -> None:
    bands, rows = band_shape(128, 0.8)
    assert bands * rows == 128
    assert 1 - (1 - 0.8**rows) ** bands >= 0.9
    assert (bands, rows) == (16, 8)  # 16 x 8 gives 0.947, 8 x 16 only 0.20
    assert band_shape(128, 1.0) == (1, 128)


def test_exact_duplicates_use_normalised_text_and_keep_first(tmp_path: Path) -> None:
    rows = [
        {"id": 1, "text": "The quick brown fox jumps over the lazy dog today."},
        {"id": 2, "text": "  the QUICK  brown fox\njumps over the lazy dog today. "},
        {"id": 3, "text": "A completely different sentence about astronomy and stars."},
    ]
    kept, report = run(tmp_path, rows)
    assert [r["id"] for r in kept] == [1, 3]
    assert report["counts"]["removed"]["exact_duplicate"] == 1
    (example,) = report["examples"]["exact_duplicate"]
    assert example["line"] == 2
    assert example["duplicate_of"] == 1


def test_fullwidth_variant_is_an_exact_duplicate_and_chinese_is_retained(tmp_path: Path) -> None:
    zh = f"今天天气很好{COMMA}我们都去公园散步{COMMA}然后在湖边吃午饭{STOP}"
    tail = f"年的春天{COMMA}我们在北京的公园里散步{COMMA}看到了很多盛开的花{STOP}"
    fullwidth = "\uff12\uff10\uff12\uff14" + tail  # NFKC turns the digits and commas to ASCII
    ascii_form = "2024" + tail
    rows = [{"text": zh}, {"text": fullwidth}, {"text": ascii_form}]
    kept, report = run(tmp_path, rows)
    assert [r["text"] for r in kept] == [zh, fullwidth]
    assert report["counts"]["removed"] == {
        "quality": 0,
        "exact_duplicate": 1,
        "near_duplicate": 0,
        "contamination": 0,
    }
    # kept rows are copied byte for byte (json.dumps escaped the Chinese as \uXXXX)
    source_lines = (tmp_path / "in.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    assert (tmp_path / "out.jsonl").read_text(encoding="utf-8") == "".join(source_lines[:2])


def test_near_duplicate_pair_removed_distinct_similar_document_kept(tmp_path: Path) -> None:
    base = random_doc(1)
    words = base.split()
    near = " ".join([*words[:30], "replaced", *words[31:]])  # one word changed: Jaccard ~0.95
    half = " ".join([*words[:30], *random_doc(2, 30).split()])  # half shared: Jaccard ~0.33
    other = random_doc(3)
    kept, report = run(tmp_path, [{"text": t} for t in (base, near, half, other)])
    assert [r["text"] for r in kept] == [base, half, other]
    assert report["counts"]["removed"]["near_duplicate"] == 1
    (example,) = report["examples"]["near_duplicate"]
    assert example["line"] == 2
    assert example["duplicate_of"] == 1
    assert example["jaccard"] >= 0.8


def test_jaccard_threshold_decides_near_duplicates(tmp_path: Path) -> None:
    words = random_doc(4).split()
    half = " ".join([*words[:30], *random_doc(5, 30).split()])
    rows = [{"text": " ".join(words)}, {"text": half}]
    kept, _ = run(tmp_path, rows, jaccard=0.1)  # similarity ~0.33 is now above the threshold
    assert len(kept) == 1


def test_contamination_rejects_shared_ngram_and_handles_short_documents(tmp_path: Path) -> None:
    reference = [
        {"text": BETA},
        {"text": "what is the capital of France"},  # 6 tokens < ngram: matched whole
        {"text": "hi"},  # below min_ref_tokens: skipped and counted
    ]
    leaked = "A page quoting the benchmark: gamma delta epsilon zeta eta theta iota kappa, more."
    seven = "gamma delta epsilon zeta eta theta iota then something else entirely different here."
    short_leak = "Question: what is the capital of France?"  # 7 tokens, fewer than ngram=8
    short_clean = "Short row with only six words"
    rows = [{"text": t} for t in (leaked, seven, short_leak, short_clean)]
    kept, report = run(tmp_path, rows, reference=reference, ngram=8)
    assert [r["text"] for r in kept] == [seven, short_clean]  # 7 shared tokens < 8: kept
    assert report["counts"]["removed"]["contamination"] == 2
    ref = report["reference"]
    assert (ref["rows"], ref["rows_skipped_too_short"], ref["rows_hit"]) == (3, 1, 2)
    assert ref["ngram_lengths"] == [6, 8]
    assert ref["sha256"] == hashlib.sha256((tmp_path / "ref.jsonl").read_bytes()).hexdigest()
    first, second = report["examples"]["contamination"]
    assert (first["line"], first["reference_lines"]) == (1, [1])
    assert first["shared_ngram"].startswith("gamma delta")
    assert (second["line"], second["reference_lines"]) == (3, [2])


def test_contamination_example_count_is_bounded(tmp_path: Path) -> None:
    rows = [{"text": f"{random_doc(n, 20)} {BETA}"} for n in range(10)]
    kept, report = run(tmp_path, rows, reference=[{"text": BETA}], max_examples=2)
    assert kept == []
    assert report["counts"]["removed"]["contamination"] == 10
    assert len(report["examples"]["contamination"]) == 2


def test_quality_filters_report_one_reason_each(tmp_path: Path) -> None:
    rows = [
        {"text": "too short"},
        {"text": "!!!!!!!!!!!!!!!!!!!!!!!!!! okay"},
        {"text": "buy now " * 12},
        {"text": "★☆★☆★☆★☆★☆★☆★☆ abc def ghi jkl"},
        {"text": "This is a perfectly ordinary sentence about gardens and rain."},
    ]
    kept, report = run(tmp_path, rows)
    assert len(kept) == 1
    assert report["counts"]["quality_reasons"] == {
        "too_short": 1,
        "non_text": 1,
        "repeated_chars": 1,
        "repeated_words": 1,
    }
    assert report["counts"]["removed"]["quality"] == 4
    assert [e["reason"] for e in report["examples"]["quality"]] == [
        "too_short",
        "repeated_chars",
        "repeated_words",
        "non_text",
    ]


def test_removal_is_counted_once_in_stage_order(tmp_path: Path) -> None:
    # exact copy of a row that also leaks: the first copy is contamination, the second is exact
    leak = f"Intro words: {BETA}."
    rows = [{"text": leak}, {"text": leak}, {"text": "x"}]
    kept, report = run(tmp_path, rows, reference=[{"text": BETA}])
    assert kept == []
    assert report["counts"]["removed"] == {
        "quality": 1,
        "exact_duplicate": 1,
        "near_duplicate": 0,
        "contamination": 1,
    }
    stages = ["quality", "exact_duplicate", "near_duplicate", "contamination"]
    assert report["stage_order"] == stages


def test_examples_are_bounded(tmp_path: Path) -> None:
    rows = [{"text": "The same ordinary sentence repeated many times."}] * 12
    kept, report = run(tmp_path, rows, max_examples=3)
    assert len(kept) == 1
    assert report["counts"]["removed"]["exact_duplicate"] == 11
    assert len(report["examples"]["exact_duplicate"]) == 3


def test_report_records_provenance_and_run_is_deterministic(tmp_path: Path) -> None:
    rows = [{"text": random_doc(n)} for n in range(5)]
    rows.append({"text": ""})  # quality
    src, out, rep = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    write_jsonl(src, rows)
    with src.open("a", encoding="utf-8") as fh:
        fh.write("\n")  # a blank line is skipped and counted, never copied
    cfg = CleanConfig(seed=7, min_chars=10, jaccard=0.7, ngram=5)
    report = clean_jsonl(src, out, rep, config=cfg)
    first = (out.read_bytes(), rep.read_bytes())
    clean_jsonl(src, out, rep, config=cfg)
    assert (out.read_bytes(), rep.read_bytes()) == first  # no timestamps, no process hashing
    assert report["parameters"]["seed"] == 7
    assert report["parameters"]["jaccard"] == 0.7
    lsh = report["parameters"]["lsh"]
    assert lsh["bands"] * lsh["rows_per_band"] == 128
    assert report["input"]["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert report["output"]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert report["input"]["blank_lines"] == 1
    counts = report["counts"]
    assert counts["rows_read"] == 6
    assert counts["kept"] + sum(counts["removed"].values()) == counts["rows_read"] == 6
    assert report["reference"] is None
    assert report["license"]["status"] == "not_assessed"
    assert "semantics" in report
    assert "6 rows read, 5 kept" in format_summary(report)


def test_license_values_are_counted_never_declared_safe(tmp_path: Path) -> None:
    rows = [
        {"text": random_doc(1), "license": "MIT"},
        {"text": random_doc(2), "license": "MIT"},
        {"text": random_doc(3)},
        {"text": random_doc(4), "license": None},
    ]
    _, report = run(tmp_path, rows, license_field="license")
    assert report["license"]["status"] == "unverified"
    assert report["license"]["recorded_values"] == {"<missing>": 2, "MIT": 2}


def test_lone_surrogate_escape_does_not_crash(tmp_path: Path) -> None:
    rows = [{"text": "broken \ud800 surrogate in an otherwise ordinary sentence."}]
    kept, report = run(tmp_path, rows)
    assert len(kept) == 1
    assert report["counts"]["kept"] == 1


def test_invalid_row_reports_line_and_leaves_files_untouched(tmp_path: Path) -> None:
    src, out, rep = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "report.json"
    good = json.dumps({"text": random_doc(1)})
    src.write_text(f"{good}\n{{not json\n{good}\n", encoding="utf-8")
    before = src.read_bytes()
    out.write_text("OLD\n", encoding="utf-8")
    with pytest.raises(HygieneError, match=r"in\.jsonl:2: invalid JSON"):
        clean_jsonl(src, out, rep)
    assert src.read_bytes() == before
    assert out.read_text(encoding="utf-8") == "OLD\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.jsonl", "out.jsonl"]  # no temp files


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('{"body": "x"}', r"in\.jsonl:1: field 'text' missing"),
        ('{"text": 5}', r"in\.jsonl:1: field 'text' is int"),
        ("[1, 2]", r"in\.jsonl:1: row is list"),
    ],
)
def test_row_shape_errors_are_line_numbered(tmp_path: Path, line: str, message: str) -> None:
    src = tmp_path / "in.jsonl"
    src.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(HygieneError, match=message):
        clean_jsonl(src, tmp_path / "out.jsonl", tmp_path / "report.json")
    assert not (tmp_path / "out.jsonl").exists()


def test_reference_row_errors_are_line_numbered(tmp_path: Path) -> None:
    src, ref = tmp_path / "in.jsonl", tmp_path / "ref.jsonl"
    write_jsonl(src, [{"text": random_doc(1)}])
    ref.write_text('{"text": "fine reference row here"}\n{oops\n', encoding="utf-8")
    with pytest.raises(HygieneError, match=r"ref\.jsonl:2: invalid JSON"):
        clean_jsonl(src, tmp_path / "out.jsonl", tmp_path / "report.json", reference_path=ref)


def test_output_may_not_overwrite_an_input(tmp_path: Path) -> None:
    src, ref = tmp_path / "in.jsonl", tmp_path / "ref.jsonl"
    write_jsonl(src, [{"text": random_doc(1)}])
    write_jsonl(ref, [{"text": random_doc(2)}])
    before = (src.read_bytes(), ref.read_bytes())
    for out, rep in [
        (src, tmp_path / "r.json"),  # output == input
        (tmp_path / "o.jsonl", src),  # report == input
        (ref, tmp_path / "r.json"),  # output == reference
        (tmp_path / "o.jsonl", ref),  # report == reference
        (tmp_path / "same", tmp_path / "same"),  # output == report
    ]:
        with pytest.raises(HygieneError, match="same file"):
            clean_jsonl(src, out, rep, reference_path=ref)
    assert (src.read_bytes(), ref.read_bytes()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.jsonl", "ref.jsonl"]


def test_missing_input_and_bad_config(tmp_path: Path) -> None:
    with pytest.raises(HygieneError, match="not found"):
        clean_jsonl(tmp_path / "nope.jsonl", tmp_path / "o.jsonl", tmp_path / "r.json")
    src = tmp_path / "in.jsonl"
    write_jsonl(src, [{"text": random_doc(1)}])
    bad = CleanConfig(jaccard=0.0)
    with pytest.raises(HygieneError, match="jaccard"):
        clean_jsonl(src, tmp_path / "o.jsonl", tmp_path / "r.json", config=bad)
