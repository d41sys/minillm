"""Data hygiene for JSONL text corpora: quality filter, exact and near dedup, decontamination.

`clean_jsonl` streams one JSONL file and applies four stages in a fixed order: quality filter,
exact duplicates, near duplicates (MinHash + LSH, verified with the true Jaccard similarity), then
n-gram contamination against a reference JSONL (for example a benchmark test set). A row is
removed by the first stage that rejects it. Kept rows are written verbatim. A JSON report records
the parameters, the SHA-256 of every input, the counts per stage and a few bounded examples.

Everything is deterministic: no process-salted `hash()`, no global RNG, no timestamps.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import unicodedata
from array import array
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import numpy as np
import numpy.typing as npt

SCHEMA = "minillm.data.dataset-clean/1"
STAGES = ("quality", "exact_duplicate", "near_duplicate", "contamination")
QUALITY_REASONS = ("too_short", "non_text", "repeated_chars", "repeated_words")

_PRIME = (1 << 32) - 5  # largest prime below 2**32; products of two residues fit in uint64
_CHUNK = 2048  # shingles hashed per numpy block: 2048 x num_perm x 8 bytes
_RUN = re.compile(r"(.)\1{4,}", re.DOTALL)  # a character repeated 5 or more times in a row
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_WORD = re.compile(rf"[{_CJK}]|[^\W_{_CJK}]+")
_MIN_WORDS = 10  # below this many word tokens the repeated-word check is not evaluated
_PREVIEW = 80
_MAX_LICENSE_VALUES = 50
_CACHE = 64  # shingle sets of kept documents re-read during near-dup verification

SEMANTICS = {
    "normalisation": (
        "text = NFKC(field), then casefold, then every whitespace run becomes one space, "
        "stripped. Every stage below sees this string, so case, width variants (fullwidth "
        "digits and letters) and spacing differences do not matter."
    ),
    "quality": (
        "First failing rule wins, in this order. too_short: fewer than min_chars code points. "
        "non_text: share of non-space characters whose Unicode general category starts with S "
        "(symbols, including emoji) or C (control, format, surrogate, private use, unassigned) "
        "is above max_non_text. repeated_chars: share of characters inside runs of 5 or more "
        "identical characters is above max_repeat_char. repeated_words: with at least 10 word "
        "tokens, 1 - distinct/total over word 3-grams is above max_repeat_word."
    ),
    "word_tokens": (
        "A token is one CJK ideograph, kana or hangul syllable, or a maximal run of other "
        "letters/digits (underscore and punctuation separate tokens and are dropped)."
    ),
    "exact_duplicate": (
        "SHA-256 of the UTF-8 normalised text equals that of an earlier row that passed the "
        "quality filter; the first such row is kept."
    ),
    "near_duplicate": (
        "Character shingles of the normalised text (length `shingle`, the whole text if it is "
        "shorter). MinHash with num_perm affine hashes mod 2**32-5, seeded by `seed`, split into "
        "LSH bands only to find candidates. A candidate is removed only if the exact Jaccard "
        "similarity of the two shingle sets is >= jaccard. Compared against kept rows only, "
        "first row wins, not transitive clustering; similarity below jaccard is retained."
    ),
    "contamination": (
        "Word tokens of each reference row are cut into n-grams of `ngram` tokens (a reference "
        "row with fewer tokens, but at least min(min_ref_tokens, ngram), uses its whole token "
        "sequence as one n-gram; shorter rows are skipped and counted). A training row sharing "
        "any n-gram with any reference row is removed. N-grams are compared by 64-bit BLAKE2b "
        "hash. Only rows that reached this stage are tested, so duplicates already removed are "
        "not counted. Verbatim overlap only: paraphrase and translation are not detected."
    ),
    "order": (
        "quality, exact_duplicate, near_duplicate, contamination; a removed row is counted "
        "once, under the first stage that rejects it. Duplicates are matched against the first "
        "earlier row that passed the previous stages, even if that row is removed later."
    ),
    "license": (
        "Licences are never assessed. The report never states that data is licensed or safe to "
        "train on; if license_field is set it only counts the values recorded in the source."
    ),
}


class HygieneError(ValueError):
    """Bad configuration, unusable paths, or a malformed input row."""


@dataclass(frozen=True)
class CleanConfig:
    field: str = "text"  # JSONL key holding the text, for input and reference
    min_chars: int = 20
    max_repeat_char: float = 0.3
    max_repeat_word: float = 0.5
    max_non_text: float = 0.3
    jaccard: float = 0.8  # near-duplicate threshold on character-shingle Jaccard
    shingle: int = 5  # characters per shingle
    num_perm: int = 128  # MinHash permutations
    ngram: int = 8  # word tokens per contamination n-gram
    min_ref_tokens: int = 4
    seed: int = 0
    max_examples: int = 5  # per stage in the report
    license_field: str | None = None

    def validate(self) -> None:
        if not self.field:
            raise HygieneError("field must be a non-empty key")
        for name in ("max_repeat_char", "max_repeat_word", "max_non_text"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise HygieneError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if not 0.0 < self.jaccard <= 1.0:
            raise HygieneError(f"jaccard must be in (0, 1], got {self.jaccard}")
        for name in ("shingle", "num_perm", "ngram", "min_ref_tokens"):
            if getattr(self, name) < 1:
                raise HygieneError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.min_chars < 0 or self.max_examples < 0 or self.seed < 0:
            raise HygieneError("min_chars, max_examples and seed must be >= 0")


# --- text primitives ------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """NFKC, casefold, collapse whitespace; the single comparison form used by every stage."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def word_tokens(text: str) -> list[str]:
    """Tokens of an already normalised text: one per CJK character, else letter/digit runs."""
    return _WORD.findall(text)


def shingles(text: str, size: int) -> set[str]:
    """Character shingles of `size`; a text shorter than that is its own single shingle."""
    if len(text) <= size:
        return {text}
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def jaccard(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 1.0


def _b(text: str) -> bytes:
    return text.encode("utf-8", "surrogatepass")  # JSON "\ud800" escapes yield lone surrogates


def _hash32(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(_b(text), digest_size=4).digest(), "little")


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(_b(text), digest_size=8).digest(), "little")


def _preview(text: str, limit: int = _PREVIEW) -> str:
    """Truncated text that is always valid UTF-8 (lone surrogates become '?')."""
    return text[:limit].encode("utf-8", "replace").decode("utf-8")


# --- quality filter ---------------------------------------------------------------------------


def non_text_fraction(text: str) -> float:
    """Share of non-space characters in Unicode categories S* or C*."""
    total = bad = 0
    for ch in text:
        if ch == " ":
            continue
        total += 1
        if not ch.isalnum() and unicodedata.category(ch)[0] in "SC":
            bad += 1
    return bad / total if total else 0.0


def repeated_char_fraction(text: str) -> float:
    """Share of characters inside runs of 5 or more identical characters."""
    if not text:
        return 0.0
    return sum(len(m.group()) for m in _RUN.finditer(text)) / len(text)


def repeated_word_fraction(tokens: list[str]) -> float:
    """1 - distinct/total over word 3-grams; 0 below 10 tokens (too short to judge)."""
    if len(tokens) < _MIN_WORDS:
        return 0.0
    grams = list(zip(tokens, tokens[1:], tokens[2:], strict=False))
    return 1.0 - len(set(grams)) / len(grams)


def quality_reason(text: str, tokens: list[str], cfg: CleanConfig) -> str | None:
    """Name of the first failed quality rule for a normalised text, or None."""
    if len(text) < cfg.min_chars:
        return "too_short"
    if non_text_fraction(text) > cfg.max_non_text:
        return "non_text"
    if repeated_char_fraction(text) > cfg.max_repeat_char:
        return "repeated_chars"
    if repeated_word_fraction(tokens) > cfg.max_repeat_word:
        return "repeated_words"
    return None


# --- MinHash + LSH ----------------------------------------------------------------------------


def band_shape(num_perm: int, threshold: float, recall: float = 0.9) -> tuple[int, int]:
    """(bands, rows) with bands * rows == num_perm: the most rows per band whose candidate
    probability 1-(1-J^r)^b at J=threshold is at least `recall` (fewer candidates to verify)."""
    for rows in range(num_perm, 0, -1):
        if num_perm % rows:
            continue
        bands = num_perm // rows
        if 1.0 - (1.0 - threshold**rows) ** bands >= recall:
            return bands, rows
    return num_perm, 1


_Perm = npt.NDArray[np.uint64]


def _permutations(seed: int, num_perm: int) -> tuple[_Perm, _Perm]:
    a = np.empty(num_perm, dtype=np.uint64)
    b = np.empty(num_perm, dtype=np.uint64)
    for i in range(num_perm):  # BLAKE2b, not numpy's RNG, so the stream never changes
        d = hashlib.blake2b(f"{seed}:{i}".encode(), digest_size=16).digest()
        a[i] = int.from_bytes(d[:8], "little") % (_PRIME - 1) + 1
        b[i] = int.from_bytes(d[8:], "little") % _PRIME
    return a, b


class _NearIndex:
    """LSH tables over kept documents. Texts are not stored: a candidate's text is re-read from
    the input file by byte offset, and only for candidates that share an LSH band."""

    def __init__(self, cfg: CleanConfig, handle: BinaryIO, path: Path) -> None:
        self._cfg = cfg
        self._handle = handle
        self._path = path
        self.bands, self.rows = band_shape(cfg.num_perm, cfg.jaccard)
        self._a, self._b = _permutations(cfg.seed, cfg.num_perm)
        self._tables: list[dict[bytes, list[int]]] = [{} for _ in range(self.bands)]
        self._offsets = array("Q")
        self._lines = array("Q")
        self._cache: dict[int, frozenset[str]] = {}
        self.pairs = 0
        self.below_threshold = 0

    def keys(self, shingle_set: set[str]) -> list[bytes]:
        x = np.fromiter((_hash32(s) for s in shingle_set), dtype=np.uint64, count=len(shingle_set))
        sig = np.full(self._cfg.num_perm, _PRIME, dtype=np.uint64)
        prime = np.uint64(_PRIME)
        for start in range(0, len(x), _CHUNK):
            block = x[start : start + _CHUNK, None]
            np.minimum(sig, ((block * self._a + self._b) % prime).min(axis=0), out=sig)
        flat = sig.astype(np.uint32).tobytes()
        step = self.rows * 4
        return [flat[i * step : (i + 1) * step] for i in range(self.bands)]

    def find(self, keys: list[bytes], shingle_set: set[str]) -> tuple[int, float] | None:
        """(line of the kept row, Jaccard) of the first candidate at or above the threshold."""
        cands = sorted({i for t, k in zip(self._tables, keys, strict=True) for i in t.get(k, ())})
        for i in cands:
            self.pairs += 1
            sim = jaccard(shingle_set, self._shingles_of(i))
            if sim >= self._cfg.jaccard:
                return int(self._lines[i]), sim
            self.below_threshold += 1
        return None

    def add(self, keys: list[bytes], offset: int, line: int) -> None:
        ident = len(self._lines)
        self._offsets.append(offset)
        self._lines.append(line)
        for table, key in zip(self._tables, keys, strict=True):
            table.setdefault(key, []).append(ident)

    def _shingles_of(self, ident: int) -> frozenset[str]:
        cached = self._cache.get(ident)
        if cached is None:
            line = int(self._lines[ident])
            self._handle.seek(self._offsets[ident])
            _, text = _parse_row(self._handle.readline(), line, self._path, self._cfg.field)
            cached = frozenset(shingles(normalize_text(text), self._cfg.shingle))
            if len(self._cache) >= _CACHE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[ident] = cached
        return cached


# --- JSONL ------------------------------------------------------------------------------------


class _Row(NamedTuple):
    lineno: int
    offset: int
    raw: bytes
    obj: dict[str, Any] | None  # None for a blank line
    text: str | None


def _parse_row(raw: bytes, lineno: int, path: Path, field: str) -> tuple[dict[str, Any], str]:
    try:
        obj = json.loads(raw)
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise HygieneError(f"{path}:{lineno}: invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise HygieneError(f"{path}:{lineno}: row is {type(obj).__name__}, expected an object")
    text = obj.get(field)
    if not isinstance(text, str):
        what = "missing" if field not in obj else f"is {type(text).__name__}, not a string"
        raise HygieneError(f"{path}:{lineno}: field {field!r} {what}")
    return obj, text


def _iter_rows(fh: BinaryIO, path: Path, field: str) -> Iterator[_Row]:
    offset = 0
    for lineno, raw in enumerate(fh, start=1):
        start, offset = offset, offset + len(raw)
        if not raw.strip():
            yield _Row(lineno, start, raw, None, None)
        else:
            obj, text = _parse_row(raw, lineno, path, field)
            yield _Row(lineno, start, raw, obj, text)


# --- contamination ----------------------------------------------------------------------------


@dataclass
class _Reference:
    path: Path
    sha256: str
    rows: int
    blank_lines: int
    skipped_short: int
    tables: dict[int, dict[int, int]]  # n-gram length -> {hash: first reference line}

    def hits(self, tokens: list[str]) -> tuple[set[int], str]:
        """Reference lines sharing an n-gram with `tokens`, and the first shared n-gram."""
        lines: set[int] = set()
        first = ""
        for length, table in self.tables.items():
            for i in range(len(tokens) - length + 1):
                gram = " ".join(tokens[i : i + length])
                line = table.get(_hash64(gram))
                if line is not None:
                    lines.add(line)
                    first = first or gram
        return lines, first


def _load_reference(path: Path, cfg: CleanConfig) -> _Reference:
    digest = hashlib.sha256()
    tables: dict[int, dict[int, int]] = {}
    rows = blank = skipped = 0
    floor = min(cfg.min_ref_tokens, cfg.ngram)
    with path.open("rb") as fh:
        for row in _iter_rows(fh, path, cfg.field):
            digest.update(row.raw)
            if row.text is None:
                blank += 1
                continue
            rows += 1
            tokens = word_tokens(normalize_text(row.text))
            if len(tokens) < floor:
                skipped += 1
                continue
            length = min(cfg.ngram, len(tokens))
            table = tables.setdefault(length, {})
            for i in range(len(tokens) - length + 1):
                table.setdefault(_hash64(" ".join(tokens[i : i + length])), row.lineno)
    return _Reference(path, digest.hexdigest(), rows, blank, skipped, tables)


# --- paths and atomic output ------------------------------------------------------------------


def _same_path(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def _check_paths(inp: Path, out: Path, rep: Path, ref: Path | None) -> None:
    for name, p in (("input", inp), ("reference", ref)):
        if p is not None and not p.is_file():
            raise HygieneError(f"{name} file not found: {p}")
    pairs = [
        ("input", inp, "output", out),
        ("input", inp, "report", rep),
        ("output", out, "report", rep),
    ]
    if ref is not None:
        pairs += [("reference", ref, "output", out), ("reference", ref, "report", rep)]
    for n1, p1, n2, p2 in pairs:
        if _same_path(p1, p2):
            raise HygieneError(f"{n1} and {n2} are the same file ({p1}); refusing to overwrite")
    for name, p in (("output", out), ("report", rep)):
        if p.is_dir():
            raise HygieneError(f"{name} path is a directory: {p}")


def _open_tmp(target: Path) -> tuple[Path, BinaryIO]:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    return tmp, tmp.open("xb")


def _commit(tmp: Path, fh: BinaryIO, target: Path) -> None:
    fh.flush()
    os.fsync(fh.fileno())
    fh.close()
    os.replace(tmp, target)


# --- pipeline ---------------------------------------------------------------------------------


def clean_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    *,
    reference_path: str | Path | None = None,
    config: CleanConfig | None = None,
) -> dict[str, Any]:
    """Clean `input_path` into `output_path` and write a provenance report; return the report.

    Raises HygieneError on a bad config, a missing file, an output that would overwrite an
    input, or a malformed row (message `path:line: ...`). On any error the input is untouched
    and the previous output and report, if any, are left as they were.
    """
    cfg = config or CleanConfig()
    cfg.validate()
    inp, out, rep = Path(input_path), Path(output_path), Path(report_path)
    ref_path = Path(reference_path) if reference_path is not None else None
    _check_paths(inp, out, rep, ref_path)
    reference = _load_reference(ref_path, cfg) if ref_path is not None else None

    removed = dict.fromkeys(STAGES, 0)
    reasons = dict.fromkeys(QUALITY_REASONS, 0)
    examples: dict[str, list[dict[str, Any]]] = {s: [] for s in STAGES}
    license_counts: dict[str, int] = {}
    exact: dict[bytes, int] = {}
    hit_lines: set[int] = set()
    in_digest, out_digest = hashlib.sha256(), hashlib.sha256()
    rows = blank = kept = 0

    def note(stage: str, **entry: Any) -> None:
        if len(examples[stage]) < cfg.max_examples:
            examples[stage].append(entry)

    out_tmp, out_fh = _open_tmp(out)
    rep_tmp: Path | None = None
    rep_fh: BinaryIO | None = None
    try:
        with inp.open("rb") as src, inp.open("rb") as seeker:
            near = _NearIndex(cfg, seeker, inp)
            for row in _iter_rows(src, inp, cfg.field):
                in_digest.update(row.raw)
                if row.obj is None or row.text is None:
                    blank += 1
                    continue
                rows += 1
                if cfg.license_field is not None:
                    _count_license(license_counts, row.obj.get(cfg.license_field))
                text = normalize_text(row.text)
                preview = _preview(text)
                tokens = word_tokens(text)

                reason = quality_reason(text, tokens, cfg)
                if reason is not None:
                    removed["quality"] += 1
                    reasons[reason] += 1
                    note("quality", line=row.lineno, reason=reason, preview=preview)
                    continue

                digest = hashlib.sha256(_b(text)).digest()
                first = exact.get(digest)
                if first is not None:
                    removed["exact_duplicate"] += 1
                    note("exact_duplicate", line=row.lineno, duplicate_of=first, preview=preview)
                    continue
                exact[digest] = row.lineno

                shingle_set = shingles(text, cfg.shingle)
                keys = near.keys(shingle_set)
                match = near.find(keys, shingle_set)
                if match is not None:
                    removed["near_duplicate"] += 1
                    note(
                        "near_duplicate",
                        line=row.lineno,
                        duplicate_of=match[0],
                        jaccard=round(match[1], 4),
                        preview=preview,
                    )
                    continue
                near.add(keys, row.offset, row.lineno)

                if reference is not None:
                    lines, gram = reference.hits(tokens)
                    if lines:
                        hit_lines |= lines
                        removed["contamination"] += 1
                        note(
                            "contamination",
                            line=row.lineno,
                            reference_lines=sorted(lines)[:5],
                            shared_ngram=_preview(gram),
                            preview=preview,
                        )
                        continue

                kept += 1
                data = row.raw if row.raw.endswith(b"\n") else row.raw + b"\n"
                out_digest.update(data)
                out_fh.write(data)

        report = _build_report(
            cfg,
            inp,
            out,
            ref_path,
            reference,
            near,
            in_digest.hexdigest(),
            out_digest.hexdigest(),
            rows,
            blank,
            kept,
            removed,
            reasons,
            examples,
            hit_lines,
            license_counts,
        )
        rep_tmp, rep_fh = _open_tmp(rep)
        rep_fh.write((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
        _commit(rep_tmp, rep_fh, rep)
        rep_fh = None
        rep_tmp = None
        # the output is replaced last, after everything that can fail has succeeded
        _commit(out_tmp, out_fh, out)
    except BaseException:
        out_fh.close()
        out_tmp.unlink(missing_ok=True)
        if rep_fh is not None:
            rep_fh.close()
        if rep_tmp is not None:
            rep_tmp.unlink(missing_ok=True)
        raise
    return report


def _count_license(counts: dict[str, int], value: object) -> None:
    key = _preview(value.strip(), 64) if isinstance(value, str) and value.strip() else "<missing>"
    if key not in counts and len(counts) >= _MAX_LICENSE_VALUES:
        key = "<other>"
    counts[key] = counts.get(key, 0) + 1


def _build_report(
    cfg: CleanConfig,
    inp: Path,
    out: Path,
    ref_path: Path | None,
    reference: _Reference | None,
    near: _NearIndex,
    in_sha: str,
    out_sha: str,
    rows: int,
    blank: int,
    kept: int,
    removed: dict[str, int],
    reasons: dict[str, int],
    examples: dict[str, list[dict[str, Any]]],
    hit_lines: set[int],
    license_counts: dict[str, int],
) -> dict[str, Any]:
    p_cand = 1.0 - (1.0 - cfg.jaccard**near.rows) ** near.bands
    ref_report: dict[str, Any] | None = None
    if reference is not None:
        ref_report = {
            "path": str(ref_path),
            "sha256": reference.sha256,
            "field": cfg.field,
            "rows": reference.rows,
            "blank_lines": reference.blank_lines,
            "rows_skipped_too_short": reference.skipped_short,
            "ngram_lengths": sorted(reference.tables),
            "distinct_ngrams": sum(len(t) for t in reference.tables.values()),
            "rows_hit": len(hit_lines),
        }
    licence: dict[str, Any] = {
        "status": "not_assessed" if cfg.license_field is None else "unverified",
        "field": cfg.license_field,
        "recorded_values": dict(sorted(license_counts.items())) if cfg.license_field else None,
        "statement": SEMANTICS["license"],
    }
    return {
        "schema": SCHEMA,
        "parameters": {
            **asdict(cfg),
            "lsh": {
                "bands": near.bands,
                "rows_per_band": near.rows,
                "candidate_probability_at_jaccard": round(p_cand, 4),
            },
        },
        "stage_order": list(STAGES),
        "input": {"path": str(inp), "sha256": in_sha, "rows": rows, "blank_lines": blank},
        "reference": ref_report,
        "output": {"path": str(out), "sha256": out_sha, "rows": kept},
        "counts": {
            "rows_read": rows,
            "kept": kept,
            "removed": removed,
            "removed_share": {s: (n / rows if rows else 0.0) for s, n in removed.items()},
            "quality_reasons": reasons,
            "near_duplicate_pairs_verified": near.pairs,
            "near_duplicate_pairs_below_threshold": near.below_threshold,
        },
        "examples": examples,
        "license": licence,
        "semantics": SEMANTICS,
    }


def format_summary(report: dict[str, Any]) -> str:
    """Short human-readable summary of a report, for the CLI."""
    c = report["counts"]
    parts = [
        f"{c['rows_read']} rows read, {c['kept']} kept",
        *(f"{s} {n} ({c['removed_share'][s]:.2%})" for s, n in c["removed"].items()),
    ]
    return "; ".join(parts)
