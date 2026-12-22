"""Automated experiment loop (issue #83): a proposer changes ONE config key per trial, a short real
training job runs on a fixed token budget, and a pre-committed rule keeps or reverts the change.

What a human fixes before trial 1 (`init_experiment`, hashed into `spec.json`): tokenizer, train
corpus, validation documents, source code (every `minillm/*.py`), token budget, per-job hard
timeout, device, seeds, search space, number of trials, alpha and the practical margin. Formal runs
also need a clean git tree: the source commit goes into the spec and is re-checked before every
trial. The loop never commits; the baseline commit is immutable and each trial's reproducibility is
its config SHA-256 plus the JSON config content in the ledger.

Files under the experiment root:

    spec.json, program.md, baseline.config.json, manifest.json    fixed protocol
    calibration.json                     measured A/A noise and MDE, written once before any trial
    runs/<config>-s<seed>/               job.json, result.json (per-document scores), model.pt
    ledger.jsonl                         baseline and calibration run rows (leaderboard format)
    arms/<arm>/trials.jsonl              one keep/discard/crash decision per trial (the truth)
    arms/<arm>/ledger.jsonl              one leaderboard row per candidate seed run
    arms/<arm>/config.json               the incumbent config, the one editable artifact
    arms/<arm>/arm.json                  the arm's proposer, fixed for all its trials
    arms/<arm>/sealed.json               final config once all N trials are done
    finalize.claim, final.json           held-out test, scored once

The incumbent is always the replay of `trials.jsonl` (baseline, then every `keep` candidate), so
keep/revert is a single appended line. `config.json` is a view of it; an edit of that file that
matches no config the loop has produced aborts the run before any training.

Metric: fixed-text bits per byte, `leaderboard.score_text` on every validation document alone,
aggregated as sum(nll) / (ln 2 * sum(bytes)). Candidate and incumbent are trained at the same seed
(same initialisation and data order) and compared over the same ordered seeds and documents.

Uncertainty and the keep rule, all numbers in bits per byte, lower is better, delta = cand - inc:

* `byte_weighted_difference` gives one seed's aggregate delta and its document-clustered SE.
  Aggregate bpb is a byte-weighted mean of document bpb, so the plain `paired_difference` of
  document bpb would estimate a different quantity. Writing R for the aggregate delta and w_j for
  document bytes, the items z_j = (w_j / mean w)(d_j - R) + R have mean exactly R and centred
  residuals (w_j / mean w)(d_j - R): the ratio-estimator linearisation. Passing them through
  `paired_difference` (with document or source clusters) yields the aggregate delta and its SE.
* Across the S seeds: mean delta and the seed SE from `paired_difference` over seed aggregates;
  the document SE from the seed-averaged per-document deltas. The decision SE is their
  quadrature sum, a deliberately conservative combination (document noise also sits inside each
  seed delta).
* `calibrate` measures noise with a genuine A/A: the baseline config trained at K pairs of
  different, disjoint seeds. SD of the pair differences, divided by sqrt(S), is the null SE of an
  S-seed mean delta; MDE = (1.96 + 0.84) * that. The A/A shifts seeds, so it is an upper-ish
  bound on same-seed-paired noise [INFERENCE]. A same-seed repeat records whether training is
  bit-reproducible on this device: an exact 0 is possible and is NOT an uncertainty model, which
  is why the rule also has a pre-committed practical margin that is separate from the MDE.
* Keep iff the trial finished, every seed delta < 0, -mean delta >= max(MDE, margin) and the
  one-sided bound mean + t(1 - alpha/N, S - 1) * SE < 0 (Bonferroni over the N trials, Student-t
  quantile with S - 1 degrees of freedom, `stats.t_quantile`; with 4 seeds it is 3.18 at the
  two-sided 5% level where the normal gives 1.96). The SE combines a seed-level and a document-level
  term, so the t reference is an approximation and the held-out test is the backstop. A
  candidate identical to the incumbent is discarded without training. The no-op control retrains
  the incumbent at fresh shadow seeds; it is always discarded and its `would_accept` rate measures
  the rule's false-accept rate.

Held-out test: `finalize` is the only code that reads it. It needs sealed agent and random arms,
claims `finalize.claim` with O_EXCL before scoring, scores baseline/agent/random(/noop) final
models once, and writes `final.json`. Proposers, trials and ledgers never contain test inputs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch

import minillm
from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import create_dataloader
from minillm.eval.leaderboard import append_record, score_text
from minillm.eval.stats import Z_ALPHA, Z_POWER, PairedDifference, paired_difference, t_quantile
from minillm.models.model import LLMConfig, LLMModel
from minillm.posttrain.cai import JudgeError, OllamaChat
from minillm.train.manifest import build_manifest, file_sha256, git_state, write_manifest
from minillm.train.train import get_device, load_model, save_checkpoint, train

ARMS = ("agent", "random", "noop")
SCHEMA: dict[str, type] = {
    "learning_rate": float,
    "weight_decay": float,
    "grad_clip": float,
    "warmup_frac": float,
    "min_lr_ratio": float,
    "optim": str,
    "batch_size": int,
    "grad_accum_steps": int,
    "context_length": int,
    "d_model": int,
    "num_layers": int,
    "num_heads": int,
    "dropout": float,
    "pos_encoding": str,
    "norm": str,
    "mlp_type": str,
}
MAX_SEED = 10_000  # adoption seeds are below this; calibration and shadow seeds above
CALIBRATION_BASE = 10_000  # A/A pair j trains seeds 10_000 + 2j and 10_000 + 2j + 1
SHADOW_BASE = 100_000  # no-op control trial t, seed index i: 100_000 + t * S + i
EXIT_FIXED_CHANGED = 3
LN2 = math.log(2)
BOUNDARY = "per-document-nonoverlapping-eos-first-v1"
CLAIM = "finalize.claim"


class ExperimentError(RuntimeError):
    """A protocol violation or infrastructure failure: the run stops, nothing is evaluated."""


class ProposerError(ExperimentError):
    """The proposer failed. There is no fallback to random search; fix it and resume."""


class InvalidProposal(ValueError):
    """The proposal is not one allowed single-key change; the trial is recorded, never trained."""


class RunFailed(RuntimeError):
    """One training job crashed, timed out or returned an invalid score: recorded as null."""

    def __init__(self, message: str, timed_out: bool = False) -> None:
        super().__init__(message)
        self.timed_out = timed_out


Runner = Callable[[dict[str, Any], float], dict[str, Any]]


# --- hashing and json ------------------------------------------------------------------------


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha_json(obj: Any) -> str:
    return hashlib.sha256(_canon(obj).encode()).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _append_line(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(_canon(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except ValueError as err:
            raise ExperimentError(f"{path}:{n} is not valid JSON (torn write?): {err}") from err
    return rows


def code_sha256() -> str:
    """Hash of every Python file of the installed minillm package (path and bytes)."""
    base = Path(minillm.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(base.rglob("*.py")):
        digest.update(str(path.relative_to(base)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


# --- config ----------------------------------------------------------------------------------


def normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Exactly the keys of `SCHEMA` with their types (ints accepted for floats, bools never)."""
    missing, extra = set(SCHEMA) - set(config), set(config) - set(SCHEMA)
    if missing or extra:
        raise ValueError(f"config keys: missing {sorted(missing)}, unknown {sorted(extra)}")
    out: dict[str, Any] = {}
    for key, kind in SCHEMA.items():
        value = config[key]
        ok = isinstance(value, (int, float)) if kind is float else isinstance(value, kind)
        if isinstance(value, bool) or not ok:
            raise ValueError(f"{key} must be {kind.__name__}, got {value!r}")
        out[key] = float(value) if kind is float else value
        if kind is float and not math.isfinite(out[key]):
            raise ValueError(f"{key} must be finite")
    return out


def config_sha(config: Mapping[str, Any]) -> str:
    return sha_json(dict(config))


def validate_config(
    config: Mapping[str, Any], budget_tokens: int, eval_context_length: int
) -> dict[str, Any]:
    """Normalised config, or ValueError when it cannot be trained within the fixed token budget."""
    c = normalize_config(config)
    if c["optim"] not in ("adamw", "muon"):
        raise ValueError(f"optim must be adamw or muon, got {c['optim']!r}")
    for key in ("learning_rate", "weight_decay", "grad_clip", "dropout"):
        if c[key] < 0:
            raise ValueError(f"{key} must be >= 0")
    if c["dropout"] >= 1 or not 0 <= c["warmup_frac"] < 1 or not 0 <= c["min_lr_ratio"] <= 1:
        raise ValueError("need dropout < 1, warmup_frac in [0, 1) and min_lr_ratio in [0, 1]")
    for key, kind in SCHEMA.items():
        if kind is int and c[key] < 1:
            raise ValueError(f"{key} must be >= 1")
    LLMConfig(  # raises ValueError for heads/width/encoding/norm/mlp mismatches
        vocab_size=2, context_length=c["context_length"], d_model=c["d_model"],
        num_layers=c["num_layers"], num_heads=c["num_heads"], dropout=c["dropout"],
        pos_encoding=c["pos_encoding"], norm=c["norm"], mlp_type=c["mlp_type"],
    )  # fmt: skip
    per_step = c["batch_size"] * c["grad_accum_steps"] * c["context_length"]
    if budget_tokens % per_step:
        raise ValueError(f"{per_step} tokens per step does not divide the budget {budget_tokens}")
    if c["context_length"] < eval_context_length:
        raise ValueError(f"context_length below the evaluation window {eval_context_length}")
    return c


def _check_config(spec: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    b = spec["budget"]
    return validate_config(config, b["tokens"], b["eval_context_length"])


def validate_proposal(
    spec: Mapping[str, Any], config: Mapping[str, Any], proposal: Mapping[str, Any]
) -> dict[str, Any]:
    """The config with exactly one allowed key set to one allowed value; else InvalidProposal."""
    if not isinstance(proposal, Mapping) or not {"key", "value"} <= set(proposal):
        raise InvalidProposal('reply must be an object with "key" and "value"')
    if set(proposal) - {"key", "value", "rationale"}:
        raise InvalidProposal("only one key change per trial: unknown fields in the reply")
    key, value = proposal["key"], proposal["value"]
    space = spec["search_space"]
    if not isinstance(key, str) or key not in space:
        raise InvalidProposal(f"key {key!r} is not in the search space {sorted(space)}")
    candidate = {**config, key: value}
    try:
        candidate = _check_config(spec, candidate)
    except ValueError as err:
        raise InvalidProposal(str(err)) from err
    if candidate[key] not in space[key]:
        raise InvalidProposal(f"{key}={value!r} is not among the allowed values {space[key]}")
    return candidate


# --- documents -------------------------------------------------------------------------------


def parse_docs(text: str, max_docs: int, max_doc_bytes: int) -> list[dict[str, str]]:
    """JSONL rows {"id", "text", optional "cluster"}: bounded, unique ids, >= 2 clusters."""
    docs: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ExperimentError("each document needs a string id")
        body = row.get("text")
        if not isinstance(body, str) or not body:
            raise ExperimentError(f"document {row['id']!r} has no text")
        if len(body.encode()) > max_doc_bytes:
            raise ExperimentError(f"document {row['id']!r} exceeds {max_doc_bytes} bytes")
        cluster = row.get("cluster", row["id"])
        docs.append({"id": row["id"], "text": body, "cluster": str(cluster)})
    if not 2 <= len(docs) <= max_docs:
        raise ExperimentError(f"need 2..{max_docs} documents, found {len(docs)}")
    if len({d["id"] for d in docs}) != len(docs):
        raise ExperimentError("document ids must be unique")
    if len({d["cluster"] for d in docs}) < 2:
        raise ExperimentError("need at least 2 clusters for a clustered standard error")
    return docs


def load_docs(path: str | Path, max_docs: int, max_doc_bytes: int) -> list[dict[str, str]]:
    return parse_docs(Path(path).read_text(encoding="utf-8"), max_docs, max_doc_bytes)


def _doc_meta(docs: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    return {
        "docs": [
            {"id": d["id"], "cluster": d["cluster"], "bytes": len(d["text"].encode())} for d in docs
        ]
    }


# --- spec ------------------------------------------------------------------------------------


def init_experiment(
    root: str | Path,
    *,
    config: Mapping[str, Any],
    program: str | Path,
    tokenizer: str | Path,
    train_corpus: str | Path,
    validation: str | Path,
    budget_tokens: int,
    search_space: Mapping[str, Sequence[Any]],
    n_trials: int,
    practical_margin_bpb: float,
    seeds: Sequence[int] = (0, 1, 2, 3),
    alpha: float = 0.05,
    calibration_pairs: int = 6,
    timeout_seconds: float = 600.0,
    eval_context_length: int | None = None,
    eval_batch_size: int = 8,
    device: str = "auto",
    max_docs: int = 256,
    max_doc_bytes: int = 16_384,
    formal: bool = True,
) -> dict[str, Any]:
    """Freeze the protocol in `root/spec.json`. Formal runs need a clean git tree, >= 4 seeds and
    >= 4 calibration pairs; `formal=False` (smoke tests) records that no inference is supported."""
    out = Path(root)
    if (out / "spec.json").exists():
        raise ExperimentError(f"{out / 'spec.json'} exists: the protocol is never overwritten")
    seeds = list(seeds)
    need = 4 if formal else 2
    if (
        len(seeds) < need
        or len(set(seeds)) != len(seeds)
        or not all(isinstance(s, int) and 0 <= s < MAX_SEED for s in seeds)
    ):
        raise ExperimentError(f"need >= {need} distinct integer seeds in [0, {MAX_SEED})")
    if calibration_pairs < need or n_trials < 1 or not 0 < alpha < 1:
        raise ExperimentError(f"need calibration_pairs >= {need}, n_trials >= 1, 0 < alpha < 1")
    if not math.isfinite(practical_margin_bpb) or practical_margin_bpb < 0:
        raise ExperimentError("practical_margin_bpb must be finite and >= 0")
    git = git_state()
    if formal and (git["commit"] is None or git["dirty"] is not False):
        raise ExperimentError(f"a formal run needs a clean git checkout, got {git}")
    base = normalize_config(config)
    eval_ctx = eval_context_length or base["context_length"]
    limits = (budget_tokens, eval_ctx)
    validate_config(base, *limits)
    space: dict[str, list[Any]] = {}
    for key, values in search_space.items():
        if key not in SCHEMA or not values:
            raise ExperimentError(f"search space key {key!r} is unknown or has no values")
        space[key] = [normalize_config({**base, key: v})[key] for v in values]
        for v in space[key]:
            if v != base[key]:
                try:
                    validate_config({**base, key: v}, *limits)
                except ValueError as err:
                    raise ExperimentError(f"search space {key}={v!r} is invalid: {err}") from err
        if all(v == base[key] for v in space[key]):
            raise ExperimentError(f"search space {key!r} offers no change from the baseline")
    if not space:
        raise ExperimentError("empty search space")
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for name, src in (
        ("tokenizer", tokenizer),
        ("train_corpus", train_corpus),
        ("validation", validation),
    ):
        path = Path(src).resolve()
        files[name] = {"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size}
    load_docs(validation, max_docs, max_doc_bytes)  # reject unbounded or malformed documents now
    shutil.copyfile(program, out / "program.md")
    files["program"] = {
        "path": str((out / "program.md").resolve()),
        "sha256": file_sha256(out / "program.md"),
        "bytes": (out / "program.md").stat().st_size,
    }
    write_manifest(out / "baseline.config.json", base)
    spec: dict[str, Any] = {
        "version": 1,
        "formal": formal,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {"commit": git["commit"], "dirty": git["dirty"], "code_sha256": code_sha256()},
        "files": files,
        "baseline_config_sha256": config_sha(base),
        "budget": {
            "tokens": budget_tokens,
            "timeout_seconds": float(timeout_seconds),
            "eval_context_length": eval_ctx,
            "eval_batch_size": eval_batch_size,
            "device": device,
            "max_docs": max_docs,
            "max_doc_bytes": max_doc_bytes,
        },
        "seeds": seeds,
        "calibration_pairs": calibration_pairs,
        "search_space": space,
        "n_trials": n_trials,
        "alpha": alpha,
        "practical_margin_bpb": float(practical_margin_bpb),
    }
    spec["spec_sha256"] = sha_json(spec)
    write_manifest(out / "spec.json", spec)
    write_manifest(
        out / "manifest.json",
        build_manifest(
            base,
            {k: v["path"] for k, v in files.items()},
            context={"issue": 83, "spec_sha256": spec["spec_sha256"], "formal": formal},
        ),
    )
    return spec


def load_spec(root: str | Path) -> dict[str, Any]:
    path = Path(root) / "spec.json"
    if not path.is_file():
        raise ExperimentError(f"{path} not found: run `init` first")
    spec: dict[str, Any] = _read_json(path)
    body = {k: v for k, v in spec.items() if k != "spec_sha256"}
    if sha_json(body) != spec.get("spec_sha256"):
        raise ExperimentError("spec.json was edited after it was sealed")
    return spec


def verify_fixed(spec: Mapping[str, Any]) -> None:
    """Abort when any fixed artifact (data, tokenizer, program, code, formal git state) changed."""
    bad = []
    for name, f in spec["files"].items():
        path = Path(f["path"])
        if not path.is_file() or file_sha256(path) != f["sha256"]:
            bad.append(name)
    if code_sha256() != spec["source"]["code_sha256"]:
        bad.append("code")
    if spec["formal"]:
        git = git_state()
        if git["commit"] != spec["source"]["commit"] or git["dirty"] is not False:
            bad.append("git commit or dirty state")
    if bad:
        raise ExperimentError(f"fixed artifact changed: {', '.join(bad)}; nothing was evaluated")


# --- running one job -------------------------------------------------------------------------


def _kill_group(proc: subprocess.Popen[str]) -> None:
    # The child leads its own session, so its pid is its process-group id; a finished leader whose
    # orphans survive still owns the id, so the kill reaches them. Never `pkill` by name.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def run_group(
    argv: Sequence[str], timeout: float, stdin: str | None = None
) -> tuple[int, str, str, bool]:
    """Run `argv` in its own process group; (returncode, stdout, stderr, timed_out). A timeout,
    Ctrl-C or error kills the whole group, including grandchildren, and reaps the child."""
    proc = subprocess.Popen(
        list(argv),
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        try:
            out, err = proc.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            out, err = proc.communicate()
    except BaseException:
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        _kill_group(proc)
    return proc.returncode, out, err, timed_out


def _device(name: str) -> torch.device:
    return get_device() if name == "auto" else torch.device(name)


def execute_job(job: dict[str, Any]) -> dict[str, Any]:
    """Train one (config, seed) for the fixed token budget, score every validation document
    separately and write `model.pt` and `result.json` into `job["run_dir"]`. Fixed artifacts are
    re-hashed from the exact bytes read; a mismatch raises ExperimentError before any training."""
    run_dir = Path(job["run_dir"])
    raw: dict[str, bytes] = {}
    for name, f in job["files"].items():
        raw[name] = Path(f["path"]).read_bytes()
        if hashlib.sha256(raw[name]).hexdigest() != f["sha256"]:
            raise ExperimentError(f"fixed artifact changed: {name}")
    docs = parse_docs(raw["validation"].decode("utf-8"), job["max_docs"], job["max_doc_bytes"])
    seed = job["seed"]
    cfg = validate_config(job["config"], job["budget_tokens"], job["eval_context_length"])
    tok = BPETokenizer.load(job["files"]["tokenizer"]["path"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = _device(job["device"])
    per_step = cfg["batch_size"] * cfg["grad_accum_steps"] * cfg["context_length"]
    steps = job["budget_tokens"] // per_step
    # shortcut: pure-Python BPE over the whole corpus per job, so keep corpora small or pre-split.
    ids = tok.encode(raw["train_corpus"].decode("utf-8"), allow_special=True)
    model = LLMModel(
        LLMConfig(
            vocab_size=tok.vocab_size, context_length=cfg["context_length"], d_model=cfg["d_model"],
            num_layers=cfg["num_layers"], num_heads=cfg["num_heads"], dropout=cfg["dropout"],
            pos_encoding=cfg["pos_encoding"], norm=cfg["norm"], mlp_type=cfg["mlp_type"],
            use_sdpa=True,
        )
    )  # fmt: skip
    loader = create_dataloader(
        ids, cfg["context_length"], cfg["batch_size"], shuffle=True, seed=seed
    )
    scratch = run_dir / "scratch"
    t0 = time.perf_counter()
    try:
        res = train(
            model, loader, None, max_steps=steps, warmup_steps=int(cfg["warmup_frac"] * steps),
            learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
            grad_clip=cfg["grad_clip"], eval_interval=steps, checkpoint_dir=scratch,
            device=device, grad_accum_steps=cfg["grad_accum_steps"], optim=cfg["optim"],
            min_lr_ratio=cfg["min_lr_ratio"],
        )  # fmt: skip
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    train_loss = float(res["history"][-1]["train_loss"])
    scored = []
    for doc in docs:
        window, batch = job["eval_context_length"], job["eval_batch_size"]
        r = score_text(model, tok, doc["text"], window, batch, device)
        scored.append({"id": doc["id"], "cluster": doc["cluster"], "bytes": r["bytes"],
                       "tokens": r["tokens"], "nll": r["nll"], "bpb": r["bpb"]})  # fmt: skip
    nll, size = sum(d["nll"] for d in scored), sum(d["bytes"] for d in scored)
    bpb = nll / (LN2 * size)
    if not all(math.isfinite(x) for x in (bpb, train_loss, *(d["nll"] for d in scored))):
        raise RuntimeError("non-finite training loss or validation score")
    save_checkpoint(run_dir / "model.pt", model.cpu(), None, steps - 1, train_loss)
    result = {
        "job_sha256": job["job_sha256"],
        "config_sha256": job["config_sha256"],
        "seed": seed,
        "device": str(device),
        "bpb": bpb,
        "text_sha256": job["files"]["validation"]["sha256"],
        "boundary": BOUNDARY,
        "docs": scored,
        "train": {
            "steps": res["steps_run"],
            "tokens": res["tokens"],
            "train_seconds": res["train_seconds"],
            "tokens_per_second": res["tokens_per_second"],
            "final_train_loss": train_loss,
        },
        "total_seconds": time.perf_counter() - t0,
    }
    write_manifest(run_dir / "result.json", result)
    return result


def in_process_runner(job: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Run the job in this process. No hard timeout and no process-group cleanup: tests and
    debugging only. The experiment CLI always uses `subprocess_runner`."""
    return execute_job(job)


def subprocess_runner(job: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Run `python -m minillm.eval.experiment worker` in its own process group with a timeout."""
    run_dir = Path(job["run_dir"])
    argv = [sys.executable, "-m", "minillm.eval.experiment", "worker", str(run_dir / "job.json")]
    code, out, err, timed_out = run_group(argv, timeout)
    if timed_out:
        raise RunFailed(f"hard timeout after {timeout:g}s", timed_out=True)
    if code == EXIT_FIXED_CHANGED:
        raise ExperimentError(f"worker: {err.strip()[-500:]}")
    if code != 0:
        raise RunFailed(f"worker exit {code}: {(err or out).strip()[-500:]}")
    try:
        result: dict[str, Any] = _read_json(run_dir / "result.json")
    except (OSError, ValueError) as err_:
        raise RunFailed(f"worker wrote no result: {err_}") from err_
    return result


@dataclass
class _Ctx:
    root: Path
    spec: dict[str, Any]
    runner: Runner
    meta: dict[str, Any]


def _context(root: str | Path, runner: Runner | None = None) -> _Ctx:
    spec = load_spec(root)
    verify_fixed(spec)
    b, val = spec["budget"], spec["files"]["validation"]
    docs = load_docs(val["path"], b["max_docs"], b["max_doc_bytes"])
    meta = _doc_meta(docs) | {"text_sha256": val["sha256"]}
    return _Ctx(Path(root), spec, runner or subprocess_runner, meta)


def run_dir(root: Path, cfg_sha: str, seed: int, tag: str = "") -> Path:
    return root / "runs" / f"{cfg_sha[:16]}-s{seed}{'-' + tag if tag else ''}"


def _check_result(res: Mapping[str, Any], job: Mapping[str, Any], ctx: _Ctx) -> None:
    def bad(why: str) -> RunFailed:
        return RunFailed(f"invalid result: {why}")

    try:
        for key in ("job_sha256", "config_sha256", "seed"):
            if res[key] != job[key]:
                raise bad(f"{key} differs from the job")
        if res["text_sha256"] != ctx.meta["text_sha256"] or res["boundary"] != BOUNDARY:
            raise bad("scored a different text or boundary convention")
        docs, meta = res["docs"], ctx.meta["docs"]
        if [(d["id"], d["cluster"], d["bytes"]) for d in docs] != [
            (m["id"], m["cluster"], m["bytes"]) for m in meta
        ]:
            raise bad("documents differ from the validation set")
        for d in docs:
            ok = all(math.isfinite(d[k]) and d[k] >= 0 for k in ("nll", "bpb"))
            if not ok or not math.isclose(
                d["bpb"] * LN2 * d["bytes"], d["nll"], rel_tol=1e-9, abs_tol=1e-9
            ):
                raise bad(f"document {d['id']!r} has an invalid score")
        agg = sum(d["nll"] for d in docs) / (LN2 * sum(d["bytes"] for d in docs))
        if not math.isfinite(res["bpb"]) or not math.isclose(res["bpb"], agg, rel_tol=1e-9):
            raise bad("aggregate bpb is not the byte-weighted document aggregate")
        if res["train"]["tokens"] != job["budget_tokens"]:
            raise bad(f"trained {res['train']['tokens']} tokens, budget {job['budget_tokens']}")
        if not isinstance(res["device"], str):
            raise bad("device is not a string")
    except (KeyError, TypeError) as err:
        raise bad(f"missing or malformed field {err}") from err


def get_run(ctx: _Ctx, config: Mapping[str, Any], seed: int, tag: str = "") -> dict[str, Any]:
    """Result of training `config` at `seed`: reused when a valid stored one exists (training is
    a function of config, seed and spec), otherwise trained now. Raises RunFailed, never a score."""
    spec, b = ctx.spec, ctx.spec["budget"]
    sha = config_sha(config)
    path = run_dir(ctx.root, sha, seed, tag)
    job = {
        "config": dict(config), "config_sha256": sha, "seed": seed, "run_dir": str(path),
        "budget_tokens": b["tokens"], "eval_context_length": b["eval_context_length"],
        "eval_batch_size": b["eval_batch_size"], "device": b["device"],
        "max_docs": b["max_docs"], "max_doc_bytes": b["max_doc_bytes"],
        "files": {k: spec["files"][k] for k in ("tokenizer", "train_corpus", "validation")},
        "job_sha256": sha_json(
            {"spec": spec["spec_sha256"], "config": sha, "seed": seed, "tag": tag}
        ),
    }  # fmt: skip
    if (path / "result.json").is_file() and (path / "model.pt").is_file():
        stored: dict[str, Any] = _read_json(path / "result.json")
        with contextlib.suppress(RunFailed):
            _check_result(stored, job, ctx)
            return stored
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    write_manifest(path / "job.json", job)
    started = time.perf_counter()
    try:
        res = ctx.runner(job, b["timeout_seconds"])
        _check_result(res, job, ctx)
    except BaseException:
        shutil.rmtree(path, ignore_errors=True)  # a crashed job leaves no half-written run
        raise
    res["wall_seconds"] = time.perf_counter() - started
    write_manifest(path / "result.json", res)
    return res


# --- statistics ------------------------------------------------------------------------------


def byte_weighted_difference(
    arm_bpb: Sequence[float] | npt.NDArray[Any],
    base_bpb: Sequence[float] | npt.NDArray[Any],
    nbytes: Sequence[int] | npt.NDArray[Any],
    clusters: Sequence[str],
) -> PairedDifference:
    """Aggregate (byte-weighted) bpb delta of arm - baseline over documents, with a clustered SE.

    Aggregate bpb = sum(w_j bpb_j) / sum(w_j), w_j = document bytes, so its delta is
    R = sum(w_j d_j) / sum(w_j), d_j = arm_j - base_j, not the plain mean of d_j. The estimator is
    a ratio, and its linearised residuals are w_j (d_j - R) / mean(w). The items
    z_j = (w_j / mean w)(d_j - R) + R have mean exactly R and centred values equal to those
    residuals, so `paired_difference(z, 0, clusters)` returns R with the ratio-estimator SE
    (document-clustered when `clusters` groups documents of one source). Documents are treated
    as a sample of a larger population; the SE is that sampling uncertainty only.
    """
    d = np.asarray(arm_bpb, dtype=float) - np.asarray(base_bpb, dtype=float)
    w = np.asarray(nbytes, dtype=float)
    r = float((w * d).sum() / w.sum())
    z = w / w.mean() * (d - r) + r
    return paired_difference(z, np.zeros_like(z), list(clusters))


def compare(cand: Sequence[Mapping[str, Any]], inc: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Paired comparison of candidate runs against incumbent runs, index i with index i.

    `delta_bpb` is the mean over seeds of the aggregate delta; `se_seed` is the paired SE across
    seed aggregates, `se_docs` the clustered document SE of the seed-averaged per-document
    deltas, `se_total` their quadrature sum (conservative). All values are bits per byte.
    """
    if len(cand) != len(inc) or len(cand) < 2:
        raise ExperimentError("need the same number (>= 2) of candidate and incumbent runs")
    docs = cand[0]["docs"]
    nbytes, clusters = [d["bytes"] for d in docs], [d["cluster"] for d in docs]
    for c, i in zip(cand, inc, strict=True):
        if [d["id"] for d in c["docs"]] != [d["id"] for d in i["docs"]]:
            raise ExperimentError("candidate and incumbent scored different documents")
        if c["device"] != i["device"]:
            raise ExperimentError(f"mixed devices {c['device']} and {i['device']}")

    def bpb(runs: Sequence[Mapping[str, Any]]) -> list[list[float]]:
        return [[d["bpb"] for d in r["docs"]] for r in runs]

    per_seed = [
        byte_weighted_difference(c, i, nbytes, clusters)
        for c, i in zip(bpb(cand), bpb(inc), strict=True)
    ]
    seed_pd = paired_difference([c["bpb"] for c in cand], [i["bpb"] for i in inc])
    doc_pd = byte_weighted_difference(
        np.mean(bpb(cand), axis=0).tolist(), np.mean(bpb(inc), axis=0).tolist(), nbytes, clusters
    )
    se_total = math.hypot(seed_pd.se, doc_pd.se)
    t95 = t_quantile(0.975, len(cand) - 1)
    return {
        "n_seeds": len(cand),
        "n_docs": len(docs),
        "n_clusters": doc_pd.clusters,
        "delta_bpb": seed_pd.mean,
        "seed_deltas": [p.mean for p in per_seed],
        "per_seed_doc_se": [p.se for p in per_seed],
        "se_seed": seed_pd.se,
        "se_docs": doc_pd.se,
        "se_total": se_total,
        "ci95": [seed_pd.mean - t95 * se_total, seed_pd.mean + t95 * se_total],
        "mde_trial_bpb": (Z_ALPHA + Z_POWER) * se_total,
        "method": f"mean +/- t(0.975, {len(cand) - 1}) * se_total; MDE with normal quantiles",
    }


def decide(stats: Mapping[str, Any], threshold: float, alpha_level: float) -> dict[str, Any]:
    """The pre-committed keep rule (see the module docstring); `accept` needs every check.
    The t quantile has S - 1 degrees of freedom, S the number of seeds in `stats`."""
    df = len(stats["seed_deltas"]) - 1
    t = t_quantile(1 - alpha_level, df)
    delta = stats["delta_bpb"]
    checks = {
        "every_seed_improves": all(d < 0 for d in stats["seed_deltas"]),
        "improvement_meets_threshold": -delta >= threshold and -delta > 0,
        "upper_bound_below_zero": delta + t * stats["se_total"] < 0,
    }
    return {
        "accept": all(checks.values()),
        "checks": checks,
        "threshold_bpb": threshold,
        "alpha_level": alpha_level,
        "t_quantile": t,
        "df": df,
    }


# --- calibration -----------------------------------------------------------------------------


def _ledger_row(
    spec: Mapping[str, Any],
    arm: str,
    status: str,
    seed: int,
    res: Mapping[str, Any] | None,
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "arm": arm, "seed": seed, "status": status,
        "commit": spec["source"]["commit"] or "unknown", "bpb": None,
    }  # fmt: skip
    if res is not None:
        row |= {
            "bpb": res["bpb"], "text_sha256": res["text_sha256"], "boundary": res["boundary"],
            "train_seconds": res["train"]["train_seconds"], "wall_seconds": res.get("wall_seconds"),
            "device": res["device"],
        }  # fmt: skip
    return row | extra


def _row_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
    return (r["arm"], r.get("trial"), r["seed"], r.get("role"))


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Append the rows whose (arm, trial, seed, role) key is not in the ledger yet (idempotent)."""
    have = {_row_key(r) for r in _read_lines(path)}
    for row in rows:
        if _row_key(row) not in have:
            append_record(path, row)


def calibrate(root: str | Path, runner: Runner | None = None) -> dict[str, Any]:
    """Measure A/A noise once and seal it in `calibration.json` (returned unchanged on rerun).

    Trains the baseline config at the S adoption seeds (the incumbent reference), at K disjoint
    A/A seed pairs (10_000 + 2j vs 10_000 + 2j + 1) and, as a determinism probe, a repeat of the
    first adoption seed. Any failed run aborts: no MDE is invented.
    """
    out = Path(root)
    spec = load_spec(out)
    done = out / "calibration.json"
    if done.is_file():
        cal: dict[str, Any] = _read_json(done)
        if cal["spec_sha256"] != spec["spec_sha256"]:
            raise ExperimentError("calibration.json belongs to another spec")
        return cal
    ctx = _context(out, runner)
    base = normalize_config(_read_json(out / "baseline.config.json"))
    rows: list[dict[str, Any]] = []

    def run(seed: int, arm: str, status: str, tag: str = "") -> dict[str, Any]:
        try:
            res = get_run(ctx, base, seed, tag)
        except RunFailed as err:
            row = _ledger_row(spec, arm, "crash", seed, None, role=tag or "run", error=str(err))
            _write_rows(out / "ledger.jsonl", [*rows, row])
            raise ExperimentError(f"calibration seed {seed} failed (no MDE): {err}") from err
        rows.append(
            _ledger_row(
                spec, arm, status, seed, res, role=tag or "run", config_sha256=config_sha(base)
            )
        )
        return res

    adopt = [run(s, "baseline", "keep") for s in spec["seeds"]]
    pairs = [
        (run(CALIBRATION_BASE + 2 * j, "calibration-aa", "discard"),
         run(CALIBRATION_BASE + 2 * j + 1, "calibration-aa", "discard"))
        for j in range(spec["calibration_pairs"])
    ]  # fmt: skip
    repeat = run(spec["seeds"][0], "calibration-repeat", "discard", tag="repeat")
    _write_rows(out / "ledger.jsonl", rows)
    runs = [*adopt, *(r for p in pairs for r in p), repeat]
    devices = {r["device"] for r in runs}
    if len(devices) != 1:
        raise ExperimentError(f"calibration ran on mixed devices {sorted(devices)}")
    a, b = [p[0]["bpb"] for p in pairs], [p[1]["bpb"] for p in pairs]
    aa = paired_difference(b, a)
    sd = float(np.std(np.asarray(b) - np.asarray(a), ddof=1))
    se_null = sd / math.sqrt(len(spec["seeds"]))
    cal = {
        "spec_sha256": spec["spec_sha256"],
        "device": devices.pop(),
        "pairs": [[p[0]["seed"], p[1]["seed"]] for p in pairs],
        "a_bpb": a,
        "b_bpb": b,
        "aa_delta_mean": aa.mean,
        "aa_delta_mean_se": aa.se,
        "aa_delta_sd": sd,
        "adoption_seeds": len(spec["seeds"]),
        "adoption_se_null": se_null,
        "mde_adoption_bpb": (Z_ALPHA + Z_POWER) * se_null,
        "same_seed_repeat_abs_delta": abs(repeat["bpb"] - adopt[0]["bpb"]),
        "baseline_bpb": [r["bpb"] for r in adopt],
        "method": "A/A: baseline config at disjoint seed pairs; null SE of an S-seed mean delta is "
        "sd(pair differences) / sqrt(S); MDE = (1.96 + 0.84) * that, normal approximation",
        "limits": [
            f"sd estimated from {len(pairs)} pairs ({len(pairs) - 1} degrees of freedom)",
            "A/A pairs differ in seed, so this likely overstates same-seed paired noise"
            " [INFERENCE]",
            "a zero same-seed repeat delta shows determinism, not an uncertainty estimate",
        ],
    }
    write_manifest(done, cal)
    return cal


# --- proposers -------------------------------------------------------------------------------


class Proposer(Protocol):
    """`propose(context)` returns {"key", "value", optional "rationale"}. It may raise
    ProposerError; the loop then stops (no fallback). `info` is recorded with the arm."""

    info: dict[str, Any]

    def propose(self, context: dict[str, Any]) -> dict[str, Any]: ...


def _parse_reply(text: str) -> dict[str, Any]:
    try:
        reply = json.loads(text)
    except ValueError as err:
        raise ProposerError(f"proposer reply is not JSON: {text[:200]!r}") from err
    if not isinstance(reply, dict):
        raise ProposerError(f"proposer reply is not a JSON object: {text[:200]!r}")
    return reply


class NoopProposer:
    """A/A control: proposes nothing; the loop retrains the incumbent at shadow seeds."""

    def __init__(self) -> None:
        self.info: dict[str, Any] = {"kind": "noop"}

    def propose(self, context: dict[str, Any]) -> dict[str, Any]:
        return {}


class RandomProposer:
    """Uniform over every valid single-key change from the search space, seeded by (spec, trial,
    incumbent) so a resumed trial draws the same proposal."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.spec = spec
        self.info = {"kind": "random"}

    def propose(self, context: dict[str, Any]) -> dict[str, Any]:
        config = context["current_config"]
        options = []
        for key, values in self.spec["search_space"].items():
            for value in values:
                if value == config[key]:
                    continue
                try:
                    validate_proposal(self.spec, config, {"key": key, "value": value})
                except InvalidProposal:
                    continue
                options.append({"key": key, "value": value})
        if not options:
            raise ProposerError("random search: no valid change left in the search space")
        seed = sha_json([self.spec["spec_sha256"], context["trial"], config_sha(config)])
        return random.Random(int(seed[:16], 16)).choice(options)


class CommandProposer:
    """External command: context JSON on stdin, one JSON object on stdout, hard timeout."""

    def __init__(self, argv: Sequence[str], timeout: float = 600.0) -> None:
        self.argv, self.timeout = list(argv), timeout
        self.info = {"kind": "command", "argv": self.argv}

    def propose(self, context: dict[str, Any]) -> dict[str, Any]:
        try:
            code, out, err, timed_out = run_group(self.argv, self.timeout, json.dumps(context))
        except OSError as err_:
            raise ProposerError(f"cannot start proposer {self.argv}: {err_}") from err_
        if timed_out:
            raise ProposerError(f"proposer timed out after {self.timeout:g}s")
        if code != 0:
            raise ProposerError(f"proposer exited {code}: {err.strip()[-500:]}")
        return _parse_reply(out)


class OllamaProposer:
    """Existing Ollama server (`/api/chat`, JSON mode) via `cai.OllamaChat`."""

    def __init__(
        self, base_url: str, model: str, num_ctx: int = 8192, timeout: float = 300.0
    ) -> None:
        self.chat = OllamaChat(base_url, model, num_ctx=num_ctx, timeout=timeout)
        self.info = {"kind": "ollama", "url": base_url, "model": model, "num_ctx": num_ctx}

    def propose(self, context: dict[str, Any]) -> dict[str, Any]:
        state = {k: v for k, v in context.items() if k != "program"}
        prompt = (
            f"{context['program']}\n\n## State\n{json.dumps(state, indent=1)}\n\n"
            'Reply with one JSON object: {"key": ..., "value": ..., "rationale": ...}'
        )
        try:
            return _parse_reply(self.chat.chat(prompt))
        except (JudgeError, OSError, KeyError, ValueError) as err:
            raise ProposerError(f"ollama proposer failed: {err}") from err


# --- arms ------------------------------------------------------------------------------------


def shadow_seed(trial: int, index: int, n_seeds: int) -> int:
    return SHADOW_BASE + trial * n_seeds + index


def _replay(
    root: Path, arm: str, spec: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(incumbent config, trial records): the baseline followed by every kept candidate."""
    incumbent = normalize_config(_read_json(root / "baseline.config.json"))
    records = _read_lines(root / "arms" / arm / "trials.jsonl")
    for n, rec in enumerate(records, 1):
        if rec["trial"] != n or rec["arm"] != arm or rec["spec_sha256"] != spec["spec_sha256"]:
            raise ExperimentError(f"trials.jsonl of {arm} is not the sequential log of this spec")
        if rec["status"] == "keep":
            incumbent = rec["candidate_config"]
    return incumbent, records


def _check_config_view(
    arm_dir: Path,
    incumbent: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    base_sha: str,
) -> None:
    """config.json must be the incumbent (or an earlier config of this arm after a crash between
    the log append and the view update); anything else is an edit outside the loop."""
    path = arm_dir / "config.json"
    if path.is_file():
        try:
            seen = config_sha(normalize_config(_read_json(path)))
        except (ValueError, OSError) as err:
            raise ExperimentError(f"{path} is not a valid config: {err}") from err
        kept = {r["candidate_config_sha256"] for r in records if r["status"] == "keep"}
        known = {base_sha} | kept
        if seen != config_sha(incumbent) and seen not in known:
            raise ExperimentError(f"{path} was edited outside the loop; nothing was evaluated")
    write_manifest(path, incumbent)


def _history(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "trial": r["trial"],
            "status": r["status"],
            "reason": r["reason"],
            "proposal": r["proposal"],
            "delta_bpb": r["stats"]["delta_bpb"] if r["stats"] else None,
            "ci95": r["stats"]["ci95"] if r["stats"] else None,
        }
        for r in records
    ]


def _trial(
    ctx: _Ctx,
    arm: str,
    trial: int,
    incumbent: dict[str, Any],
    records: Sequence[Mapping[str, Any]],
    proposer: Proposer,
    cal: Mapping[str, Any],
) -> dict[str, Any]:
    spec = ctx.spec
    seeds = spec["seeds"]
    threshold = max(cal["mde_adoption_bpb"], spec["practical_margin_bpb"])
    inc_sha = config_sha(incumbent)
    rec: dict[str, Any] = {
        "trial": trial, "arm": arm, "spec_sha256": spec["spec_sha256"], "formal": spec["formal"],
        "seeds": seeds, "incumbent_config_sha256": inc_sha, "threshold_bpb": threshold,
        "mde_aa_bpb": cal["mde_adoption_bpb"], "practical_margin_bpb": spec["practical_margin_bpb"],
        "proposal": None, "candidate_config_sha256": None, "candidate_config": None,
        "candidate_seeds": None, "runs": [], "incumbent_bpb": None, "candidate_bpb": None,
        "stats": None, "decision": None, "would_accept": None, "status": None, "reason": None,
        "error": None, "finished_at": None,
    }  # fmt: skip

    def finish(status: str, reason: str, error: str | None = None) -> dict[str, Any]:
        rec.update(status=status, reason=reason, error=error)
        rec["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        return rec

    context = {
        "arm": arm, "trial": trial, "n_trials": spec["n_trials"],
        "program": (ctx.root / "program.md").read_text(encoding="utf-8"),
        "current_config": incumbent, "search_space": spec["search_space"],
        "metric": "validation bits per byte (lower is better), same seeds and documents",
        "budget": {"tokens_per_job": spec["budget"]["tokens"], "paired_seeds": len(seeds)},
        "keep_threshold_bpb": threshold, "history": _history(records),
    }  # fmt: skip
    proposal = proposer.propose(context)  # ProposerError escapes: nothing recorded, no fallback
    try:
        rec["proposal"] = json.loads(_canon(proposal))
    except (TypeError, ValueError) as err:
        raise ProposerError(f"proposal is not JSON-serialisable: {err}") from err
    if arm == "noop":
        candidate = incumbent
        cand_seeds = [shadow_seed(trial, i, len(seeds)) for i in range(len(seeds))]
    else:
        try:
            candidate = validate_proposal(spec, incumbent, proposal)
        except InvalidProposal as err:
            return finish("crash", "invalid_proposal", str(err))
        cand_seeds = list(seeds)
        if config_sha(candidate) == inc_sha:
            rec["candidate_config_sha256"] = inc_sha
            return finish("discard", "no_change")
    rec |= {
        "candidate_config": candidate, "candidate_config_sha256": config_sha(candidate),
        "candidate_seeds": cand_seeds,
    }  # fmt: skip
    try:
        inc_runs = [get_run(ctx, incumbent, s) for s in seeds]
    except RunFailed as err:
        raise ExperimentError(f"incumbent reference run failed, trial aborted: {err}") from err
    cand_runs: list[dict[str, Any]] = []
    for s in cand_seeds:
        try:
            res = get_run(ctx, candidate, s)
        except RunFailed as err:
            rec["runs"].append({"role": "candidate", "seed": s, "status": "crash", "bpb": None,
                                "error": str(err), "timed_out": err.timed_out})  # fmt: skip
            return finish("crash", "timeout" if err.timed_out else "train_failed", str(err))
        cand_runs.append(res)
        rec["runs"].append(
            {
                "role": "candidate",
                "seed": s,
                "status": "ok",
                "bpb": res["bpb"],
                "error": None,
                "timed_out": False,
                "train_seconds": res["train"]["train_seconds"],
                "wall_seconds": res.get("wall_seconds"),
                "device": res["device"],
            }
        )
    if [r["seed"] for r in inc_runs] != seeds or [r["seed"] for r in cand_runs] != cand_seeds:
        raise ExperimentError("seed misalignment between candidate and incumbent runs")
    if {r["device"] for r in cand_runs + inc_runs} != {cal["device"]}:
        raise ExperimentError("trial runs and calibration used different devices")
    rec["incumbent_bpb"] = [r["bpb"] for r in inc_runs]
    rec["candidate_bpb"] = [r["bpb"] for r in cand_runs]
    rec["stats"] = compare(cand_runs, inc_runs)
    rec["decision"] = decide(rec["stats"], threshold, spec["alpha"] / spec["n_trials"])
    if arm == "noop":
        rec["would_accept"] = rec["decision"]["accept"]
        return finish("discard", "noop_control")
    return finish("keep" if rec["decision"]["accept"] else "discard",
                  "rule_met" if rec["decision"]["accept"] else "rule_not_met")  # fmt: skip


def _trial_rows(
    spec: Mapping[str, Any], val_sha: str, rec: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for run in rec["runs"]:
        if run["status"] == "crash":
            status = "crash"
        else:  # a finished seed of a crashed or discarded trial is not an adopted result
            status = "keep" if rec["status"] == "keep" else "discard"
        row = _ledger_row(
            spec, rec["arm"], status, run["seed"], None, trial=rec["trial"], role="candidate",
            config_sha256=rec["candidate_config_sha256"], config=rec["candidate_config"],
            error=run["error"], timed_out=run["timed_out"],
        )  # fmt: skip
        if run["status"] != "crash":
            row |= {"bpb": run["bpb"], "text_sha256": val_sha, "boundary": BOUNDARY,
                    "train_seconds": run["train_seconds"], "wall_seconds": run["wall_seconds"],
                    "device": run["device"]}  # fmt: skip
        rows.append(row)
    return rows


def run_arm(
    root: str | Path,
    arm: str,
    proposer: Proposer,
    *,
    runner: Runner | None = None,
    max_trials: int | None = None,
) -> list[dict[str, Any]]:
    """Run (or resume) arm `arm` up to its N trials, or `max_trials` more. Returns its records.

    Per trial: verify the fixed artifacts, ask the proposer, validate one allowed change, train the
    candidate at the arm's seeds, compare with the incumbent over the same ordered seeds and
    documents, append one decision to `trials.jsonl` (keep/revert, atomic), then write ledger rows.
    The arm is sealed after trial N. The held-out test is never read.
    """
    if arm not in ARMS:
        raise ExperimentError(f"arm must be one of {ARMS}")
    if (arm == "noop") != isinstance(proposer, NoopProposer):
        raise ExperimentError("the noop arm uses NoopProposer, and only the noop arm does")
    out = Path(root)
    ctx = _context(out, runner)
    spec = ctx.spec
    if (out / CLAIM).exists():
        raise ExperimentError("the held-out test was already claimed: the loop is closed")
    if not (out / "calibration.json").is_file():
        raise ExperimentError("run `calibrate` first: the keep threshold needs a measured MDE")
    cal: dict[str, Any] = _read_json(out / "calibration.json")
    if cal["spec_sha256"] != spec["spec_sha256"]:
        raise ExperimentError("calibration.json belongs to another spec")
    arm_dir = out / "arms" / arm
    meta_path = arm_dir / "arm.json"
    meta = {"arm": arm, "spec_sha256": spec["spec_sha256"], "proposer": proposer.info}
    if meta_path.is_file():
        if _read_json(meta_path) != meta:
            raise ExperimentError(f"{meta_path} differs: an arm keeps one proposer for all trials")
    else:
        write_manifest(meta_path, meta)
    incumbent, records = _replay(out, arm, spec)
    _check_config_view(arm_dir, incumbent, records, spec["baseline_config_sha256"])
    for rec in records:  # a crash between the log append and the ledger rows is repaired here
        _write_rows(arm_dir / "ledger.jsonl", _trial_rows(spec, ctx.meta["text_sha256"], rec))
    done = 0
    while len(records) < spec["n_trials"] and (max_trials is None or done < max_trials):
        verify_fixed(spec)
        rec = _trial(ctx, arm, len(records) + 1, incumbent, records, proposer, cal)
        _append_line(arm_dir / "trials.jsonl", rec)  # the single commit point of keep/revert
        _write_rows(arm_dir / "ledger.jsonl", _trial_rows(spec, ctx.meta["text_sha256"], rec))
        if rec["status"] == "keep":
            incumbent = rec["candidate_config"]
        write_manifest(arm_dir / "config.json", incumbent)
        records.append(rec)
        done += 1
    if len(records) == spec["n_trials"] and not (arm_dir / "sealed.json").is_file():
        write_manifest(
            arm_dir / "sealed.json",
            {"arm": arm, "spec_sha256": spec["spec_sha256"], "trials": len(records),
             "final_config": incumbent, "final_config_sha256": config_sha(incumbent)},
        )  # fmt: skip
    return records


# --- report and finalize ---------------------------------------------------------------------


def report(root: str | Path) -> dict[str, Any]:
    """Validation-only summary of calibration and every arm. Never touches the held-out test."""
    out = Path(root)
    spec = load_spec(out)
    cal = _read_json(out / "calibration.json") if (out / "calibration.json").is_file() else None
    arms: dict[str, Any] = {}
    for arm in ARMS:
        if not (out / "arms" / arm).is_dir():
            continue
        incumbent, records = _replay(out, arm, spec)
        count = {s: sum(r["status"] == s for r in records) for s in ("keep", "discard", "crash")}
        entry: dict[str, Any] = {
            "trials": len(records), "of": spec["n_trials"], **count,
            "final_config_sha256": config_sha(incumbent),
            "sealed": (out / "arms" / arm / "sealed.json").is_file(),
            "changes": [r["proposal"] for r in records if r["status"] == "keep"],
        }  # fmt: skip
        if arm == "noop":
            entry["false_accepts"] = sum(bool(r["would_accept"]) for r in records)
        arms[arm] = entry
    return {
        "formal": spec["formal"], "inferential_claims_supported": spec["formal"],
        "source_commit": spec["source"]["commit"], "spec_sha256": spec["spec_sha256"],
        "calibration": cal, "arms": arms,
        "final_scored": (out / "final.json").is_file(),
    }  # fmt: skip


def finalize(root: str | Path, test_path: str | Path) -> dict[str, Any]:
    """Score baseline, agent, random (and noop when sealed) final models on the held-out test.

    Requires sealed agent and random arms and every needed checkpoint; those checks run before
    the test file is touched. `finalize.claim` is then created exclusively (O_EXCL): a second call,
    or a resume after a kill, finds it and refuses. Scoring errors before any number is persisted
    release the claim; numbers are written once to `final.json` and never printed by this function.
    """
    out = Path(root)
    spec = load_spec(out)
    verify_fixed(spec)
    if (out / CLAIM).exists():
        raise ExperimentError(
            "the held-out test was already claimed"
            + (": see final.json" if (out / "final.json").is_file() else " but no result exists")
        )
    baseline = normalize_config(_read_json(out / "baseline.config.json"))
    finals: dict[str, dict[str, Any]] = {"baseline": baseline}
    for arm in ARMS:
        sealed = out / "arms" / arm / "sealed.json"
        if not sealed.is_file():
            if arm == "noop" and not (out / "arms" / arm).is_dir():
                continue
            raise ExperimentError(f"arm {arm!r} is not sealed: finish its trials first")
        finals[arm] = _replay(out, arm, spec)[0]
        if config_sha(finals[arm]) != _read_json(sealed)["final_config_sha256"]:
            raise ExperimentError(f"arm {arm!r} log disagrees with its sealed winner")
    models = {
        name: [run_dir(out, config_sha(c), s) / "model.pt" for s in spec["seeds"]]
        for name, c in finals.items()
    }
    missing = [str(p) for ps in models.values() for p in ps if not p.is_file()]
    if missing:
        raise ExperimentError(f"missing final checkpoints (test untouched): {missing}")
    b = spec["budget"]
    test = Path(test_path)
    test_sha = file_sha256(test)
    if test_sha == spec["files"]["validation"]["sha256"]:
        raise ExperimentError("the held-out test must differ from the validation file")
    docs = load_docs(test, b["max_docs"], b["max_doc_bytes"])
    cal: dict[str, Any] = _read_json(out / "calibration.json")
    try:
        fd = os.open(out / CLAIM, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as err:
        raise ExperimentError("the held-out test was claimed concurrently") from err
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        claim = {"test_sha256": test_sha, "claimed_at": datetime.now(UTC).isoformat()}
        f.write(_canon(claim | {"pid": os.getpid()}))
    try:
        tok = BPETokenizer.load(spec["files"]["tokenizer"]["path"])
        device = _device(b["device"])
        if str(device) != cal["device"]:
            raise ExperimentError(f"scored on {device}, trained on {cal['device']}")
        scored: dict[str, list[dict[str, Any]]] = {}
        for name, paths in models.items():
            scored[name] = [
                _score_model(p, tok, docs, b, device, s)
                for p, s in zip(paths, spec["seeds"], strict=True)
            ]
        final = _final_record(spec, cal, finals, scored, test, test_sha, docs)
        write_manifest(out / "final.json", final)
    except BaseException:
        if not (out / "final.json").exists():
            (out / CLAIM).unlink(missing_ok=True)
        raise
    return final


def _score_model(
    path: Path,
    tok: BPETokenizer,
    docs: Sequence[Mapping[str, str]],
    b: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    model = load_model(path).to(device)
    rows = []
    for d in docs:
        window, batch = b["eval_context_length"], b["eval_batch_size"]
        r = score_text(model, tok, d["text"], window, batch, device)
        rows.append({"id": d["id"], "cluster": d["cluster"], "bytes": r["bytes"],
                     "nll": r["nll"], "bpb": r["bpb"]})  # fmt: skip
    nll, size = sum(r["nll"] for r in rows), sum(r["bytes"] for r in rows)
    bpb = nll / (LN2 * size)
    if not math.isfinite(bpb):
        raise ExperimentError(f"non-finite test score for {path}")
    return {"seed": seed, "device": str(device), "bpb": bpb, "docs": rows}


def _final_record(
    spec: Mapping[str, Any],
    cal: Mapping[str, Any],
    finals: Mapping[str, Mapping[str, Any]],
    scored: Mapping[str, list[dict[str, Any]]],
    test: Path,
    test_sha: str,
    docs: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    threshold = max(cal["mde_adoption_bpb"], spec["practical_margin_bpb"])
    pairs = [("agent", "baseline"), ("random", "baseline"), ("agent", "random")]
    if "noop" in finals:
        pairs.append(("noop", "baseline"))
    comparisons: dict[str, Any] = {}
    for arm, ref in pairs:
        key = f"{arm}_vs_{ref}"
        if config_sha(finals[arm]) == config_sha(finals[ref]):
            comparisons[key] = {"identical_config": True, "delta_bpb": 0.0}
            continue
        stats = compare(scored[arm], scored[ref])
        decision = decide(stats, threshold, spec["alpha"] / len(pairs))
        comparisons[key] = stats | {"decision": decision}
    return {
        "inferential": spec["formal"],
        "spec_sha256": spec["spec_sha256"],
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "test": {"path": str(test), "sha256": test_sha, "docs": len(docs),
                 "bytes": sum(len(d["text"].encode()) for d in docs)},
        "arms": {
            name: {
                "config_sha256": config_sha(finals[name]),
                "config": finals[name],
                "seed_bpb": [r["bpb"] for r in rs],
                "mean_bpb": float(np.mean([r["bpb"] for r in rs])),
            }
            for name, rs in scored.items()
        },
        "threshold_bpb": threshold,
        "comparisons": comparisons,
    }  # fmt: skip


# --- command line ----------------------------------------------------------------------------


def add_commands(sub: Any) -> None:
    """Add the five protocol commands to a subparsers action (the `minillm experiment` command
    and this module's own parser share them); `run_command` runs a parsed one, whatever `dest`
    the action uses."""

    def command(name: str, summary: str) -> argparse.ArgumentParser:
        s: argparse.ArgumentParser = sub.add_parser(name, help=summary)
        s.set_defaults(action=name)
        return s

    s = command("init", "freeze the protocol (formal runs need a clean git tree)")
    s.add_argument("--root", required=True)
    s.add_argument("--config", required=True, help="baseline config JSON (all keys of SCHEMA)")
    s.add_argument("--search-space", required=True, help='JSON file {"learning_rate": [..], ..}')
    s.add_argument("--program", required=True, help="proposer instructions (program.md)")
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--train-corpus", required=True)
    s.add_argument("--validation", required=True, help="JSONL of bounded documents")
    s.add_argument("--budget-tokens", type=int, required=True)
    s.add_argument("--trials", type=int, required=True)
    s.add_argument("--margin-bpb", type=float, required=True, help="practical margin (bpb)")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--calibration-pairs", type=int, default=6)
    s.add_argument("--timeout", type=float, default=600.0, help="hard wall-clock limit per job")
    s.add_argument("--eval-context-length", type=int, default=None)
    s.add_argument("--eval-batch-size", type=int, default=8)
    s.add_argument("--device", default="auto")
    s.add_argument("--smoke", action="store_true", help="non-formal: dirty tree allowed")
    s = command("calibrate", "measure A/A noise and MDE once, before any trial")
    s.add_argument("--root", required=True)
    s = command("run", "run or resume one arm")
    s.add_argument("--root", required=True)
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--proposer-url", help="Ollama server for the agent arm")
    s.add_argument("--proposer-model")
    s.add_argument("--proposer-command", help="external command for the agent arm (shell-split)")
    s.add_argument("--max-trials", type=int, default=None)
    s = command("report", "validation-only summary")
    s.add_argument("--root", required=True)
    s = command("finalize", "score the held-out test ONCE, after all arms are sealed")
    s.add_argument("--root", required=True)
    s.add_argument("--test", required=True, help="held-out JSONL documents")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m minillm.eval.experiment", description=(__doc__ or "").split("\n")[0]
    )
    sub = p.add_subparsers(dest="command", required=True)
    add_commands(sub)
    s = sub.add_parser("worker", help="internal: execute one job.json")
    s.set_defaults(action="worker")
    s.add_argument("job")
    return p


def _proposer(args: argparse.Namespace, root: Path) -> Proposer:
    if args.arm == "noop":
        return NoopProposer()
    if args.arm == "random":
        return RandomProposer(load_spec(root))
    if args.proposer_command and args.proposer_url:
        raise ExperimentError("choose --proposer-command or --proposer-url, not both")
    if args.proposer_command:
        return CommandProposer(shlex.split(args.proposer_command))
    if args.proposer_url and args.proposer_model:
        return OllamaProposer(args.proposer_url, args.proposer_model)
    raise ExperimentError(
        "the agent arm needs --proposer-command or --proposer-url with --proposer-model"
    )


def run_command(args: argparse.Namespace) -> int:
    """Run the command parsed by `add_commands` (or `worker`); the process exit code."""
    try:
        if args.action == "worker":
            try:
                execute_job(_read_json(Path(args.job)))
            except ExperimentError as err:
                print(err, file=sys.stderr)
                return EXIT_FIXED_CHANGED
            return 0
        if args.action == "init":
            spec = init_experiment(
                args.root, config=_read_json(Path(args.config)), program=args.program,
                tokenizer=args.tokenizer, train_corpus=args.train_corpus,
                validation=args.validation, budget_tokens=args.budget_tokens,
                search_space=_read_json(Path(args.search_space)), n_trials=args.trials,
                practical_margin_bpb=args.margin_bpb, seeds=args.seeds, alpha=args.alpha,
                calibration_pairs=args.calibration_pairs, timeout_seconds=args.timeout,
                eval_context_length=args.eval_context_length,
                eval_batch_size=args.eval_batch_size, device=args.device,
                formal=not args.smoke,
            )  # fmt: skip
            result: Any = {"spec_sha256": spec["spec_sha256"], "formal": spec["formal"]}
        elif args.action == "calibrate":
            result = calibrate(args.root)
        elif args.action == "run":
            proposer = _proposer(args, Path(args.root))
            records = run_arm(args.root, args.arm, proposer, max_trials=args.max_trials)
            result = report(args.root)["arms"][args.arm] | {"trials_run_total": len(records)}
        elif args.action == "report":
            result = report(args.root)
        else:
            finalize(args.root, args.test)
            result = {"final": str(Path(args.root) / "final.json")}
    except ExperimentError as err:
        print(f"experiment: {err}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_command(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
