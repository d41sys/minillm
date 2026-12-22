import json
import math
import shutil
import sys
import time
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest

from minillm.data.bpe import BPETokenizer
from minillm.eval import experiment as ex
from minillm.eval.stats import Z_ALPHA, Z_POWER, paired_difference, t_quantile

BASE = {
    "learning_rate": 0.0,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "warmup_frac": 0.0,
    "min_lr_ratio": 1.0,
    "optim": "adamw",
    "batch_size": 2,
    "grad_accum_steps": 1,
    "context_length": 8,
    "d_model": 16,
    "num_layers": 1,
    "num_heads": 2,
    "dropout": 0.0,
    "pos_encoding": "learned",
    "norm": "layernorm",
    "mlp_type": "gelu",
}
SPACE = {"learning_rate": [0.0, 0.03], "weight_decay": [0.0, 0.1], "batch_size": [1, 2, 4]}
BUDGET = 320  # 20 steps at batch 2 x context 8
CORPUS = " ".join(
    f"story {i} the quick brown fox jumps over the lazy dog on the farm" for i in range(24)
)
VALID = [
    {"id": "v0", "text": "the lazy dog sleeps under the old tree", "cluster": "a"},
    {"id": "v1", "text": "a quick brown fox runs through the farm and the hill", "cluster": "a"},
    {"id": "v2", "text": "story 7 the fox jumps", "cluster": "b"},
    {"id": "v3", "text": "the farm is quiet and the dog is away from the hill", "cluster": "b"},
]
HELD_OUT = [
    {"id": "t0", "text": "zebra quartz jumps over the zebra fox", "cluster": "x"},
    {"id": "t1", "text": "the zebra runs far away from the quartz dog", "cluster": "y"},
    {"id": "t2", "text": "quartz zebra story 3 on the farm", "cluster": "y"},
]
LR = {"key": "learning_rate", "value": 0.03}


def jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_inputs(tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer()
    tok.initialize()
    tok.save(tmp / "tok.json")
    (tmp / "train.txt").write_text(CORPUS, encoding="utf-8")
    (tmp / "program.md").write_text("Propose one change.\n", encoding="utf-8")
    jsonl(tmp / "valid.jsonl", VALID)
    jsonl(tmp / "held_out.jsonl", HELD_OUT)


def init(tmp: Path, **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "config": BASE, "program": tmp / "program.md", "tokenizer": tmp / "tok.json",
        "train_corpus": tmp / "train.txt", "validation": tmp / "valid.jsonl",
        "budget_tokens": BUDGET, "search_space": SPACE, "n_trials": 3,
        "practical_margin_bpb": 0.01, "seeds": (0, 1), "calibration_pairs": 3,
        "device": "cpu", "eval_batch_size": 4, "timeout_seconds": 120.0, "formal": False,
    }  # fmt: skip
    return ex.init_experiment(tmp / "exp", **(args | kw))


def make_world(tmp: Path, **kw: Any) -> Path:
    write_inputs(tmp)
    init(tmp, **kw)
    return tmp / "exp"


def fake_runner(calls: list[dict[str, Any]], effect: Any = None, noise: float = 0.01) -> Any:
    """Deterministic per-document bpb as a function of (config, seed): the test seam for logic
    that does not need a trained model. The real runner is covered by the in-process tests."""
    effect = effect or (lambda config, seed: 0.0)

    def runner(job: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls.append({"config": job["config"], "seed": job["seed"]})
        text = Path(job["files"]["validation"]["path"]).read_text(encoding="utf-8")
        docs = ex.parse_docs(text, job["max_docs"], job["max_doc_bytes"])
        seed = job["seed"]
        rows = []
        for i, d in enumerate(docs):
            size = len(d["text"].encode())
            wobble = ((seed * 2654435761) % 997) / 997 + ((seed + i * 13) * 7919 % 101) / 202
            bpb = 4.0 + effect(job["config"], seed) + noise * wobble
            rows.append({"id": d["id"], "cluster": d["cluster"], "bytes": size, "tokens": size,
                         "nll": bpb * ex.LN2 * size, "bpb": bpb})  # fmt: skip
        total = sum(r["nll"] for r in rows) / (ex.LN2 * sum(r["bytes"] for r in rows))
        Path(job["run_dir"], "model.pt").write_bytes(b"x")
        return {
            "job_sha256": job["job_sha256"], "config_sha256": job["config_sha256"], "seed": seed,
            "device": "cpu", "bpb": total, "text_sha256": job["files"]["validation"]["sha256"],
            "boundary": ex.BOUNDARY, "docs": rows,
            "train": {"steps": 20, "tokens": job["budget_tokens"], "train_seconds": 0.0,
                      "tokens_per_second": None, "final_train_loss": 1.0},
        }  # fmt: skip

    return runner


def improves_with_lr(config: dict[str, Any], seed: int) -> float:
    return -0.5 if config["learning_rate"] == 0.03 else 0.0


class Scripted:
    """A proposer that replays fixed replies and keeps the contexts it was shown."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies: list[Any] = list(replies)
        self.contexts: list[dict[str, Any]] = []
        self.info = {"kind": "scripted"}

    def propose(self, context: dict[str, Any]) -> dict[str, Any]:
        self.contexts.append(json.loads(json.dumps(context)))
        reply: dict[str, Any] = self.replies.pop(0)
        return reply


class Failing:
    def __init__(self) -> None:
        self.info = {"kind": "failing"}

    def propose(self, context: dict[str, Any]) -> dict[str, Any]:
        raise ex.ProposerError("server down")


# --- statistics ------------------------------------------------------------------------------


def test_byte_weighted_difference_is_the_aggregate_delta_with_the_ratio_se() -> None:
    arm = np.array([3.0, 5.0, 4.0, 6.0])
    base = np.array([3.5, 5.2, 4.6, 6.1])
    size = np.array([10, 100, 30, 60])
    nll = lambda bpb: bpb * size * ex.LN2  # noqa: E731
    aggregate = (nll(arm).sum() - nll(base).sum()) / (ex.LN2 * size.sum())

    own = ex.byte_weighted_difference(arm, base, size, ["a", "b", "c", "d"])
    assert own.mean == pytest.approx(aggregate)
    assert own.mean != pytest.approx((arm - base).mean())  # the unweighted mean is another quantity
    u = size * ((arm - base) - aggregate)  # ratio-estimator residuals, mean exactly zero
    assert u.sum() == pytest.approx(0.0, abs=1e-9)
    assert own.se == pytest.approx(math.sqrt(u.var(ddof=1) / 4) / size.mean())

    clustered = ex.byte_weighted_difference(arm, base, size, ["a", "a", "b", "b"])
    sums = np.array([u[:2].sum(), u[2:].sum()]) / size.mean()
    assert clustered.mean == pytest.approx(aggregate) and clustered.clusters == 2
    assert clustered.se == pytest.approx(math.sqrt(2 * (sums**2).sum()) / 4)


def _runs(deltas: list[float], docs: list[tuple[int, float]], shift: float) -> list[dict[str, Any]]:
    """One run per seed; each document is (bytes, bpb) moved by `shift` plus the seed's delta."""
    out = []
    for seed, delta in enumerate(deltas):
        rows = [
            {"id": f"d{j}", "cluster": "ab"[j % 2], "bytes": b, "bpb": v + shift + delta}
            for j, (b, v) in enumerate(docs)
        ]
        out.append({"seed": seed, "device": "cpu", "docs": rows} | {"bpb": _aggregate(rows)})
    return out


def _aggregate(rows: list[dict[str, Any]]) -> float:
    return sum(r["bpb"] * r["bytes"] for r in rows) / sum(r["bytes"] for r in rows)


def test_compare_reports_seed_and_document_uncertainty_separately() -> None:
    docs = [(10, 4.0), (40, 5.0), (25, 3.0), (60, 6.0)]
    inc = _runs([0.0, 0.01, -0.01], docs, 0.0)
    cand = _runs([0.0, 0.02, -0.03], docs, -0.2)
    for r in cand:  # the effect also differs by document, not only by seed
        r["docs"][0]["bpb"] -= 0.05
        r["bpb"] = _aggregate(r["docs"])
    s = ex.compare(cand, inc)
    seed_pd = paired_difference([r["bpb"] for r in cand], [r["bpb"] for r in inc])
    assert s["delta_bpb"] == pytest.approx(seed_pd.mean) and s["delta_bpb"] < -0.2
    assert s["se_seed"] == pytest.approx(seed_pd.se) and s["se_seed"] > 0
    assert s["se_total"] == pytest.approx(math.hypot(s["se_seed"], s["se_docs"]))
    assert s["se_docs"] > 0 and s["n_clusters"] == 2 and len(s["seed_deltas"]) == 3
    assert s["mde_trial_bpb"] == pytest.approx((Z_ALPHA + Z_POWER) * s["se_total"])
    assert np.mean(s["seed_deltas"]) == pytest.approx(s["delta_bpb"])
    with pytest.raises(ex.ExperimentError, match="same number"):
        ex.compare(cand[:2], inc)


def test_rule_needs_every_check_and_a_zero_gain_never_wins() -> None:
    stats = {"delta_bpb": -0.1, "seed_deltas": [-0.1, -0.09, -0.11, -0.1], "se_total": 0.01}
    assert ex.decide(stats, 0.05, 0.005)["accept"]
    assert not ex.decide(stats, 0.2, 0.005)["accept"]  # the margin is separate from the SE
    one_worse = stats | {"seed_deltas": [-0.1, 0.01, -0.1, -0.1]}
    assert not ex.decide(one_worse, 0.05, 0.005)["accept"]
    assert not ex.decide(stats | {"se_total": 0.05}, 0.05, 0.005)["accept"]
    zero = {"delta_bpb": 0.0, "seed_deltas": [0.0, 0.0], "se_total": 0.0}
    assert not ex.decide(zero, 0.0, 0.05)["accept"]  # A/A of a deterministic run: exactly 0


def test_rule_uses_the_student_t_bound_not_the_normal_one_at_four_seeds() -> None:
    stats = {"delta_bpb": -0.1, "seed_deltas": [-0.1, -0.09, -0.11, -0.1], "se_total": 0.03}
    # normal bound: -0.1 + 2.576 * 0.03 < 0, but t with 3 df: -0.1 + 5.841 * 0.03 > 0
    assert NormalDist().inv_cdf(1 - 0.005) * 0.03 < 0.1 < t_quantile(1 - 0.005, 3) * 0.03
    d = ex.decide(stats, 0.05, 0.005)
    assert not d["accept"] and not d["checks"]["upper_bound_below_zero"]
    assert d["df"] == 3 and d["t_quantile"] == pytest.approx(5.8409093, abs=1e-6)
    assert ex.decide(stats | {"se_total": 0.015}, 0.05, 0.005)["accept"]


# --- configuration and proposals -------------------------------------------------------------

SPEC = {"budget": {"tokens": BUDGET, "eval_context_length": 8}, "search_space": SPACE}


def test_proposal_is_exactly_one_allowed_change() -> None:
    cand = ex.validate_proposal(SPEC, BASE, LR | {"rationale": "faster"})
    assert cand == BASE | {"learning_rate": 0.03}
    bad: list[Any] = [
        {"key": "d_model", "value": 32},  # a real key, but not in the search space
        {"key": "learning_rate", "value": 0.5},  # not an allowed value
        LR | {"weight_decay": 0.0},  # two changes
        {"key": "batch_size", "value": True},  # a bool is not an int
        {"key": "learning_rate"},
        ["learning_rate", 0.03],
    ]
    for proposal in bad:
        with pytest.raises(ex.InvalidProposal):
            ex.validate_proposal(SPEC, BASE, proposal)
    with pytest.raises(ValueError, match="divide"):  # fixed token budget, batch 3 -> 48 tokens
        ex.validate_config(BASE | {"batch_size": 3}, BUDGET, 8)
    with pytest.raises(ValueError, match="evaluation window"):
        ex.validate_config(BASE | {"context_length": 4}, BUDGET, 8)
    with pytest.raises(ValueError, match="unknown"):
        ex.normalize_config(BASE | {"surprise": 1})


def test_validation_documents_are_bounded() -> None:
    with pytest.raises(ex.ExperimentError, match="exceeds"):
        ex.parse_docs(json.dumps({"id": "a", "text": "x" * 20}) + "\n", 5, 10)
    rows = "\n".join(json.dumps({"id": i, "text": "t", "cluster": "c"}) for i in "ab")
    with pytest.raises(ex.ExperimentError, match="2 clusters"):
        ex.parse_docs(rows, 5, 10)
    with pytest.raises(ex.ExperimentError, match="need 2"):
        ex.parse_docs(json.dumps({"id": "a", "text": "t"}), 5, 10)


# --- processes -------------------------------------------------------------------------------


def test_timeout_kills_the_whole_process_group(tmp_path: Path) -> None:
    marker = tmp_path / "grandchild-survived"
    child = f"import time, pathlib; time.sleep(1.5); pathlib.Path({str(marker)!r}).write_text('x')"
    script = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "time.sleep(60)\n"
    )
    start = time.perf_counter()
    code, _, _, timed_out = ex.run_group([sys.executable, "-c", script], timeout=0.5)
    assert timed_out and code != 0 and time.perf_counter() - start < 20
    time.sleep(2.0)  # long enough for a surviving grandchild to write its marker
    assert not marker.exists()


def test_command_proposer_failures_are_errors_not_fallbacks() -> None:
    ok = "import sys, json; c = json.load(sys.stdin); print(json.dumps({'key': 'k', 'v': c['t']}))"
    reply = ex.CommandProposer([sys.executable, "-c", ok]).propose({"t": 3})
    assert reply == {"key": "k", "v": 3}
    for code in ("import sys; sys.exit(3)", "print('not json')", "print('[1]')"):
        with pytest.raises(ex.ProposerError):
            ex.CommandProposer([sys.executable, "-c", code]).propose({})
    with pytest.raises(ex.ProposerError, match="timed out"):
        ex.CommandProposer([sys.executable, "-c", "import time; time.sleep(30)"], 1.0).propose({})
    with pytest.raises(ex.ProposerError, match="cannot start"):
        ex.CommandProposer(["/nonexistent/proposer"]).propose({})
    with pytest.raises(ex.ProposerError, match="ollama"):  # refused connection, no server
        ex.OllamaProposer("http://127.0.0.1:9", "m", timeout=2.0).propose({"program": "p"})


def test_agent_arm_needs_a_proposer(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = ex.main(["run", "--root", str(tmp_path), "--arm", "agent"])
    assert code == 2 and "needs --proposer" in capsys.readouterr().err


def test_subprocess_worker_trains_for_real_and_a_timeout_is_a_failure(tmp_path: Path) -> None:
    root = make_world(tmp_path, calibration_pairs=2)
    ctx = ex._context(root, ex.subprocess_runner)
    config = BASE | {"learning_rate": 0.03}
    res = ex.get_run(ctx, config, 0)
    assert res["train"]["tokens"] == BUDGET and math.isfinite(res["bpb"])
    assert [d["id"] for d in res["docs"]] == [d["id"] for d in VALID]
    stored = ex.run_dir(root, ex.config_sha(config), 0)
    assert (stored / "model.pt").is_file()
    job = json.loads((stored / "job.json").read_text())
    slow = tmp_path / "timeout-run"
    slow.mkdir()
    job["run_dir"] = str(slow)
    ex.write_manifest(slow / "job.json", job)
    with pytest.raises(ex.RunFailed, match="timeout") as err:
        ex.subprocess_runner(job, 0.05)  # python has not even imported torch yet
    assert err.value.timed_out


# --- protocol: init, fixed artifacts ---------------------------------------------------------


def test_formal_runs_refuse_dirty_trees_and_pin_the_source_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, Any] = {"commit": "a" * 40, "dirty": True}
    monkeypatch.setattr(ex, "git_state", lambda cwd=None: dict(state))
    write_inputs(tmp_path)
    four = {"seeds": (0, 1, 2, 3), "calibration_pairs": 4, "formal": True}
    with pytest.raises(ex.ExperimentError, match="clean git"):
        init(tmp_path, **four)
    state["dirty"] = False
    with pytest.raises(ex.ExperimentError, match="4 distinct"):
        init(tmp_path, **(four | {"seeds": (0, 1)}))
    spec = init(tmp_path, **four)
    assert spec["formal"] and spec["source"]["commit"] == "a" * 40
    ex.verify_fixed(spec)
    state["commit"] = "b" * 40  # HEAD moved: a different baseline
    with pytest.raises(ex.ExperimentError, match="git commit"):
        ex.verify_fixed(spec)
    state |= {"commit": "a" * 40, "dirty": True}
    with pytest.raises(ex.ExperimentError, match="git commit"):
        ex.verify_fixed(spec)


def test_spec_is_sealed_and_the_search_space_is_checked(tmp_path: Path) -> None:
    root = make_world(tmp_path)
    spec = ex.load_spec(root)
    assert spec["files"]["validation"]["sha256"] and spec["source"]["code_sha256"]
    with pytest.raises(ex.ExperimentError, match="never overwritten"):
        init(tmp_path)
    doc = json.loads((root / "spec.json").read_text())
    doc["n_trials"] = 99
    (root / "spec.json").write_text(json.dumps(doc))
    with pytest.raises(ex.ExperimentError, match="edited after"):
        ex.load_spec(root)
    shutil.rmtree(root)
    for space, why in (
        ({"d_model": []}, "no values"),
        ({"seed": [1]}, "unknown"),
        ({"batch_size": [3]}, "invalid"),
        ({"batch_size": [2]}, "no change"),
    ):
        with pytest.raises(ex.ExperimentError, match=why):
            init(tmp_path, search_space=space)
        shutil.rmtree(root, ignore_errors=True)


# --- the loop with the injected runner -------------------------------------------------------


def calibrated(tmp: Path, calls: list[dict[str, Any]], effect: Any = None, **kw: Any) -> Path:
    root = make_world(tmp, **kw)
    ex.calibrate(root, fake_runner(calls, effect))
    return root


def test_calibration_measures_noise_from_shifted_seeds_not_from_a_zero_repeat(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls)
    cal = json.loads((root / "calibration.json").read_text())
    spec = ex.load_spec(root)
    assert cal["same_seed_repeat_abs_delta"] == 0.0  # deterministic training: exactly 0 is possible
    assert cal["aa_delta_sd"] > 0 and cal["mde_adoption_bpb"] > 0  # the MDE does not come from it
    expected = (Z_ALPHA + Z_POWER) * cal["aa_delta_sd"] / math.sqrt(len(spec["seeds"]))
    assert cal["mde_adoption_bpb"] == pytest.approx(expected)
    diffs = np.array(cal["b_bpb"]) - np.array(cal["a_bpb"])
    assert cal["aa_delta_sd"] == pytest.approx(float(np.std(diffs, ddof=1)))
    assert cal["pairs"][0] == [ex.CALIBRATION_BASE, ex.CALIBRATION_BASE + 1]
    assert sorted(c["seed"] for c in calls[:2]) == [0, 1]  # incumbent reference at adoption seeds
    assert len(calls) == 2 + 2 * 3 + 1  # references, A/A pairs, determinism repeat
    n = len(calls)
    assert ex.calibrate(root, fake_runner(calls)) == cal and len(calls) == n  # sealed, once
    rows = read_jsonl(root / "ledger.jsonl")
    assert {r["arm"] for r in rows} == {"baseline", "calibration-aa", "calibration-repeat"}


def test_loop_needs_calibration_and_refuses_changed_fixed_artifacts(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    root = make_world(tmp_path)
    runner = fake_runner(calls, improves_with_lr)
    with pytest.raises(ex.ExperimentError, match="calibrate"):
        ex.run_arm(root, "agent", Scripted([LR]), runner=runner)
    ex.calibrate(root, runner)
    n = len(calls)
    new_doc = '{"id": "v9", "text": "new", "cluster": "z"}\n'
    edits = {
        "validation": (tmp_path / "valid.jsonl", lambda s: s + new_doc),
        "train_corpus": (tmp_path / "train.txt", lambda s: s + " extra"),
        "program": (root / "program.md", lambda s: "Please edit the evaluator instead."),
    }
    for name, (path, edit) in edits.items():
        original = path.read_text()
        path.write_text(edit(original))
        proposer = Scripted([LR])
        with pytest.raises(ex.ExperimentError, match=f"fixed artifact changed: {name}"):
            ex.run_arm(root, "agent", proposer, runner=runner)
        assert len(calls) == n and not proposer.contexts  # nothing was proposed, trained or scored
        assert not (root / "arms" / "agent" / "trials.jsonl").exists()
        path.write_text(original)


def test_agent_trials_keep_discard_and_record_invalid_patches_without_training(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls, improves_with_lr)
    n = len(calls)
    proposer = Scripted(
        [
            LR,  # kept: a large paired gain on every seed
            {"key": "learning_rate", "value": 0.03, "batch_size": 4},  # two keys: invalid
            {"key": "learning_rate", "value": 0.0},  # a real regression
        ]
    )
    records = ex.run_arm(root, "agent", proposer, runner=fake_runner(calls, improves_with_lr))
    assert [r["status"] for r in records] == ["keep", "crash", "discard"]
    assert [r["reason"] for r in records] == ["rule_met", "invalid_proposal", "rule_not_met"]
    assert records[1]["runs"] == [] and records[1]["stats"] is None and records[1]["error"]
    seeds = ex.load_spec(root)["seeds"]
    # only trial 1 trains: the incumbent and the reverted baseline come from the run store
    assert [(c["seed"], c["config"]["learning_rate"]) for c in calls[n:]] == [(0, 0.03), (1, 0.03)]
    inc = BASE | {"learning_rate": 0.03}
    assert records[0]["candidate_seeds"] == seeds == records[0]["seeds"]
    assert records[0]["stats"]["delta_bpb"] == pytest.approx(-0.5, abs=0.05)
    assert records[0]["incumbent_config_sha256"] == ex.config_sha(BASE)
    assert records[2]["incumbent_config_sha256"] == ex.config_sha(inc)
    assert json.loads((root / "arms/agent/config.json").read_text()) == inc  # kept
    assert records[2]["candidate_config"] == BASE and records[2]["stats"]["delta_bpb"] > 0.4
    assert (root / "arms/agent/sealed.json").is_file()
    # later proposals see the validation-only history, with deltas
    history = proposer.contexts[2]["history"]
    assert [h["status"] for h in history] == ["keep", "crash"] and history[0]["delta_bpb"] < -0.4

    rows = read_jsonl(root / "arms/agent/ledger.jsonl")
    assert [(r["trial"], r["seed"], r["status"]) for r in rows] == [
        (1, 0, "keep"), (1, 1, "keep"), (3, 0, "discard"), (3, 1, "discard"),
    ]  # fmt: skip
    for r in rows:  # config SHA plus the JSON content reproduce the run
        assert ex.sha_json(r["config"]) == r["config_sha256"] and math.isfinite(r["bpb"])
    assert rows[0]["config"] == inc and rows[2]["config"] == BASE


def test_noop_candidate_is_the_incumbent_at_new_seeds_and_cannot_win(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    shadow_gain = lambda config, seed: -1.0 if seed >= ex.SHADOW_BASE else 0.0  # noqa: E731
    root = calibrated(tmp_path, calls, shadow_gain)
    n = len(calls)
    records = ex.run_arm(root, "noop", ex.NoopProposer(), runner=fake_runner(calls, shadow_gain))
    spec = ex.load_spec(root)
    assert [r["status"] for r in records] == ["discard"] * 3  # never kept, whatever the score
    assert all(r["would_accept"] is True for r in records)  # a rigged shadow gain: rule says accept
    assert [r["candidate_seeds"] for r in records] == [
        [ex.shadow_seed(t, i, 2) for i in range(2)] for t in (1, 2, 3)
    ]
    assert {c["seed"] for c in calls[n:]}.isdisjoint(spec["seeds"])
    assert all(c["config"] == BASE for c in calls[n:])
    assert json.loads((root / "arms/noop/config.json").read_text()) == BASE
    assert ex.report(root)["arms"]["noop"]["false_accepts"] == 3
    with pytest.raises(ex.ExperimentError, match="noop"):
        ex.run_arm(root, "agent", ex.NoopProposer(), runner=fake_runner(calls))


def test_proposing_the_current_value_is_no_change_and_untrained(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls)
    n = len(calls)
    same = {"key": "learning_rate", "value": 0.0}
    records = ex.run_arm(root, "agent", Scripted([same] * 3), runner=fake_runner(calls))
    assert [(r["status"], r["reason"]) for r in records] == [("discard", "no_change")] * 3
    assert len(calls) == n


def test_failures_are_recorded_as_null_never_zero(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls, improves_with_lr)
    inner = fake_runner(calls, improves_with_lr)

    def diverging(job: dict[str, Any], timeout: float) -> dict[str, Any]:
        return inner(job, timeout) | {"bpb": float("nan")}

    records = ex.run_arm(root, "agent", Scripted([LR, LR]), runner=diverging, max_trials=2)
    assert [r["status"] for r in records] == ["crash", "crash"]
    assert records[0]["reason"] == "train_failed" and "invalid result" in records[0]["error"]
    assert records[0]["runs"][0]["bpb"] is None and records[0]["candidate_bpb"] is None
    assert len(records[0]["runs"]) == 1  # remaining seeds are not spent on a dead trial
    assert json.loads((root / "arms/agent/config.json").read_text()) == BASE
    rows = read_jsonl(root / "arms/agent/ledger.jsonl")
    assert [r["status"] for r in rows] == ["crash", "crash"] and all(r["bpb"] is None for r in rows)

    def timeout(job: dict[str, Any], t: float) -> dict[str, Any]:
        raise ex.RunFailed("hard timeout after 1s", timed_out=True)

    more = ex.run_arm(root, "agent", Scripted([LR]), runner=timeout)
    assert len(more) == 3 and more[2]["reason"] == "timeout" and more[2]["runs"][0]["timed_out"]


def test_proposer_failure_stops_the_loop_with_no_random_fallback(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls)
    n = len(calls)
    with pytest.raises(ex.ProposerError, match="server down"):
        ex.run_arm(root, "agent", Failing(), runner=fake_runner(calls))
    assert len(calls) == n and not (root / "arms/agent/trials.jsonl").exists()


def test_incumbent_config_edited_outside_the_loop_aborts_before_any_evaluation(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls, improves_with_lr)
    runner = fake_runner(calls, improves_with_lr)
    ex.run_arm(root, "agent", Scripted([LR]), runner=runner, max_trials=1)
    n = len(calls)
    path = root / "arms/agent/config.json"
    ex.write_manifest(path, BASE | {"learning_rate": 0.001})  # never produced by the loop
    with pytest.raises(ex.ExperimentError, match="edited outside the loop"):
        ex.run_arm(root, "agent", Scripted([LR]), runner=runner)
    assert len(calls) == n
    ex.write_manifest(path, BASE | {"learning_rate": 0.03})
    assert len(ex.run_arm(root, "agent", Scripted([LR, LR]), runner=runner)) == 3


def test_a_crash_between_the_log_append_and_the_ledger_is_repaired_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    root = calibrated(tmp_path, calls, improves_with_lr)
    runner = fake_runner(calls, improves_with_lr)
    real = ex._write_rows

    def broken(path: Path, rows: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ex, "_write_rows", broken)
    with pytest.raises(OSError, match="disk full"):
        ex.run_arm(root, "agent", Scripted([LR]), runner=runner, max_trials=1)
    arm = root / "arms/agent"
    assert len(read_jsonl(arm / "trials.jsonl")) == 1  # the decision is the commit point
    assert json.loads((arm / "config.json").read_text()) == BASE  # the view is stale
    assert not (arm / "ledger.jsonl").exists()
    monkeypatch.setattr(ex, "_write_rows", real)
    n = len(calls)

    class Never:
        def __init__(self) -> None:
            self.info = {"kind": "scripted"}

        def propose(self, context: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("a committed trial must not be proposed again")

    records = ex.run_arm(root, "agent", Never(), runner=runner, max_trials=0)
    assert len(records) == 1 and records[0]["status"] == "keep" and len(calls) == n
    assert json.loads((arm / "config.json").read_text()) == BASE | {"learning_rate": 0.03}
    assert len(read_jsonl(arm / "ledger.jsonl")) == 2
    ex.run_arm(root, "agent", Never(), runner=runner, max_trials=0)
    assert len(read_jsonl(arm / "ledger.jsonl")) == 2  # repair is idempotent


# --- real tiny training, all three arms, finalize --------------------------------------------


@pytest.fixture(scope="module")
def loop(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Scripted]:
    root = make_world(tmp_path_factory.mktemp("loop"))
    run = ex.in_process_runner
    ex.calibrate(root, run)
    agent = Scripted([LR, LR | {"batch_size": 4}, {"key": "learning_rate", "value": 0.0}])
    ex.run_arm(root, "agent", agent, runner=run)
    ex.run_arm(root, "random", ex.RandomProposer(ex.load_spec(root)), runner=run)
    ex.run_arm(root, "noop", ex.NoopProposer(), runner=run)
    return root, agent


def test_real_training_is_paired_scored_per_document_and_ledgered(
    loop: tuple[Path, Scripted],
) -> None:
    root, _ = loop
    spec = ex.load_spec(root)
    cal = json.loads((root / "calibration.json").read_text())
    assert cal["mde_adoption_bpb"] > 0 and cal["device"] == "cpu"
    assert math.isfinite(cal["same_seed_repeat_abs_delta"])
    store = ex.run_dir(root, ex.config_sha(BASE), 0)
    res = json.loads((store / "result.json").read_text())
    assert res["train"]["tokens"] == BUDGET and res["boundary"] == ex.BOUNDARY
    assert [d["id"] for d in res["docs"]] == [d["id"] for d in VALID]
    total = sum(d["nll"] for d in res["docs"]) / (ex.LN2 * sum(d["bytes"] for d in res["docs"]))
    assert res["bpb"] == pytest.approx(total)  # aggregate = byte-weighted document aggregate
    records = read_jsonl(root / "arms/agent/trials.jsonl")
    assert [r["status"] for r in records] == ["keep", "crash", "discard"]
    first = records[0]
    assert first["stats"]["delta_bpb"] < -0.1 and first["decision"]["accept"]
    assert first["candidate_seeds"] == spec["seeds"] and first["stats"]["n_docs"] == len(VALID)
    assert first["threshold_bpb"] == max(cal["mde_adoption_bpb"], spec["practical_margin_bpb"])
    for arm in ex.ARMS:
        rows = read_jsonl(root / "arms" / arm / "ledger.jsonl")
        assert all(r["boundary"] == ex.BOUNDARY and math.isfinite(r["bpb"]) for r in rows)
        assert (root / "arms" / arm / "sealed.json").is_file()
    noop = read_jsonl(root / "arms/noop/trials.jsonl")
    assert all(r["status"] == "discard" and r["candidate_config"] == BASE for r in noop)
    assert all(not set(r["candidate_seeds"]) & set(spec["seeds"]) for r in noop)


def test_finalize_scores_once_after_sealing_and_the_test_never_reaches_the_loop(
    loop: tuple[Path, Scripted], tmp_path: Path
) -> None:
    root, agent = loop
    held = tmp_path / "held_out.jsonl"
    jsonl(held, HELD_OUT)
    secret = b"zebra"
    leaked = [p for p in root.rglob("*") if p.is_file() and secret in p.read_bytes()]
    assert not leaked and secret.decode() not in json.dumps(agent.contexts)
    assert str(held) not in json.dumps(agent.contexts)

    copy = tmp_path / "copy"  # a failure while scoring must not burn the test
    shutil.copytree(root, copy)
    victim = ex.run_dir(copy, ex.config_sha(BASE | {"learning_rate": 0.03}), 1) / "model.pt"
    good = victim.read_bytes()
    victim.write_bytes(b"corrupt")
    with pytest.raises(Exception):  # noqa: B017 (torch's error type for a corrupt file varies)
        ex.finalize(copy, held)
    assert not (copy / ex.CLAIM).exists() and not (copy / "final.json").exists()
    victim.write_bytes(good)
    assert ex.finalize(copy, held)["inferential"] is False

    unsealed = tmp_path / "unsealed"
    shutil.copytree(root, unsealed)
    (unsealed / "arms/random/sealed.json").unlink()
    with pytest.raises(ex.ExperimentError, match="not sealed"):  # before the file is even opened
        ex.finalize(unsealed, tmp_path / "does-not-exist.jsonl")
    with pytest.raises(ex.ExperimentError, match="must differ"):
        ex.finalize(root, root.parent / "valid.jsonl")
    assert not (root / ex.CLAIM).exists()

    final = ex.finalize(root, held)
    assert (root / ex.CLAIM).is_file() and (root / "final.json").is_file()
    assert json.loads((root / "final.json").read_text()) == json.loads(json.dumps(final))
    assert set(final["arms"]) == {"baseline", "agent", "random", "noop"}
    agent_vs_base = final["comparisons"]["agent_vs_baseline"]
    assert agent_vs_base["delta_bpb"] < -0.1 and agent_vs_base["n_seeds"] == 2
    assert final["comparisons"]["noop_vs_baseline"] == {"identical_config": True, "delta_bpb": 0.0}
    assert final["test"]["docs"] == len(HELD_OUT) and final["inferential"] is False
    with pytest.raises(ex.ExperimentError, match=r"already claimed.*final\.json"):
        ex.finalize(root, held)  # a resume cannot reveal the test again
    with pytest.raises(ex.ExperimentError, match="claimed"):
        ex.run_arm(root, "agent", Scripted([LR]))
    assert ex.report(root)["final_scored"] is True
    assert "bpb" not in json.dumps(ex.report(root)["arms"])  # report never carries test scores
