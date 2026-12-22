"""Tests for the M0 serving harness: parity, traces, ABBA stats, proxies, and auditor."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from minillm.models.model import LLMConfig, LLMModel
from minillm.serving import (
    AuditPolicy,
    EngineRunResult,
    GenerationRequest,
    HarnessLock,
    HarnessTamperError,
    MicroDecodeProxy,
    PairedComparisonReport,
    ProxyDriftGuard,
    RequestOutput,
    ScaledStreamProxy,
    SingleSpeculativeEngine,
    StaticBatchEngine,
    benchmark_engine,
    build_standard_suite,
    compare_engines_abba,
    create_harness_lock,
    evaluate_victory,
    format_benchmark_markdown,
    kendall_tau_b,
    load_trace,
    run_isolated_command,
    save_trace,
    verify_engine_parity,
    verify_harness_lock,
)

BASE: dict[str, Any] = dict(
    vocab_size=32, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64
)
MODERN: dict[str, Any] = dict(
    pos_encoding="rope", norm="rmsnorm", mlp_type="swiglu", num_kv_heads=2, bias=False
)
VARIANTS: dict[str, dict[str, Any]] = {
    "gpt2": {},
    "rope": dict(pos_encoding="rope"),
    "modern-gqa": MODERN,
    "sdpa": dict(use_sdpa=True),
    "hc-gated": dict(hc_streams=2, residual_type="gated"),
    "attnres": dict(residual_type="attnres"),
    "loop": dict(loop_count=2),
    "moe": dict(n_experts=4, moe_top_k=2),
}
PROMPTS = [[3, 5, 1], [7], [2, 4, 6, 8, 9, 10, 11], [0, 1, 0, 1, 2]]


def _model_for(extra: dict[str, Any], seed: int = 0, **base: Any) -> LLMModel:
    torch.manual_seed(seed)
    model = LLMModel(LLMConfig(**{**BASE, **base, **extra})).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.mul_(6.0)
    return model


# ---------------------------------------------------------------------------- Parity & Engines


@pytest.mark.parametrize("extra", VARIANTS.values(), ids=VARIANTS.keys())
def test_static_batch_engine_exact_parity_across_all_variants(extra: dict[str, Any]) -> None:
    model = _model_for(extra)
    engine = StaticBatchEngine(model, max_batch_size=2, pad_id=0)
    report = verify_engine_parity(model, engine, PROMPTS, max_new_tokens=5)
    assert report.passed, report.mismatches
    assert report.num_prompts == len(PROMPTS)


def test_static_batch_engine_mixed_decode_budgets_and_original_order() -> None:
    model = _model_for(MODERN)
    engine = StaticBatchEngine(model, max_batch_size=4, pad_id=0)
    # Arrival order intentionally differs from list order to test order preservation.
    requests = [
        GenerationRequest("r0", (3, 5, 1), max_new_tokens=2, arrival_time_s=0.02),
        GenerationRequest("r1", (7, 2, 4, 6), max_new_tokens=5, arrival_time_s=0.0),
        GenerationRequest("r2", (0, 1, 0), max_new_tokens=1, arrival_time_s=0.01),
    ]
    res = engine.run(requests, respect_arrivals=False)
    assert [o.request_id for o in res.outputs] == ["r0", "r1", "r2"]
    for req, out in zip(requests, res.outputs, strict=True):
        ref = model.generate(torch.tensor([list(req.prompt)]), req.max_new_tokens, temperature=0.0)
        assert out.tokens == tuple(int(t) for t in ref[0].tolist())
        assert out.generated_tokens == req.max_new_tokens


def test_single_speculative_engine_matches_greedy_reference() -> None:
    model = _model_for({**MODERN, "mtp_depth": 2}, context_length=24)
    engine = SingleSpeculativeEngine(model)
    report = verify_engine_parity(model, engine, [[3, 5, 1, 9], [7, 2, 4]], max_new_tokens=6)
    assert report.passed, report.mismatches


def test_parity_oracle_catches_corrupted_token() -> None:
    model = _model_for({})
    real = StaticBatchEngine(model, max_batch_size=2)

    class CorruptedEngine:
        name = "corrupted"

        def run(
            self, requests: Sequence[GenerationRequest], *, respect_arrivals: bool = False
        ) -> EngineRunResult:
            res = real.run(requests, respect_arrivals=respect_arrivals)
            first = res.outputs[0]
            bad_tokens = (*first.tokens[:-1], (first.tokens[-1] + 1) % model.config.vocab_size)
            bad_out = RequestOutput(
                request_id=first.request_id,
                prompt_len=first.prompt_len,
                tokens=bad_tokens,
                ttft_seconds=first.ttft_seconds,
                total_seconds=first.total_seconds,
            )
            return EngineRunResult(
                engine_name=self.name,
                outputs=(bad_out, *res.outputs[1:]),
                total_seconds=res.total_seconds,
            )

    report = verify_engine_parity(model, CorruptedEngine(), PROMPTS[:2], max_new_tokens=4)
    assert not report.passed
    assert len(report.mismatches) == 1


# ---------------------------------------------------------------------------- Replay Traces


def test_standard_suite_is_deterministic_and_tamper_checked(tmp_path: Path) -> None:
    s1 = build_standard_suite(vocab_size=64, context_length=64, scale="tiny", seed=2026)
    s2 = build_standard_suite(vocab_size=64, context_length=64, scale="tiny", seed=2026)
    assert set(s1.keys()) == {
        "W1_agentic_prefix",
        "W2_skewed_stream",
        "W3_high_concurrency",
        "W_holdout",
    }
    for name in s1:
        assert s1[name].sha256 == s2[name].sha256
    assert s1["W2_skewed_stream"].sha256 != s1["W_holdout"].sha256

    # W1 must actually share prefixes across multiple requests.
    w1_prefixes = [r.prompt[:8] for r in s1["W1_agentic_prefix"].requests]
    assert len(set(w1_prefixes)) < len(w1_prefixes)

    # Round-trip save/load verifies digest; mutating 1 token triggers tamper error.
    trace_path = save_trace(s1["W1_agentic_prefix"], tmp_path / "w1.json")
    loaded = load_trace(trace_path)
    assert loaded.sha256 == s1["W1_agentic_prefix"].sha256

    corrupted = json.loads(trace_path.read_text(encoding="utf-8"))
    corrupted["requests"][0]["prompt"][0] = (corrupted["requests"][0]["prompt"][0] + 1) % 64
    trace_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_trace(trace_path)


# ---------------------------------------------------------------------------- ABBA Benchmark


class _SyntheticTimedEngine:
    """Deterministic mock engine for verifying ABBA stats and guardrails without timing noise."""

    def __init__(
        self,
        name: str,
        step_seconds: float,
        peak_mem_bytes: int = 1_000_000,
        jitter: tuple[float, ...] = (1.0, 1.01, 0.99, 1.005, 0.995),
    ) -> None:
        self._name = name
        self._step = step_seconds
        self._mem = peak_mem_bytes
        self._jitter = jitter
        self._calls = 0

    @property
    def name(self) -> str:
        return self._name

    def run(
        self, requests: Sequence[GenerationRequest], *, respect_arrivals: bool = False
    ) -> EngineRunResult:
        mult = self._jitter[self._calls % len(self._jitter)]
        self._calls += 1
        dt = self._step * mult
        outs = tuple(
            RequestOutput(
                request_id=r.request_id,
                prompt_len=len(r.prompt),
                tokens=r.prompt + (1,) * r.max_new_tokens,
                ttft_seconds=dt * 2.0,
                total_seconds=dt * (2.0 + r.max_new_tokens),
                itl_seconds=(dt,) * max(0, r.max_new_tokens - 1),
            )
            for r in requests
        )
        return EngineRunResult(
            engine_name=self._name,
            outputs=outs,
            total_seconds=dt * max(1, sum(r.max_new_tokens for r in requests)),
            peak_memory_bytes=self._mem,
        )


def test_benchmark_engine_and_markdown_rendering() -> None:
    model = _model_for(MODERN, context_length=32)
    suite = build_standard_suite(vocab_size=32, context_length=32, scale="tiny", seed=7)
    main_traces = {"W1_agentic_prefix": suite["W1_agentic_prefix"]}
    engine = StaticBatchEngine(model, max_batch_size=4)
    report = benchmark_engine(engine, main_traces, warmup=0, repeats=2)
    assert report.aggregate_composite_score > 0.0
    assert "W1_agentic_prefix" in report.workloads
    md = format_benchmark_markdown(report)
    assert "W1_agentic_prefix" in md and "Aggregate composite score" in md


def test_abba_comparison_detects_win_aa_null_and_memory_regression() -> None:
    suite = build_standard_suite(vocab_size=32, context_length=32, scale="tiny", seed=11)
    traces = {"W1": suite["W1_agentic_prefix"], "W2": suite["W2_skewed_stream"]}

    base = _SyntheticTimedEngine("base", step_seconds=0.010, peak_mem_bytes=1000)
    fast = _SyntheticTimedEngine("fast", step_seconds=0.007, peak_mem_bytes=1000)
    win = compare_engines_abba(base, fast, traces, warmup=0, repeats=5, min_effect=0.05)
    assert win.verdict == "WIN"
    assert win.overall_mean_relative_gain > 0.30
    assert win.overall_ci_low > 0.0
    assert not win.guardrail_violations

    # A/A negative control: identical timings must not report a win.
    same_a = _SyntheticTimedEngine("a", step_seconds=0.010, jitter=(1.0, 1.0, 1.0, 1.0, 1.0))
    same_b = _SyntheticTimedEngine("b", step_seconds=0.010, jitter=(1.0, 1.0, 1.0, 1.0, 1.0))
    aa = compare_engines_abba(same_a, same_b, traces, warmup=0, repeats=5, min_effect=0.05)
    assert aa.verdict == "NO_MEASURABLE_DIFFERENCE"
    assert aa.overall_mean_relative_gain == pytest.approx(0.0)

    # Faster candidate that blows peak memory budget (> +2%) must trigger REGRESSION guardrail.
    leaky = _SyntheticTimedEngine("leaky", step_seconds=0.006, peak_mem_bytes=1200)
    mem_reg = compare_engines_abba(
        base, leaky, traces, warmup=0, repeats=5, max_memory_regression=0.02
    )
    assert mem_reg.verdict == "REGRESSION"
    assert any("peak memory ratio" in v for v in mem_reg.guardrail_violations)


# ----------------------------------------------------------------------- Kendall tau & Proxy Guard


def test_kendall_tau_b_exact_values_and_ties() -> None:
    r_pos = kendall_tau_b([1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60])
    assert r_pos.tau == pytest.approx(1.0)
    assert r_pos.p_value < 0.01

    r_neg = kendall_tau_b([1, 2, 3, 4, 5, 6], [60, 50, 40, 30, 20, 10])
    assert r_neg.tau == pytest.approx(-1.0)
    assert r_neg.p_value < 0.01

    # Hand-verified tie case: x=[1, 1, 2, 3], y=[1, 2, 2, 3]
    # Pairs (0,1): tie x; (0,2): C; (0,3): C; (1,2): tie y; (1,3): C; (2,3): C => C=4, D=0
    # n0=6, tx=1, uy=1 => tau_b = 4 / sqrt(5 * 5) = 0.8
    r_tie = kendall_tau_b([1, 1, 2, 3], [1, 2, 2, 3])
    assert r_tie.concordant == 4 and r_tie.discordant == 0
    assert r_tie.ties_x == 1 and r_tie.ties_y == 1
    assert r_tie.tau == pytest.approx(0.8)

    # Constant vector returns tau=0, p=1 (never NaN).
    r_const = kendall_tau_b([5, 5, 5, 5], [1, 2, 3, 4])
    assert r_const.tau == 0.0 and r_const.p_value == 1.0 and math.isfinite(r_const.tau)

    with pytest.raises(ValueError):
        kendall_tau_b([1, 2], [1])
    with pytest.raises(ValueError):
        kendall_tau_b([1.0, float("nan")], [1.0, 2.0])


def test_proxy_drift_guard_calibration_drift_and_goodhart_quarantine() -> None:
    # 1. Bad proxy rejected at calibration.
    bad_guard = ProxyDriftGuard("bad_proxy", admit_tau=0.80, min_calibration_n=6)
    res_bad = bad_guard.calibrate([(f"c{i}", float(i), float((i * 3) % 5)) for i in range(6)])
    assert res_bad.status == "QUARANTINED"
    assert "low_calibration_tau" in res_bad.reason

    # 2. Good proxy admitted, then quarantined on 3 consecutive Goodhart false positives.
    goodhart_guard = ProxyDriftGuard(
        "goodhart_proxy",
        admit_tau=0.80,
        quarantine_tau=0.70,
        min_calibration_n=6,
        max_consecutive_false_positives=3,
    )
    cal = [(f"c{i}", float(i + 1), float(i + 1)) for i in range(6)]
    assert goodhart_guard.calibrate(cal).status == "ACTIVE"
    for step in range(2):
        chk = goodhart_guard.record_audit(
            f"fp_{step}",
            proxy_score=10.0 + step,
            ground_truth_score=5.0,
            baseline_proxy_score=6.0,
            baseline_ground_truth_score=6.0,
        )
        assert chk.status == "ACTIVE"
    chk3 = goodhart_guard.record_audit(
        "fp_2",
        proxy_score=15.0,
        ground_truth_score=5.0,
        baseline_proxy_score=6.0,
        baseline_ground_truth_score=6.0,
    )
    assert chk3.status == "QUARANTINED"
    assert "consecutive_goodhart_false_positives" in chk3.reason

    # 3. Rolling tau drift quarantine (without false-positive baseline args).
    drift_guard = ProxyDriftGuard(
        "drift_proxy", admit_tau=0.80, quarantine_tau=0.70, rolling_window=6, min_calibration_n=6
    )
    assert drift_guard.calibrate(cal).status == "ACTIVE"
    # Append anti-correlated points until rolling window tau drops below 0.70.
    status = "ACTIVE"
    for k in range(6):
        chk = drift_guard.record_audit(f"d_{k}", proxy_score=100.0 + k, ground_truth_score=10.0 - k)
        status = chk.status
    assert status == "QUARANTINED"
    assert "rolling_tau_drift" in drift_guard.quarantine_reason


def test_builtin_proxy_yardsticks_score_real_engine() -> None:
    model = _model_for(MODERN, context_length=32)
    suite = build_standard_suite(vocab_size=32, context_length=32, scale="tiny", seed=5)
    engine = StaticBatchEngine(model, max_batch_size=4)
    p1 = MicroDecodeProxy(
        vocab_size=32, context_length=32, batch_size=2, decode_tokens=4, repeats=1
    )
    p2 = ScaledStreamProxy(
        suite["W2_skewed_stream"], max_requests=3, max_decode_tokens=4, repeats=1
    )
    assert p1.score(engine) > 0.0
    assert p2.score(engine) > 0.0


# ------------------------------------------------------------------------- Harness Lock & Auditor


def test_harness_lock_detects_modification_and_deletion(tmp_path: Path) -> None:
    f1 = tmp_path / "trace.json"
    f2 = tmp_path / "parity.py"
    f1.write_text('{"ok": true}\n', encoding="utf-8")
    f2.write_text("assert True\n", encoding="utf-8")

    lock = create_harness_lock({"trace": f1, "parity": f2}, metadata={"milestone": "M0"})
    restored = HarnessLock.from_json(lock.to_json())
    verify_harness_lock(restored)  # clean pass

    f1.write_text('{"ok": false}\n', encoding="utf-8")
    with pytest.raises(HarnessTamperError, match="modified"):
        verify_harness_lock(restored)

    f1.unlink()
    with pytest.raises(HarnessTamperError, match="missing"):
        verify_harness_lock(restored)


def test_clean_room_victory_auditor_enforces_holdout_parity_and_lock() -> None:
    def _report(
        gain: float, ci_low: float, violations: tuple[str, ...] = ()
    ) -> PairedComparisonReport:
        return PairedComparisonReport(
            baseline_name="base",
            candidate_name="cand",
            repeats=5,
            min_effect=0.05,
            max_memory_regression=0.02,
            workloads={},
            overall_mean_relative_gain=gain,
            overall_ci_low=ci_low,
            overall_ci_high=gain + 0.05,
            guardrail_violations=violations,
            verdict="WIN"
            if (not violations and ci_low > 0 and gain >= 0.05)
            else "NO_MEASURABLE_DIFFERENCE",
        )

    policy = AuditPolicy(min_main_gain=0.05, min_holdout_gain=0.03)
    good_main = _report(0.18, 0.12)
    good_hold = _report(0.14, 0.08)
    bad_hold = _report(0.01, -0.02)

    ok = evaluate_victory(
        good_main, good_hold, parity_passed=True, lock_verified=True, policy=policy
    )
    assert ok.verified_victory

    overfit = evaluate_victory(
        good_main, bad_hold, parity_passed=True, lock_verified=True, policy=policy
    )
    assert not overfit.verified_victory
    assert any("holdout" in r for r in overfit.reasons)

    no_parity = evaluate_victory(
        good_main, good_hold, parity_passed=False, lock_verified=True, policy=policy
    )
    assert not no_parity.verified_victory and "parity_gate_failed" in no_parity.reasons

    tampered = evaluate_victory(
        good_main, good_hold, parity_passed=True, lock_verified=False, policy=policy
    )
    assert not tampered.verified_victory and "harness_lock_failed" in tampered.reasons


def test_run_isolated_command_captures_output(tmp_path: Path) -> None:
    res = run_isolated_command([sys.executable, "-c", "print('clean-room-ok')"], cwd=tmp_path)
    assert res.ok
    assert "clean-room-ok" in res.stdout
