"""Ground-truth serving benchmark runner with interleaved ABBA paired comparisons.

Designed for both Apple Silicon MPS (where thermal drift confounds sequential A-then-B timing)
and CUDA (RTX 4090). Reuses `minillm.eval.stats.t_quantile` for small-sample Student-t paired CIs
and `minillm.train.manifest.build_manifest` for reproducible hardware/git provenance.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from minillm.eval.stats import t_quantile
from minillm.serving.engine import EngineRunResult, ServingEngine
from minillm.serving.traces import WorkloadTrace
from minillm.train.manifest import build_manifest


@dataclass(frozen=True)
class ScoreWeights:
    """Pre-registered geometric-mean composite score weights (must be non-negative and sum > 0)."""

    throughput: float = 0.50
    inv_ttft_p95: float = 0.25
    inv_itl_p95: float = 0.25

    def __post_init__(self) -> None:
        total = self.throughput + self.inv_ttft_p95 + self.inv_itl_p95
        if (
            self.throughput < 0.0
            or self.inv_ttft_p95 < 0.0
            or self.inv_itl_p95 < 0.0
            or total <= 0.0
        ):
            raise ValueError(f"ScoreWeights must be non-negative with positive sum, got {self}")


def run_composite_score(result: EngineRunResult, weights: ScoreWeights = ScoreWeights()) -> float:
    """Higher-is-better geometric-mean composite score for one engine run.

    Combines e2e throughput (tok/s), inverse p95 TTFT (1/s), and inverse p95 ITL (1/s).
    Missing/zero tail terms gracefully fall back to the remaining active weights so
    single-token or zero-decode edge cases never produce NaN/inf.
    """
    terms: list[tuple[float, float]] = []
    if weights.throughput > 0.0 and result.e2e_tokens_per_second > 0.0:
        terms.append((result.e2e_tokens_per_second, weights.throughput))
    if (
        weights.inv_ttft_p95 > 0.0
        and result.ttft_p95_seconds is not None
        and result.ttft_p95_seconds > 0.0
    ):
        terms.append((1.0 / result.ttft_p95_seconds, weights.inv_ttft_p95))
    if (
        weights.inv_itl_p95 > 0.0
        and result.itl_p95_seconds is not None
        and result.itl_p95_seconds > 0.0
    ):
        terms.append((1.0 / result.itl_p95_seconds, weights.inv_itl_p95))
    if not terms:
        return 0.0
    w_sum = sum(w for _, w in terms)
    log_score = sum((w / w_sum) * math.log(val) for val, w in terms)
    return math.exp(log_score)


def _median_opt(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return float(statistics.median(kept)) if kept else None


def _iqr(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, 75.0) - np.percentile(arr, 25.0))


@dataclass(frozen=True)
class WorkloadBenchmark:
    """Aggregated summary over repeated runs of one engine on one workload."""

    workload_name: str
    trace_sha256: str
    repeats: int
    prompt_tokens: int
    generated_tokens: int
    e2e_tokens_per_second_median: float
    e2e_tokens_per_second_iqr: float
    total_seconds_median: float
    ttft_p50_median: float | None
    ttft_p95_median: float | None
    itl_p50_median: float | None
    itl_p95_median: float | None
    prefix_hit_rate_median: float
    peak_memory_bytes_max: int | None
    composite_score_median: float
    per_repeat_scores: tuple[float, ...]
    per_repeat_e2e_tok_s: tuple[float, ...]
    per_repeat_total_seconds: tuple[float, ...]


@dataclass(frozen=True)
class BenchmarkReport:
    """Full single-engine benchmark report across a workload suite."""

    engine_name: str
    respect_arrivals: bool
    warmup: int
    repeats: int
    workloads: dict[str, WorkloadBenchmark]
    aggregate_composite_score: float
    manifest: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_name": self.engine_name,
            "respect_arrivals": self.respect_arrivals,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "aggregate_composite_score": self.aggregate_composite_score,
            "workloads": {k: asdict(v) for k, v in self.workloads.items()},
            "manifest": self.manifest,
        }


def _summarize_runs(
    trace: WorkloadTrace,
    runs: Sequence[EngineRunResult],
    weights: ScoreWeights,
) -> WorkloadBenchmark:
    scores = tuple(run_composite_score(r, weights) for r in runs)
    e2e = tuple(r.e2e_tokens_per_second for r in runs)
    totals = tuple(r.total_seconds for r in runs)
    mems = [r.peak_memory_bytes for r in runs if r.peak_memory_bytes is not None]
    first = runs[0]
    return WorkloadBenchmark(
        workload_name=trace.name,
        trace_sha256=trace.sha256,
        repeats=len(runs),
        prompt_tokens=first.prompt_tokens,
        generated_tokens=first.generated_tokens,
        e2e_tokens_per_second_median=float(statistics.median(e2e)),
        e2e_tokens_per_second_iqr=_iqr(e2e),
        total_seconds_median=float(statistics.median(totals)),
        ttft_p50_median=_median_opt([r.ttft_p50_seconds for r in runs]),
        ttft_p95_median=_median_opt([r.ttft_p95_seconds for r in runs]),
        itl_p50_median=_median_opt([r.itl_p50_seconds for r in runs]),
        itl_p95_median=_median_opt([r.itl_p95_seconds for r in runs]),
        prefix_hit_rate_median=float(statistics.median(r.prefix_hit_rate for r in runs)),
        peak_memory_bytes_max=max(mems) if mems else None,
        composite_score_median=float(statistics.median(scores)),
        per_repeat_scores=scores,
        per_repeat_e2e_tok_s=e2e,
        per_repeat_total_seconds=totals,
    )


def benchmark_engine(
    engine: ServingEngine,
    traces: Mapping[str, WorkloadTrace],
    *,
    warmup: int = 1,
    repeats: int = 3,
    respect_arrivals: bool = False,
    weights: ScoreWeights = ScoreWeights(),
    context: Mapping[str, Any] | None = None,
) -> BenchmarkReport:
    """Measure one serving engine across locked workload traces with explicit warmup."""
    if repeats < 1 or not traces:
        raise ValueError("benchmark_engine requires repeats >= 1 and at least one trace")

    workloads: dict[str, WorkloadBenchmark] = {}
    for name, trace in traces.items():
        # Warmup on the first 2 requests (keeps warmup fast while compiling/allocating kernels).
        warm_reqs = trace.requests[: min(2, len(trace.requests))]
        for _ in range(warmup):
            engine.run(warm_reqs, respect_arrivals=False)
        runs = [
            engine.run(trace.requests, respect_arrivals=respect_arrivals) for _ in range(repeats)
        ]
        workloads[name] = _summarize_runs(trace, runs, weights)

    scores = [
        w.composite_score_median for w in workloads.values() if w.composite_score_median > 0.0
    ]
    agg = math.exp(sum(math.log(s) for s in scores) / len(scores)) if scores else 0.0
    manifest = build_manifest(
        config={
            "engine_name": engine.name,
            "warmup": warmup,
            "repeats": repeats,
            "respect_arrivals": respect_arrivals,
            "weights": asdict(weights),
            "trace_hashes": {k: t.sha256 for k, t in traces.items()},
        },
        data_files={},
        context=context,
    )
    return BenchmarkReport(
        engine_name=engine.name,
        respect_arrivals=respect_arrivals,
        warmup=warmup,
        repeats=repeats,
        workloads=workloads,
        aggregate_composite_score=agg,
        manifest=manifest,
    )


Verdict = Literal["WIN", "NO_MEASURABLE_DIFFERENCE", "REGRESSION"]


@dataclass(frozen=True)
class PairedWorkloadDelta:
    """Paired ABBA relative gain of `candidate` vs `baseline` on one workload."""

    workload_name: str
    repeats: int
    mean_relative_gain: float  # mean of (cand_score - base_score) / base_score
    ci_low: float  # 95% Student-t paired CI lower bound
    ci_high: float  # 95% Student-t paired CI upper bound
    baseline_score_median: float
    candidate_score_median: float
    baseline_e2e_tok_s: float
    candidate_e2e_tok_s: float
    memory_ratio: float | None  # cand_peak / base_peak (> 1 means more memory)
    verdict: Verdict


@dataclass(frozen=True)
class PairedComparisonReport:
    """Full interleaved ABBA comparison report with pre-registered guardrails."""

    baseline_name: str
    candidate_name: str
    repeats: int
    min_effect: float
    max_memory_regression: float
    workloads: dict[str, PairedWorkloadDelta]
    overall_mean_relative_gain: float
    overall_ci_low: float
    overall_ci_high: float
    guardrail_violations: tuple[str, ...]
    verdict: Verdict


def _student_t_ci(values: Sequence[float]) -> tuple[float, float, float]:
    """Mean and 95% two-sided Student-t CI over `values` (n >= 2)."""
    n = len(values)
    if n < 2:
        raise ValueError(f"paired CI requires at least 2 repeats, got {n}")
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    se = math.sqrt(float(arr.var(ddof=1)) / n)
    t_crit = t_quantile(0.975, df=n - 1)
    return mean, mean - t_crit * se, mean + t_crit * se


def compare_engines_abba(
    baseline: ServingEngine,
    candidate: ServingEngine,
    traces: Mapping[str, WorkloadTrace],
    *,
    warmup: int = 1,
    repeats: int = 5,
    respect_arrivals: bool = False,
    weights: ScoreWeights = ScoreWeights(),
    min_effect: float = 0.05,
    max_memory_regression: float = 0.02,
    max_workload_regression: float = -0.02,
) -> PairedComparisonReport:
    """Run interleaved ABBA paired evaluation to cancel thermal drift and compute Student-t CIs.

    For repeat r:
      - even r runs (baseline, candidate)
      - odd r runs (candidate, baseline)
    Each repeat yields a paired relative score gain `(cand - base) / base`.
    """
    if repeats < 2 or not traces:
        raise ValueError("compare_engines_abba requires repeats >= 2 and at least one trace")

    deltas: dict[str, PairedWorkloadDelta] = {}
    per_repeat_overall_gains = [0.0] * repeats
    violations: list[str] = []

    for name, trace in traces.items():
        warm_reqs = trace.requests[: min(2, len(trace.requests))]
        for _ in range(warmup):
            baseline.run(warm_reqs, respect_arrivals=False)
            candidate.run(warm_reqs, respect_arrivals=False)

        base_runs: list[EngineRunResult] = []
        cand_runs: list[EngineRunResult] = []
        for r in range(repeats):
            if r % 2 == 0:
                b_res = baseline.run(trace.requests, respect_arrivals=respect_arrivals)
                c_res = candidate.run(trace.requests, respect_arrivals=respect_arrivals)
            else:
                c_res = candidate.run(trace.requests, respect_arrivals=respect_arrivals)
                b_res = baseline.run(trace.requests, respect_arrivals=respect_arrivals)
            base_runs.append(b_res)
            cand_runs.append(c_res)

        base_scores = [run_composite_score(x, weights) for x in base_runs]
        cand_scores = [run_composite_score(x, weights) for x in cand_runs]
        rel_gains = [
            (c - b) / b if b > 0.0 else 0.0 for b, c in zip(base_scores, cand_scores, strict=True)
        ]
        for r, g in enumerate(rel_gains):
            per_repeat_overall_gains[r] += g / len(traces)

        mean_g, lo, hi = _student_t_ci(rel_gains)
        base_mems = [x.peak_memory_bytes for x in base_runs if x.peak_memory_bytes is not None]
        cand_mems = [x.peak_memory_bytes for x in cand_runs if x.peak_memory_bytes is not None]
        mem_ratio = (
            max(cand_mems) / max(base_mems)
            if (base_mems and cand_mems and max(base_mems) > 0)
            else None
        )
        if mem_ratio is not None and mem_ratio > 1.0 + max_memory_regression:
            violations.append(
                f"{name}: peak memory ratio {mem_ratio:.3f} exceeds 1 + {max_memory_regression:.3f}"
            )
        if hi < max_workload_regression:
            violations.append(
                f"{name}: statistically significant regression "
                f"({mean_g:+.2%}, CI [{lo:+.2%}, {hi:+.2%}])"
            )

        w_verdict: Verdict
        if hi < 0.0:
            w_verdict = "REGRESSION"
        elif lo > 0.0 and mean_g >= min_effect:
            w_verdict = "WIN"
        else:
            w_verdict = "NO_MEASURABLE_DIFFERENCE"

        deltas[name] = PairedWorkloadDelta(
            workload_name=name,
            repeats=repeats,
            mean_relative_gain=mean_g,
            ci_low=lo,
            ci_high=hi,
            baseline_score_median=float(statistics.median(base_scores)),
            candidate_score_median=float(statistics.median(cand_scores)),
            baseline_e2e_tok_s=float(statistics.median(x.e2e_tokens_per_second for x in base_runs)),
            candidate_e2e_tok_s=float(
                statistics.median(x.e2e_tokens_per_second for x in cand_runs)
            ),
            memory_ratio=mem_ratio,
            verdict=w_verdict,
        )

    ov_mean, ov_lo, ov_hi = _student_t_ci(per_repeat_overall_gains)
    if violations or ov_hi < 0.0:
        overall_verdict: Verdict = "REGRESSION"
    elif ov_lo > 0.0 and ov_mean >= min_effect:
        overall_verdict = "WIN"
    else:
        overall_verdict = "NO_MEASURABLE_DIFFERENCE"

    return PairedComparisonReport(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        repeats=repeats,
        min_effect=min_effect,
        max_memory_regression=max_memory_regression,
        workloads=deltas,
        overall_mean_relative_gain=ov_mean,
        overall_ci_low=ov_lo,
        overall_ci_high=ov_hi,
        guardrail_violations=tuple(violations),
        verdict=overall_verdict,
    )


def format_benchmark_markdown(report: BenchmarkReport) -> str:
    """Render a compact Markdown summary table for a `BenchmarkReport`."""
    lines = [
        f"### Serving Benchmark: `{report.engine_name}` (repeats={report.repeats})",
        "",
        "| Workload | Prompt tok | Gen tok | E2E tok/s (med ± IQR) "
        "| TTFT p95 (ms) | ITL p95 (ms) | Prefix hit | Composite |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, w in report.workloads.items():
        ttft = f"{w.ttft_p95_median * 1e3:.2f}" if w.ttft_p95_median is not None else "n/a"
        itl = f"{w.itl_p95_median * 1e3:.2f}" if w.itl_p95_median is not None else "n/a"
        lines.append(
            f"| `{name}` | {w.prompt_tokens} | {w.generated_tokens} | "
            f"{w.e2e_tokens_per_second_median:.1f} ± {w.e2e_tokens_per_second_iqr:.1f} | "
            f"{ttft} | {itl} | {w.prefix_hit_rate_median:.1%} | {w.composite_score_median:.2f} |"
        )
    lines.append("")
    lines.append(f"**Aggregate composite score:** `{report.aggregate_composite_score:.2f}`")
    return "\n".join(lines)
