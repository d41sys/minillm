"""Fast proxy yardsticks (20-50x faster) and Kendall's tau_b Goodhart drift guard.

In a DuoDiscover-style optimization loop, fast proxy yardsticks screen candidate patches before
running the full ground-truth replay suite. To guard against Goodhart's Law (optimizing a
drifting proxy), every proxy must pass initial rank-correlation calibration against ground truth
(Kendall's tau_b >= admit_tau, p < max_p_value) and is continuously monitored online: if its
rolling tau_b drops below `quarantine_tau` or it produces repeated false-positive wins, it is
automatically quarantined.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from minigpt.serving.benchmark import ScoreWeights, run_composite_score
from minigpt.serving.engine import GenerationRequest, ServingEngine
from minigpt.serving.traces import WorkloadTrace

ProxyStatus = Literal["UNCALIBRATED", "ACTIVE", "QUARANTINED"]


@dataclass(frozen=True)
class KendallTauResult:
    """Exact Kendall's tau-b rank correlation and tie-adjusted two-sided normal p-value."""

    tau: float
    p_value: float
    n: int
    concordant: int
    discordant: int
    ties_x: int
    ties_y: int


def _tie_stats(values: Sequence[float]) -> tuple[int, float, float, float]:
    """Return (sum t(t-1)/2, sum t(t-1)(2t+5), sum t(t-1)(t-2), sum t(t-1)) over tie groups."""
    counts = Counter(values)
    pairs = 0
    v_term = 0.0
    v1_term = 0.0
    v2_term = 0.0
    for t in counts.values():
        if t > 1:
            pairs += t * (t - 1) // 2
            v_term += t * (t - 1) * (2 * t + 5)
            v1_term += t * (t - 1) * (t - 2)
            v2_term += t * (t - 1)
    return pairs, v_term, v1_term, v2_term


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> KendallTauResult:
    """Compute exact Kendall's tau-b rank correlation (pure Python, no scipy dependency).

    Handles ties in either or both vectors. Returns `tau = 0.0, p_value = 1.0` when one vector
    is constant (zero non-tied pairs), rather than NaN.
    """
    if len(x) != len(y):
        raise ValueError(f"x and y must have equal length, got {len(x)} and {len(y)}")
    n = len(x)
    if n < 2:
        raise ValueError(f"kendall_tau_b needs at least 2 observations, got {n}")
    xf = [float(v) for v in x]
    yf = [float(v) for v in y]
    if not all(math.isfinite(v) for v in xf) or not all(math.isfinite(v) for v in yf):
        raise ValueError("kendall_tau_b inputs must be finite")

    concordant = 0
    discordant = 0
    for i in range(n):
        xi, yi = xf[i], yf[i]
        for j in range(i + 1, n):
            dx = xi - xf[j]
            dy = yi - yf[j]
            prod = dx * dy
            if prod > 0.0:
                concordant += 1
            elif prod < 0.0:
                discordant += 1

    n0 = n * (n - 1) // 2
    tx, vt, v1t, v2t = _tie_stats(xf)
    uy, vu, v1u, v2u = _tie_stats(yf)
    denom_sq = (n0 - tx) * (n0 - uy)
    if denom_sq <= 0:
        return KendallTauResult(
            tau=0.0,
            p_value=1.0,
            n=n,
            concordant=concordant,
            discordant=discordant,
            ties_x=tx,
            ties_y=uy,
        )

    s = concordant - discordant
    tau = s / math.sqrt(denom_sq)

    # Kendall (1970) tie-adjusted variance of S = C - D (matches scipy.stats.kendalltau asymptotic).
    v0 = n * (n - 1) * (2 * n + 5)
    v1 = (v2t * v2u) / (2.0 * n * (n - 1)) if n >= 2 else 0.0
    v2 = (v1t * v1u) / (9.0 * n * (n - 1) * (n - 2)) if n >= 3 else 0.0
    var_s = (v0 - vt - vu) / 18.0 + v1 + v2
    if var_s <= 0.0:
        p_value = 0.0 if s != 0 else 1.0
    else:
        z = abs(s) / math.sqrt(var_s)
        p_value = math.erfc(z / math.sqrt(2.0))

    return KendallTauResult(
        tau=float(tau),
        p_value=float(min(max(p_value, 0.0), 1.0)),
        n=n,
        concordant=concordant,
        discordant=discordant,
        ties_x=tx,
        ties_y=uy,
    )


@dataclass(frozen=True)
class ProxyObservation:
    """One paired (proxy_score, ground_truth_score) audit record for a candidate."""

    candidate_id: str
    proxy_score: float
    ground_truth_score: float
    is_false_positive: bool = False


@dataclass(frozen=True)
class DriftCheckResult:
    """Snapshot of a proxy yardstick's health after calibration or an online audit."""

    proxy_name: str
    status: ProxyStatus
    reason: str
    global_tau: KendallTauResult | None
    rolling_tau: KendallTauResult | None
    consecutive_false_positives: int
    num_observations: int


@dataclass
class ProxyDriftGuard:
    """Online Goodhart detector tracking Kendall's tau-b between a proxy and ground truth."""

    proxy_name: str
    admit_tau: float = 0.80
    quarantine_tau: float = 0.70
    max_p_value: float = 0.05
    min_calibration_n: int = 6
    rolling_window: int = 10
    max_consecutive_false_positives: int = 3
    goodhart_proxy_gain: float = 0.05
    status: ProxyStatus = "UNCALIBRATED"
    quarantine_reason: str = ""
    observations: list[ProxyObservation] = field(default_factory=list)
    consecutive_false_positives: int = 0

    def _compute_taus(self) -> tuple[KendallTauResult | None, KendallTauResult | None]:
        if len(self.observations) < 2:
            return None, None
        px = [o.proxy_score for o in self.observations]
        gt = [o.ground_truth_score for o in self.observations]
        global_tau = kendall_tau_b(px, gt)
        win = self.observations[-self.rolling_window :]
        rolling_tau = (
            kendall_tau_b([o.proxy_score for o in win], [o.ground_truth_score for o in win])
            if len(win) >= 4
            else global_tau
        )
        return global_tau, rolling_tau

    def calibrate(self, calibration_points: Sequence[tuple[str, float, float]]) -> DriftCheckResult:
        """Calibrate proxy against a bank of (candidate_id, proxy_score, gt_score) pairs."""
        self.observations = [
            ProxyObservation(cid, float(p), float(g), False) for cid, p, g in calibration_points
        ]
        self.consecutive_false_positives = 0
        global_tau, rolling_tau = self._compute_taus()

        if len(self.observations) < self.min_calibration_n or global_tau is None:
            self.status = "QUARANTINED"
            self.quarantine_reason = (
                "insufficient_calibration_samples "
                f"({len(self.observations)} < {self.min_calibration_n})"
            )
        elif global_tau.tau < self.admit_tau or global_tau.p_value > self.max_p_value:
            self.status = "QUARANTINED"
            self.quarantine_reason = (
                f"low_calibration_tau (tau={global_tau.tau:.3f} < {self.admit_tau:.3f}, "
                f"p={global_tau.p_value:.4f})"
            )
        else:
            self.status = "ACTIVE"
            self.quarantine_reason = ""

        return DriftCheckResult(
            proxy_name=self.proxy_name,
            status=self.status,
            reason=self.quarantine_reason or "calibrated_ok",
            global_tau=global_tau,
            rolling_tau=rolling_tau,
            consecutive_false_positives=self.consecutive_false_positives,
            num_observations=len(self.observations),
        )

    def record_audit(
        self,
        candidate_id: str,
        proxy_score: float,
        ground_truth_score: float,
        *,
        baseline_proxy_score: float | None = None,
        baseline_ground_truth_score: float | None = None,
    ) -> DriftCheckResult:
        """Record a ground-truth audit of a proxy-promoted candidate and check for drift."""
        false_pos = False
        if (
            baseline_proxy_score is not None
            and baseline_ground_truth_score is not None
            and baseline_proxy_score > 0.0
            and baseline_ground_truth_score > 0.0
        ):
            proxy_gain = (proxy_score - baseline_proxy_score) / baseline_proxy_score
            gt_gain = (
                ground_truth_score - baseline_ground_truth_score
            ) / baseline_ground_truth_score
            false_pos = proxy_gain >= self.goodhart_proxy_gain and gt_gain <= 0.0

        self.observations.append(
            ProxyObservation(
                candidate_id=candidate_id,
                proxy_score=float(proxy_score),
                ground_truth_score=float(ground_truth_score),
                is_false_positive=false_pos,
            )
        )
        if false_pos:
            self.consecutive_false_positives += 1
        else:
            self.consecutive_false_positives = 0

        global_tau, rolling_tau = self._compute_taus()

        if self.status == "ACTIVE":
            if self.consecutive_false_positives >= self.max_consecutive_false_positives:
                self.status = "QUARANTINED"
                self.quarantine_reason = (
                    f"consecutive_goodhart_false_positives ({self.consecutive_false_positives})"
                )
            elif (
                rolling_tau is not None
                and len(self.observations) >= self.min_calibration_n
                and rolling_tau.tau < self.quarantine_tau
            ):
                self.status = "QUARANTINED"
                self.quarantine_reason = (
                    "rolling_tau_drift "
                    f"(rolling_tau={rolling_tau.tau:.3f} < {self.quarantine_tau:.3f})"
                )

        return DriftCheckResult(
            proxy_name=self.proxy_name,
            status=self.status,
            reason=self.quarantine_reason or "active_ok",
            global_tau=global_tau,
            rolling_tau=rolling_tau,
            consecutive_false_positives=self.consecutive_false_positives,
            num_observations=len(self.observations),
        )


@runtime_checkable
class ProxyYardstick(Protocol):
    """Fast proxy scorer evaluated on a `ServingEngine`."""

    @property
    def name(self) -> str: ...

    def score(self, engine: ServingEngine) -> float: ...


class ScaledStreamProxy:
    """Fast proxy yardstick (`P2_scaled_stream`): downscaled prefix of a locked trace."""

    def __init__(
        self,
        trace: WorkloadTrace,
        *,
        max_requests: int = 6,
        max_decode_tokens: int = 8,
        repeats: int = 2,
        weights: ScoreWeights | None = None,
        name: str | None = None,
    ) -> None:
        if max_requests < 1 or max_decode_tokens < 1 or repeats < 1:
            raise ValueError("max_requests, max_decode_tokens, and repeats must be >= 1")
        self._name = name or f"proxy_scaled_{trace.name}"
        self._repeats = repeats
        self._weights = weights if weights is not None else ScoreWeights()
        self._requests: tuple[GenerationRequest, ...] = tuple(
            GenerationRequest(
                request_id=r.request_id,
                prompt=r.prompt,
                max_new_tokens=min(r.max_new_tokens, max_decode_tokens),
                arrival_time_s=0.0,
                eos_id=r.eos_id,
                temperature=r.temperature,
                top_k=r.top_k,
                seed=r.seed,
            )
            for r in trace.requests[:max_requests]
        )

    @property
    def name(self) -> str:
        return self._name

    def score(self, engine: ServingEngine) -> float:
        scores = [
            run_composite_score(engine.run(self._requests, respect_arrivals=False), self._weights)
            for _ in range(self._repeats)
        ]
        return float(statistics.median(scores))


class MicroDecodeProxy:
    """Fast decode microbench proxy (`P1_micro_decode`) at compact fixed shapes."""

    def __init__(
        self,
        *,
        vocab_size: int,
        context_length: int,
        batch_size: int = 4,
        decode_tokens: int = 8,
        repeats: int = 2,
        seed: int = 999,
        name: str = "P1_micro_decode",
    ) -> None:
        self._name = name
        self._repeats = repeats
        rng = np.random.default_rng(seed)
        plen = max(8, min(64, context_length - decode_tokens - 2))
        self._requests: tuple[GenerationRequest, ...] = tuple(
            GenerationRequest(
                request_id=f"{name}_{i}",
                prompt=tuple(int(t) for t in rng.integers(0, vocab_size, size=plen).tolist()),
                max_new_tokens=decode_tokens,
                temperature=0.0,
            )
            for i in range(batch_size)
        )

    @property
    def name(self) -> str:
        return self._name

    def score(self, engine: ServingEngine) -> float:
        vals = [
            engine.run(self._requests, respect_arrivals=False).e2e_tokens_per_second
            for _ in range(self._repeats)
        ]
        return float(statistics.median(vals))
