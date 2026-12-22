"""Paired-difference statistics and pass^k: what a score gap between two runs can support."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Z_ALPHA = 1.959964  # two-sided 5% level of the normal distribution
Z_POWER = 0.841621  # 80% power
METHOD = (
    "normal approximation: mean +/- 1.96 SE; MDE = (1.96 + 0.8416) SE "
    "is the smallest true gap detected with 80% power at the two-sided 5% level"
)


@dataclass(frozen=True)
class PairedDifference:
    """Arm minus baseline over aligned items. `clusters` is None unless clustered SEs were used."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    clusters: int | None
    mde: float
    method: str = METHOD


_Vector = npt.NDArray[np.float64]


def _vector(name: str, values: Sequence[float] | _Vector) -> _Vector:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} has non-finite values")
    return arr


def paired_difference(
    arm: Sequence[float] | _Vector,
    baseline: Sequence[float] | _Vector,
    clusters: Sequence[Hashable] | None = None,
) -> PairedDifference:
    """Mean of `arm - baseline` over aligned items, its standard error and normal 95% CI.

    Without `clusters` the SE is sqrt(s^2 / n) with the sample variance s^2 (ddof=1) of the
    per-item differences, so n >= 2. With `clusters` (one label per item, e.g. the source
    document of several questions) items in a cluster are not independent: the SE is the
    cluster-robust sandwich sqrt(G / (G - 1) * sum_g (sum of centred differences in g)^2) / n
    over G >= 2 clusters. The CI is mean +/- 1.959964 SE; `mde` is the estimated minimum
    detectable effect (1.959964 + 0.841621) * SE (5% two-sided, 80% power, normal approximation).
    Vectors of different length are rejected, never truncated.
    """
    a, b = _vector("arm", arm), _vector("baseline", baseline)
    if a.size != b.size:
        raise ValueError(f"arm has {a.size} items but baseline has {b.size}; they must be aligned")
    n = a.size
    d = a - b
    mean = float(d.mean())
    groups: int | None = None
    if clusters is None:
        if n < 2:
            raise ValueError("need at least 2 items for a standard error")
        se = math.sqrt(float(d.var(ddof=1)) / n)
    else:
        if len(clusters) != n:
            raise ValueError(f"{len(clusters)} cluster ids for {n} items")
        index = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
        groups = len(index)
        if groups < 2:
            raise ValueError("need at least 2 clusters for a standard error")
        sums = np.zeros(groups)
        np.add.at(sums, [index[c] for c in clusters], d - mean)
        se = math.sqrt(groups / (groups - 1) * float((sums**2).sum())) / n
    return PairedDifference(
        mean=mean,
        se=se,
        ci_low=mean - Z_ALPHA * se,
        ci_high=mean + Z_ALPHA * se,
        n=n,
        clusters=groups,
        mde=(Z_ALPHA + Z_POWER) * se,
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        for num in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_quantile(p: float, df: float) -> float:
    """Quantile of Student's t distribution with `df` degrees of freedom: the t with P(T <= t) = p.

    Needs 0 < p < 1 and df >= 1. No scipy: the tail probability is the regularised incomplete
    beta function, P(T > t) = I_x(df/2, 1/2) / 2 with x = df / (df + t^2), inverted by bisection.
    With 3 degrees of freedom the 97.5% quantile is 3.18 against the normal 1.96, which is why a
    4-seed interval or bound must use this and not `Z_ALPHA`.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if df < 1:
        raise ValueError(f"df must be at least 1, got {df}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_quantile(1.0 - p, df)
    tail = 1.0 - p

    def upper(t: float) -> float:
        return 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))

    lo, hi = 0.0, 1.0
    while upper(hi) > tail:
        lo, hi = hi, hi * 2.0
        if hi > 1e300:
            raise ValueError(f"t quantile for p={p}, df={df} overflows")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if upper(mid) > tail:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pass_all(n: int, c: int, k: int) -> float:
    """Finite-sample pass^k: chance that all `k` of `k` samples drawn without replacement from
    `n` attempts with `c` correct are correct, choose(c, k) / choose(n, k).

    Computed as prod_{i<k} (c - i) / (n - i), so no large binomials appear. Needs
    0 <= c <= n and 1 <= k <= n; it is 0 when c < k.
    """
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    result = 1.0
    for i in range(k):
        if c - i <= 0:
            return 0.0
        result *= (c - i) / (n - i)
    return result
