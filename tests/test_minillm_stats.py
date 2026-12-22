import math
from fractions import Fraction

import numpy as np
import pytest

from minillm.eval.stats import Z_ALPHA, Z_POWER, paired_difference, pass_all, t_quantile

ARM = [1, 0, 1, 1]
BASE = [0, 0, 1, 0]


def test_paired_se_is_below_the_unpaired_se_when_the_arms_move_together() -> None:
    r = paired_difference(ARM, BASE)
    # differences 1, 0, 0, 1: mean 1/2, sample variance (4 * 1/4) / 3, SE sqrt(1/3 / 4)
    assert r.mean == pytest.approx(0.5) and r.n == 4 and r.clusters is None
    assert r.se == pytest.approx(math.sqrt(1 / 12))
    # each arm alone has sample variance 0.75 / 3, so independent samples would give sqrt(1/8)
    unpaired = math.sqrt(0.25 / 4 + 0.25 / 4)
    assert unpaired == pytest.approx(math.sqrt(1 / 8)) and r.se < unpaired
    assert r.ci_low == pytest.approx(0.5 - Z_ALPHA * r.se)
    assert r.ci_high == pytest.approx(0.5 + Z_ALPHA * r.se)
    assert r.mde == pytest.approx((Z_ALPHA + Z_POWER) * r.se)
    assert "normal approximation" in r.method


def test_sign_is_arm_minus_baseline() -> None:
    assert paired_difference(BASE, ARM).mean == pytest.approx(-0.5)
    arrays = paired_difference(np.array(ARM, dtype=float), np.array(BASE, dtype=float))
    assert arrays.mean == pytest.approx(0.5)


def test_clustered_se_is_the_sandwich_with_the_finite_sample_correction() -> None:
    d = [3.0, 1.0, 0.0, 2.0]
    r = paired_difference(d, [0.0] * 4, clusters=["A", "A", "B", "B"])
    # centred differences 1.5, -.5, -1.5, .5 sum to 1 in A and -1 in B: sqrt(2 / 1 * 2) / 4
    assert r.mean == pytest.approx(1.5) and r.n == 4 and r.clusters == 2
    assert r.se == pytest.approx(0.5)
    assert r.ci_low == pytest.approx(1.5 - Z_ALPHA * 0.5)
    assert r.mde == pytest.approx((Z_ALPHA + Z_POWER) * 0.5)
    # ignoring the clusters would give sqrt(5 / 3 / 4)
    assert paired_difference(d, [0.0] * 4).se == pytest.approx(math.sqrt(5 / 12))


def test_cluster_labels_need_not_be_contiguous_and_singletons_match_the_unclustered_se() -> None:
    d = [3.0, 1.0, 0.0, 2.0]
    # interleaved clusters cancel exactly within each cluster
    assert paired_difference(d, [0.0] * 4, clusters=[1, 2, 1, 2]).se == pytest.approx(0.0)
    # one item per cluster: G / (G - 1) sum e^2 / n^2 is the unclustered variance
    solo = paired_difference(d, [0.0] * 4, clusters=["a", "b", "c", "d"])
    assert solo.se == pytest.approx(paired_difference(d, [0.0] * 4).se) and solo.clusters == 4


def test_identical_vectors_have_zero_difference_and_zero_se() -> None:
    r = paired_difference(ARM, ARM)
    assert (r.mean, r.se, r.ci_low, r.ci_high, r.mde) == (0.0, 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("arm", "baseline", "clusters"),
    [
        ([1.0, 0.0, 1.0], [1.0, 0.0], None),  # misaligned, never zip-truncated
        ([], [], None),
        ([1.0], [0.0], None),  # no variance estimate from one item
        ([1.0, float("nan")], [0.0, 0.0], None),
        ([1.0, 0.0], [float("inf"), 0.0], None),
        ([[1.0, 0.0]], [[0.0, 0.0]], None),  # not 1-D
        ([1.0, 0.0, 1.0], [0.0, 0.0, 0.0], ["a", "b"]),  # wrong number of cluster ids
        ([1.0, 0.0, 1.0], [0.0, 0.0, 0.0], ["a", "a", "a"]),  # one cluster
    ],
)
def test_malformed_input_is_rejected(
    arm: list[float], baseline: list[float], clusters: list[str] | None
) -> None:
    with pytest.raises(ValueError):
        paired_difference(arm, baseline, clusters)


def test_pass_all_is_choose_c_k_over_choose_n_k() -> None:
    assert pass_all(5, 3, 2) == pytest.approx(math.comb(3, 2) / math.comb(5, 2))  # 3 / 10
    assert pass_all(5, 3, 1) == pytest.approx(3 / 5)  # k = 1 is the plain accuracy
    assert pass_all(10, 10, 10) == 1.0 and pass_all(10, 10, 4) == 1.0
    assert pass_all(10, 0, 1) == 0.0
    assert pass_all(10, 3, 4) == 0.0  # fewer correct than k
    assert pass_all(10, 9, 10) == 0.0  # k = n needs every attempt correct
    assert pass_all(1, 1, 1) == 1.0 and pass_all(1, 0, 1) == 0.0


def test_pass_all_is_stable_for_large_n() -> None:
    exact = Fraction(math.comb(900, 50), math.comb(1000, 50))
    assert pass_all(1000, 900, 50) == pytest.approx(float(exact), rel=1e-12)
    assert 0.0 < pass_all(100_000, 99_000, 500) < 1.0


@pytest.mark.parametrize(("n", "c", "k"), [(5, 6, 1), (5, -1, 1), (5, 3, 0), (5, 3, 6), (0, 0, 1)])
def test_pass_all_rejects_out_of_range_counts(n: int, c: int, k: int) -> None:
    with pytest.raises(ValueError):
        pass_all(n, c, k)


@pytest.mark.parametrize(
    ("p", "df", "want"),
    [
        (0.975, 1, 12.7062047),
        (0.975, 2, 4.3026527),
        (0.975, 3, 3.1824463),
        (0.995, 3, 5.8409093),
        (0.95, 10, 1.8124611),
        (0.975, 30, 2.0422725),
    ],
)
def test_t_quantile_matches_published_tables(p: float, df: int, want: float) -> None:
    assert t_quantile(p, df) == pytest.approx(want, abs=1e-6)


def test_t_quantile_has_closed_forms_and_tends_to_the_normal() -> None:
    assert t_quantile(0.9999, 1) == pytest.approx(math.tan(math.pi * 0.4999), rel=1e-9)  # Cauchy
    assert t_quantile(0.995, 2) == pytest.approx(0.99 / math.sqrt(2 * 0.995 * 0.005), rel=1e-9)
    assert t_quantile(0.975, 1_000_000) == pytest.approx(Z_ALPHA, abs=1e-5)
    assert t_quantile(0.975, 3) > Z_ALPHA + 1  # the 4-seed normal bound is anti-conservative


def test_t_quantile_is_odd_and_monotone() -> None:
    assert t_quantile(0.5, 4) == 0.0
    assert t_quantile(0.1, 4) == pytest.approx(-t_quantile(0.9, 4))
    assert t_quantile(0.9, 3) < t_quantile(0.95, 3) < t_quantile(0.99, 3)
    assert t_quantile(0.95, 3) > t_quantile(0.95, 30)


@pytest.mark.parametrize(("p", "df"), [(0.0, 3), (1.0, 3), (1.5, 3), (0.9, 0), (0.9, 0.5)])
def test_t_quantile_rejects_invalid_arguments(p: float, df: float) -> None:
    with pytest.raises(ValueError):
        t_quantile(p, df)
