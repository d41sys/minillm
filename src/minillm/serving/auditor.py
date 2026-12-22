"""Immutable harness lock, isolated subprocess check, and clean-room Victory Auditor.

Extends `minillm.eval.experiment`'s cryptographic-lock philosophy to serving optimization:
before any search or optimization campaign begins, every correctness test, trace file, and
benchmark script is SHA-256 hashed. A candidate optimization is declared a Verified Victory
only when it passes all parity checks, keeps the harness lock intact, clears the pre-registered
effect size and CI threshold on BOTH the main suite and the unseen `W_holdout` trace, and
triggers zero memory/regression guardrails.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from minillm.serving.benchmark import PairedComparisonReport
from minillm.train.manifest import file_sha256


class HarnessTamperError(RuntimeError):
    """Raised when a locked benchmark, trace, or parity file is missing or modified."""


@dataclass(frozen=True)
class HarnessLock:
    """SHA-256 digest map over all immutable harness files."""

    file_hashes: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, raw: str) -> HarnessLock:
        data = json.loads(raw)
        return cls(
            file_hashes={str(k): str(v) for k, v in data["file_hashes"].items()},
            metadata=dict(data.get("metadata", {})),
        )


def create_harness_lock(
    paths: Mapping[str, str | Path],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> HarnessLock:
    """Hash every named path into an immutable `HarnessLock` (missing paths raise)."""
    hashes: dict[str, str] = {}
    for label, raw_path in sorted(paths.items()):
        p = Path(raw_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"cannot lock missing file {label!r}: {p}")
        hashes[str(p)] = file_sha256(p)
    return HarnessLock(file_hashes=hashes, metadata=dict(metadata) if metadata else {})


def verify_harness_lock(lock: HarnessLock) -> None:
    """Verify every locked file still exists and matches its recorded SHA-256 digest."""
    for path_str, expected_digest in sorted(lock.file_hashes.items()):
        p = Path(path_str)
        if not p.is_file():
            raise HarnessTamperError(f"locked harness file missing: {p}")
        actual = file_sha256(p)
        if actual != expected_digest:
            raise HarnessTamperError(
                f"locked harness file modified: {p} "
                f"(expected {expected_digest[:12]}, got {actual[:12]})"
            )


@dataclass(frozen=True)
class AuditPolicy:
    """Pre-registered clean-room Victory Auditor gate thresholds."""

    min_main_gain: float = 0.05
    min_holdout_gain: float = 0.03
    require_ci_above_zero: bool = True
    require_zero_guardrail_violations: bool = True


@dataclass(frozen=True)
class VictoryAuditResult:
    """Final clean-room verdict on a candidate optimization patch."""

    verified_victory: bool
    reasons: tuple[str, ...]
    main_gain: float
    main_ci_low: float
    holdout_gain: float
    holdout_ci_low: float


def evaluate_victory(
    main_comparison: PairedComparisonReport,
    holdout_comparison: PairedComparisonReport,
    *,
    parity_passed: bool,
    lock_verified: bool,
    policy: AuditPolicy = AuditPolicy(),
) -> VictoryAuditResult:
    """Pure, deterministic clean-room victory decision over main + unseen holdout ABBA results."""
    reasons: list[str] = []
    if not lock_verified:
        reasons.append("harness_lock_failed")
    if not parity_passed:
        reasons.append("parity_gate_failed")

    if policy.require_zero_guardrail_violations:
        if main_comparison.guardrail_violations:
            reasons.extend(f"main_guardrail:{v}" for v in main_comparison.guardrail_violations)
        if holdout_comparison.guardrail_violations:
            reasons.extend(
                f"holdout_guardrail:{v}" for v in holdout_comparison.guardrail_violations
            )

    if main_comparison.overall_mean_relative_gain < policy.min_main_gain:
        reasons.append(
            "main_gain_below_threshold "
            f"({main_comparison.overall_mean_relative_gain:+.2%} < {policy.min_main_gain:+.2%})"
        )
    if policy.require_ci_above_zero and main_comparison.overall_ci_low <= 0.0:
        reasons.append(f"main_ci_includes_zero (ci_low={main_comparison.overall_ci_low:+.2%})")

    if holdout_comparison.overall_mean_relative_gain < policy.min_holdout_gain:
        reasons.append(
            "holdout_gain_below_threshold "
            f"({holdout_comparison.overall_mean_relative_gain:+.2%} < "
            f"{policy.min_holdout_gain:+.2%})"
        )
    if policy.require_ci_above_zero and holdout_comparison.overall_ci_low <= 0.0:
        reasons.append(
            f"holdout_ci_includes_zero (ci_low={holdout_comparison.overall_ci_low:+.2%})"
        )

    return VictoryAuditResult(
        verified_victory=not reasons,
        reasons=tuple(reasons) if reasons else ("verified_victory",),
        main_gain=main_comparison.overall_mean_relative_gain,
        main_ci_low=main_comparison.overall_ci_low,
        holdout_gain=holdout_comparison.overall_mean_relative_gain,
        holdout_ci_low=holdout_comparison.overall_ci_low,
    )


@dataclass(frozen=True)
class SubprocessCheckResult:
    """Result of running an isolated evaluator command in a clean subprocess."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def run_isolated_command(
    command: Sequence[str],
    *,
    cwd: str | Path,
    timeout_seconds: float = 300.0,
    extra_env: Mapping[str, str] | None = None,
) -> SubprocessCheckResult:
    """Execute a verification or benchmark command in an isolated subprocess."""
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    if extra_env:
        env.update(extra_env)
    done = subprocess.run(
        list(command),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    return SubprocessCheckResult(
        command=tuple(command),
        returncode=done.returncode,
        stdout=done.stdout,
        stderr=done.stderr,
    )
