"""Deterministic, content-hashed serving replay workloads (W1-W4 + W_holdout).

Every workload is seeded with Python's `random.Random` (portable across platforms and PyTorch
versions) and serialized canonically so its SHA-256 digest locks the evaluation trace.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from minillm.serving.engine import GenerationRequest


@dataclass(frozen=True)
class WorkloadTrace:
    """Immutable deterministic serving workload with its canonical content SHA-256."""

    name: str
    description: str
    vocab_size: int
    context_length: int
    seed: int
    requests: tuple[GenerationRequest, ...]
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.requests:
            raise ValueError(f"workload {self.name!r} must contain at least one request")
        for req in self.requests:
            if min(req.prompt) < 0 or max(req.prompt) >= self.vocab_size:
                raise ValueError(
                    f"workload {self.name!r} request {req.request_id!r} has token outside "
                    f"[0, {self.vocab_size})"
                )
        digest = compute_trace_sha256(self)
        if not self.sha256:
            object.__setattr__(self, "sha256", digest)
        elif self.sha256 != digest:
            raise ValueError(
                f"workload {self.name!r} sha256 mismatch: expected {self.sha256}, got {digest}"
            )


def _canonical_payload(trace: WorkloadTrace) -> dict[str, Any]:
    return {
        "name": trace.name,
        "description": trace.description,
        "vocab_size": trace.vocab_size,
        "context_length": trace.context_length,
        "seed": trace.seed,
        "requests": [
            {
                "request_id": r.request_id,
                "prompt": list(r.prompt),
                "max_new_tokens": r.max_new_tokens,
                "arrival_time_s": round(r.arrival_time_s, 6),
                "eos_id": r.eos_id,
                "temperature": r.temperature,
                "top_k": r.top_k,
                "seed": r.seed,
            }
            for r in trace.requests
        ],
    }


def compute_trace_sha256(trace: WorkloadTrace) -> str:
    """Canonical SHA-256 over the workload metadata and request sequence."""
    raw = json.dumps(_canonical_payload(trace), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def trace_to_dict(trace: WorkloadTrace) -> dict[str, Any]:
    data = _canonical_payload(trace)
    data["sha256"] = trace.sha256
    return data


def trace_from_dict(data: dict[str, Any]) -> WorkloadTrace:
    requests = tuple(
        GenerationRequest(
            request_id=str(r["request_id"]),
            prompt=tuple(int(t) for t in r["prompt"]),
            max_new_tokens=int(r["max_new_tokens"]),
            arrival_time_s=float(r.get("arrival_time_s", 0.0)),
            eos_id=None if r.get("eos_id") is None else int(r["eos_id"]),
            temperature=float(r.get("temperature", 0.0)),
            top_k=None if r.get("top_k") is None else int(r["top_k"]),
            seed=None if r.get("seed") is None else int(r["seed"]),
        )
        for r in data["requests"]
    )
    return WorkloadTrace(
        name=str(data["name"]),
        description=str(data["description"]),
        vocab_size=int(data["vocab_size"]),
        context_length=int(data["context_length"]),
        seed=int(data["seed"]),
        requests=requests,
        sha256=str(data.get("sha256", "")),
    )


def save_trace(trace: WorkloadTrace, path: str | Path) -> Path:
    """Atomically write a trace JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(trace_to_dict(trace), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out


def load_trace(path: str | Path) -> WorkloadTrace:
    """Load a trace JSON file and verify its canonical SHA-256 digest."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return trace_from_dict(raw)


def _rand_tokens(rng: random.Random, length: int, vocab_size: int) -> tuple[int, ...]:
    # Include token 0 occasionally (often pad_id) so pad-id collision bugs are exposed.
    return tuple(rng.randrange(vocab_size) for _ in range(length))


def build_agentic_prefix_trace(
    *,
    vocab_size: int,
    context_length: int,
    num_requests: int = 32,
    num_shared_prefixes: int = 4,
    decode_tokens: int = 32,
    seed: int = 2026,
    name: str = "W1_agentic_prefix",
) -> WorkloadTrace:
    """W1: Multi-turn agentic workload with long shared system prefixes + branching suffixes."""
    rng = random.Random(seed)
    prefix_lo = max(8, min(128, context_length // 4))
    prefix_hi = max(prefix_lo, min(384, context_length // 2))
    suffix_hi = max(8, min(64, max(8, context_length - prefix_hi - decode_tokens - 4)))
    decode_cap = max(2, min(decode_tokens, max(2, context_length // 8)))

    system_prefixes = [
        _rand_tokens(rng, rng.randint(prefix_lo, prefix_hi), vocab_size)
        for _ in range(num_shared_prefixes)
    ]
    # Maintain multi-turn history per system prefix so later turns extend earlier turns (CoW test).
    histories: list[list[tuple[int, ...]]] = [[p] for p in system_prefixes]
    requests: list[GenerationRequest] = []
    for i in range(num_requests):
        slot = i % num_shared_prefixes
        parent = rng.choice(histories[slot])
        max_add = max(4, min(suffix_hi, context_length - len(parent) - decode_cap - 1))
        if len(parent) + 4 >= context_length - decode_cap:
            parent = system_prefixes[slot]
            max_add = max(4, min(suffix_hi, context_length - len(parent) - decode_cap - 1))
        suffix = _rand_tokens(rng, rng.randint(4, max_add), vocab_size)
        prompt = parent + suffix
        if len(histories[slot]) < 6:
            histories[slot].append(prompt)
        requests.append(
            GenerationRequest(
                request_id=f"{name}_req_{i:03d}",
                prompt=prompt,
                max_new_tokens=rng.randint(max(2, decode_cap // 2), decode_cap),
                arrival_time_s=0.0,
                temperature=0.0,
            )
        )
    return WorkloadTrace(
        name=name,
        description=(
            "Agentic multi-turn shared-prefix branching workload "
            "(stresses RAM/SSD prefix cache + CoW)"
        ),
        vocab_size=vocab_size,
        context_length=context_length,
        seed=seed,
        requests=tuple(requests),
    )


def build_skewed_stream_trace(
    *,
    vocab_size: int,
    context_length: int,
    num_requests: int = 32,
    mean_interarrival_s: float = 0.015,
    decode_tokens: int = 48,
    seed: int = 2027,
    name: str = "W2_skewed_stream",
) -> WorkloadTrace:
    """W2: Bimodal lengths with Poisson arrivals (continuous batching + chunked prefill)."""
    rng = random.Random(seed)
    short_lo, short_hi = max(4, min(16, context_length // 16)), max(8, min(32, context_length // 8))
    long_lo = max(short_hi + 4, min(256, context_length // 3))
    long_hi = max(long_lo, min(512, (context_length * 2) // 3))
    max_dec = max(4, min(decode_tokens, context_length - long_hi - 2))

    now = 0.0
    requests: list[GenerationRequest] = []
    for i in range(num_requests):
        if i > 0:
            now += rng.expovariate(1.0 / max(mean_interarrival_s, 1e-4))
        is_long = rng.random() < 0.35
        plen = rng.randint(long_lo, long_hi) if is_long else rng.randint(short_lo, short_hi)
        gen_len = (
            rng.randint(max(2, max_dec // 4), max(3, max_dec // 2))
            if is_long
            else rng.randint(max(2, max_dec // 2), max_dec)
        )
        requests.append(
            GenerationRequest(
                request_id=f"{name}_req_{i:03d}",
                prompt=_rand_tokens(rng, plen, vocab_size),
                max_new_tokens=gen_len,
                arrival_time_s=round(now, 6),
                temperature=0.0,
            )
        )
    return WorkloadTrace(
        name=name,
        description=(
            "Skewed bimodal lengths with fixed-seed Poisson arrivals "
            "(stresses continuous batching + chunked prefill)"
        ),
        vocab_size=vocab_size,
        context_length=context_length,
        seed=seed,
        requests=tuple(requests),
    )


def build_high_concurrency_trace(
    *,
    vocab_size: int,
    context_length: int,
    num_requests: int = 32,
    decode_tokens: int = 32,
    seed: int = 2028,
    name: str = "W3_high_concurrency",
) -> WorkloadTrace:
    """W3: Simultaneous burst near context capacity (paged KV bandwidth & memory ceiling)."""
    rng = random.Random(seed)
    dec = max(4, min(decode_tokens, context_length // 4))
    plen_lo = max(8, int((context_length - dec) * 0.5))
    plen_hi = max(plen_lo, int((context_length - dec) * 0.85))
    requests = tuple(
        GenerationRequest(
            request_id=f"{name}_req_{i:03d}",
            prompt=_rand_tokens(rng, rng.randint(plen_lo, plen_hi), vocab_size),
            max_new_tokens=dec,
            arrival_time_s=0.0,
            temperature=0.0,
        )
        for i in range(num_requests)
    )
    return WorkloadTrace(
        name=name,
        description=(
            "Simultaneous high-concurrency long-context burst "
            "(stresses paged KV pool & KV quantization)"
        ),
        vocab_size=vocab_size,
        context_length=context_length,
        seed=seed,
        requests=requests,
    )


def build_speculative_trace(
    *,
    vocab_size: int,
    context_length: int,
    num_requests: int = 12,
    decode_tokens: int = 32,
    seed: int = 2029,
    name: str = "W4_mtp_speculative",
) -> WorkloadTrace:
    """W4: Prompts sized with context headroom for MTP speculative verification rounds."""
    rng = random.Random(seed)
    dec = max(4, min(decode_tokens, context_length // 3))
    plen_lo = max(8, min(32, context_length // 8))
    plen_hi = max(plen_lo, min(128, (context_length - dec) // 2))
    requests = tuple(
        GenerationRequest(
            request_id=f"{name}_req_{i:03d}",
            prompt=_rand_tokens(rng, rng.randint(plen_lo, plen_hi), vocab_size),
            max_new_tokens=dec,
            arrival_time_s=0.0,
            temperature=0.0,
        )
        for i in range(num_requests)
    )
    return WorkloadTrace(
        name=name,
        description=(
            "MTP speculative decoding trace with context headroom "
            "(stresses draft + verify + rollback)"
        ),
        vocab_size=vocab_size,
        context_length=context_length,
        seed=seed,
        requests=requests,
    )


def build_standard_suite(
    *,
    vocab_size: int,
    context_length: int,
    scale: Literal["tiny", "small", "full"] = "small",
    seed: int = 2026,
    include_speculative: bool = False,
) -> dict[str, WorkloadTrace]:
    """Build the locked W1-W3 (+ optional W4) suite and an unseen disjoint-seed `W_holdout`."""
    if scale == "tiny":
        n_w1, n_w2, n_w3, n_w4, dec = 8, 8, 8, 4, 8
    elif scale == "small":
        n_w1, n_w2, n_w3, n_w4, dec = 24, 24, 16, 8, 24
    elif scale == "full":
        n_w1, n_w2, n_w3, n_w4, dec = 64, 64, 32, 16, 64
    else:
        raise ValueError(f"scale must be 'tiny', 'small', or 'full', got {scale!r}")

    suite: dict[str, WorkloadTrace] = {
        "W1_agentic_prefix": build_agentic_prefix_trace(
            vocab_size=vocab_size,
            context_length=context_length,
            num_requests=n_w1,
            decode_tokens=dec,
            seed=seed,
        ),
        "W2_skewed_stream": build_skewed_stream_trace(
            vocab_size=vocab_size,
            context_length=context_length,
            num_requests=n_w2,
            decode_tokens=dec,
            seed=seed + 1,
        ),
        "W3_high_concurrency": build_high_concurrency_trace(
            vocab_size=vocab_size,
            context_length=context_length,
            num_requests=n_w3,
            decode_tokens=dec,
            seed=seed + 2,
        ),
    }
    if include_speculative:
        suite["W4_mtp_speculative"] = build_speculative_trace(
            vocab_size=vocab_size,
            context_length=context_length,
            num_requests=n_w4,
            decode_tokens=dec,
            seed=seed + 3,
        )
    # Disjoint seed range for clean-room Victory Auditor holdout evaluation.
    suite["W_holdout"] = build_skewed_stream_trace(
        vocab_size=vocab_size,
        context_length=context_length,
        num_requests=n_w2,
        decode_tokens=dec,
        seed=seed + 100_000,
        name="W_holdout",
    )
    return suite
