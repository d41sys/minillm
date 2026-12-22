"""Serving engine contract, M0 baseline wrappers, and exact parity oracle.

Every serving backend in `minillm.serving` (M0 static batching, M1 paged KV, M2 prefix cache,
M3 continuous batching, M4 quantized/ragged MTP) implements `ServingEngine` so the locked
correctness oracle and ABBA benchmark harness evaluate them identically.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from minillm.models.model import LLMConfig, LLMModel
from minillm.serving.inference import generate_batch, generate_speculative, sync


@dataclass(frozen=True)
class GenerationRequest:
    """One serving request: token prompt, decode budget, and sampling settings."""

    request_id: str
    prompt: tuple[int, ...]
    max_new_tokens: int
    arrival_time_s: float = 0.0
    eos_id: int | None = None
    temperature: float = 0.0
    top_k: int | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if not self.prompt:
            raise ValueError(f"request {self.request_id!r} must have a non-empty prompt")
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")
        if self.arrival_time_s < 0.0:
            raise ValueError(f"arrival_time_s must be >= 0, got {self.arrival_time_s}")


@dataclass(frozen=True)
class RequestOutput:
    """Completed output and latency breakdown for one `GenerationRequest`."""

    request_id: str
    prompt_len: int
    tokens: tuple[int, ...]  # prompt + generated tokens, cut after first EOS if any
    ttft_seconds: float
    total_seconds: float
    itl_seconds: tuple[float, ...] = ()
    prefix_hit_tokens: int = 0
    ssd_hit_tokens: int = 0

    @property
    def generated_tokens(self) -> int:
        return max(0, len(self.tokens) - self.prompt_len)

    @property
    def tpot_seconds(self) -> float | None:
        """Mean inter-token latency after the first token, or None if <= 1 token generated."""
        if self.itl_seconds:
            return statistics.fmean(self.itl_seconds)
        decode_tokens = self.generated_tokens - 1
        decode_time = self.total_seconds - self.ttft_seconds
        if decode_tokens <= 0 or decode_time <= 0.0:
            return None
        return decode_time / decode_tokens


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


@dataclass(frozen=True)
class EngineRunResult:
    """Aggregate output and timing metrics of one `ServingEngine.run` call."""

    engine_name: str
    outputs: tuple[RequestOutput, ...]
    total_seconds: float
    peak_memory_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_tokens(self) -> int:
        return sum(o.prompt_len for o in self.outputs)

    @property
    def generated_tokens(self) -> int:
        return sum(o.generated_tokens for o in self.outputs)

    @property
    def e2e_tokens_per_second(self) -> float:
        if self.total_seconds <= 0.0:
            return 0.0
        return (self.prompt_tokens + self.generated_tokens) / self.total_seconds

    @property
    def decode_tokens_per_second(self) -> float:
        if self.total_seconds <= 0.0:
            return 0.0
        return self.generated_tokens / self.total_seconds

    @property
    def ttft_p50_seconds(self) -> float | None:
        return _percentile([o.ttft_seconds for o in self.outputs], 50.0)

    @property
    def ttft_p95_seconds(self) -> float | None:
        return _percentile([o.ttft_seconds for o in self.outputs], 95.0)

    @property
    def itl_p50_seconds(self) -> float | None:
        all_itls = _collect_itls(self.outputs)
        return _percentile(all_itls, 50.0)

    @property
    def itl_p95_seconds(self) -> float | None:
        all_itls = _collect_itls(self.outputs)
        return _percentile(all_itls, 95.0)

    @property
    def prefix_hit_rate(self) -> float:
        total_prompt = self.prompt_tokens
        if total_prompt <= 0:
            return 0.0
        return sum(o.prefix_hit_tokens for o in self.outputs) / total_prompt


def _collect_itls(outputs: Sequence[RequestOutput]) -> list[float]:
    values: list[float] = []
    for o in outputs:
        if o.itl_seconds:
            values.extend(o.itl_seconds)
        elif o.tpot_seconds is not None:
            values.append(o.tpot_seconds)
    return values


def reset_peak_memory(device: torch.device) -> None:
    """Reset CUDA peak memory stats when running on CUDA (no-op on CPU/MPS)."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def current_peak_memory_bytes(device: torch.device) -> int | None:
    """Best-effort device memory reading in bytes (exact peak on CUDA, current allocated on MPS)."""
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        if hasattr(torch.mps, "current_allocated_memory"):
            return int(torch.mps.current_allocated_memory())
        return None
    return None


@runtime_checkable
class ServingModelAdapter(Protocol):
    """Narrow boundary between serving engines and a causal LM (decouples from LLMModel)."""

    @property
    def config(self) -> LLMConfig: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def model(self) -> LLMModel: ...


class GPTModelAdapter:
    """Default adapter wrapping `minillm.models.model.LLMModel`."""

    def __init__(self, model: LLMModel) -> None:
        self._model = model
        self._model.eval()

    @property
    def config(self) -> LLMConfig:
        return self._model.config

    @property
    def device(self) -> torch.device:
        return next(self._model.parameters()).device

    @property
    def model(self) -> LLMModel:
        return self._model


@runtime_checkable
class ServingEngine(Protocol):
    """Common execution protocol for all M0-M5 serving engines."""

    @property
    def name(self) -> str: ...

    def run(
        self,
        requests: Sequence[GenerationRequest],
        *,
        respect_arrivals: bool = False,
    ) -> EngineRunResult: ...


class StaticBatchEngine:
    """M0 baseline wrapping `minillm.serving.inference.generate_batch` (static left-padded).

    Requests are processed in arrival order, grouped into static batches up to `max_batch_size`
    that share `(eos_id, temperature, top_k, seed)`. When `respect_arrivals=True`, each batch
    waits until its latest request has arrived on a monotonic replay clock, accurately reflecting
    static batching's queueing + head-of-line delay.
    """

    def __init__(
        self,
        model: LLMModel | ServingModelAdapter,
        *,
        max_batch_size: int = 8,
        pad_id: int = 0,
        name: str = "static_batch_m0",
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        self.adapter: ServingModelAdapter = (
            model if isinstance(model, ServingModelAdapter) else GPTModelAdapter(model)
        )
        self.max_batch_size = max_batch_size
        self.pad_id = pad_id
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def _partition_batches(
        self, requests: Sequence[GenerationRequest]
    ) -> list[list[GenerationRequest]]:
        """Group ordered requests into compatible static batches."""
        batches: list[list[GenerationRequest]] = []
        current: list[GenerationRequest] = []
        current_key: tuple[int | None, float, int | None, int | None] | None = None
        for req in requests:
            key = (req.eos_id, req.temperature, req.top_k, req.seed)
            if current and (len(current) >= self.max_batch_size or key != current_key):
                batches.append(current)
                current = []
            current.append(req)
            current_key = key
        if current:
            batches.append(current)
        return batches

    def run(
        self,
        requests: Sequence[GenerationRequest],
        *,
        respect_arrivals: bool = False,
    ) -> EngineRunResult:
        if not requests:
            return EngineRunResult(engine_name=self._name, outputs=(), total_seconds=0.0)

        device = self.adapter.device
        model = self.adapter.model
        ordered = sorted(enumerate(requests), key=lambda pair: (pair[1].arrival_time_s, pair[0]))
        batches = self._partition_batches([req for _, req in ordered])

        reset_peak_memory(device)
        sync(device)
        wall_start = time.perf_counter()
        peak_mem = current_peak_memory_bytes(device)

        outputs_by_id: dict[str, RequestOutput] = {}
        total_prefill_columns = 0
        total_recomputes = 0

        for batch in batches:
            if respect_arrivals:
                ready_at = max(r.arrival_time_s for r in batch)
                wait_s = ready_at - (time.perf_counter() - wall_start)
                if wait_s > 0.0:
                    time.sleep(wait_s)

            batch_start = time.perf_counter()
            max_budget = max(r.max_new_tokens for r in batch)
            first = batch[0]
            res = generate_batch(
                model,
                [list(r.prompt) for r in batch],
                max_budget,
                pad_id=self.pad_id,
                eos_id=first.eos_id,
                temperature=first.temperature,
                top_k=first.top_k,
                seed=first.seed,
            )
            batch_end = time.perf_counter()
            total_prefill_columns += res.stats.prefill_columns
            total_recomputes += res.stats.recomputes

            mem_now = current_peak_memory_bytes(device)
            if mem_now is not None:
                peak_mem = mem_now if peak_mem is None else max(peak_mem, mem_now)

            # Distribute batch timing to per-request TTFT / total latency (including queue wait).
            batch_elapsed = batch_end - batch_start
            mean_step = (
                (res.stats.total_seconds - res.stats.ttft_seconds) / res.stats.decode_steps
                if res.stats.decode_steps > 0
                else None
            )
            for req, seq in zip(batch, res.sequences, strict=True):
                # Enforce per-request max_new_tokens when mixed budgets share a static batch.
                trimmed = tuple(seq[: len(req.prompt) + req.max_new_tokens])
                gen_n = len(trimmed) - len(req.prompt)
                queue_wait = (
                    max(0.0, (batch_start - wall_start) - req.arrival_time_s)
                    if respect_arrivals
                    else 0.0
                )
                req_ttft = queue_wait + (res.stats.ttft_seconds if gen_n > 0 else 0.0)
                req_total = queue_wait + batch_elapsed
                itls = (
                    (mean_step,) * max(0, gen_n - 1)
                    if (mean_step is not None and gen_n > 1)
                    else ()
                )
                outputs_by_id[req.request_id] = RequestOutput(
                    request_id=req.request_id,
                    prompt_len=len(req.prompt),
                    tokens=trimmed,
                    ttft_seconds=req_ttft,
                    total_seconds=req_total,
                    itl_seconds=itls,
                )

        sync(device)
        total_seconds = time.perf_counter() - wall_start
        # Return outputs in the caller's original request order.
        ordered_outputs = tuple(outputs_by_id[req.request_id] for req in requests)
        return EngineRunResult(
            engine_name=self._name,
            outputs=ordered_outputs,
            total_seconds=total_seconds,
            peak_memory_bytes=peak_mem,
            extra={
                "max_batch_size": self.max_batch_size,
                "num_batches": len(batches),
                "prefill_columns": total_prefill_columns,
                "recomputes": total_recomputes,
            },
        )


class SingleSpeculativeEngine:
    """M0 baseline wrapping `minillm.serving.inference.generate_speculative` (single-stream MTP)."""

    def __init__(
        self,
        model: LLMModel | ServingModelAdapter,
        *,
        depth: int | None = None,
        name: str = "single_speculative_m0",
    ) -> None:
        self.adapter: ServingModelAdapter = (
            model if isinstance(model, ServingModelAdapter) else GPTModelAdapter(model)
        )
        self.depth = depth
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def run(
        self,
        requests: Sequence[GenerationRequest],
        *,
        respect_arrivals: bool = False,
    ) -> EngineRunResult:
        if not requests:
            return EngineRunResult(engine_name=self._name, outputs=(), total_seconds=0.0)

        device = self.adapter.device
        model = self.adapter.model
        ordered = sorted(enumerate(requests), key=lambda pair: (pair[1].arrival_time_s, pair[0]))

        reset_peak_memory(device)
        sync(device)
        wall_start = time.perf_counter()
        peak_mem = current_peak_memory_bytes(device)

        outputs_by_id: dict[str, RequestOutput] = {}
        total_drafted = 0
        total_accepted = 0
        total_target_forwards = 0

        for _, req in ordered:
            if respect_arrivals:
                wait_s = req.arrival_time_s - (time.perf_counter() - wall_start)
                if wait_s > 0.0:
                    time.sleep(wait_s)
            req_start = time.perf_counter()
            res = generate_speculative(
                model,
                list(req.prompt),
                req.max_new_tokens,
                eos_id=req.eos_id,
                temperature=req.temperature,
                top_k=req.top_k,
                seed=req.seed,
                depth=self.depth,
            )
            mem_now = current_peak_memory_bytes(device)
            if mem_now is not None:
                peak_mem = mem_now if peak_mem is None else max(peak_mem, mem_now)

            total_drafted += res.stats.drafted
            total_accepted += res.stats.accepted
            total_target_forwards += res.stats.target_forwards

            queue_wait = (
                max(0.0, (req_start - wall_start) - req.arrival_time_s) if respect_arrivals else 0.0
            )
            gen_n = res.stats.generated_tokens
            mean_itl = (
                (res.stats.total_seconds - res.stats.ttft_seconds) / (gen_n - 1)
                if gen_n > 1
                else None
            )
            outputs_by_id[req.request_id] = RequestOutput(
                request_id=req.request_id,
                prompt_len=len(req.prompt),
                tokens=tuple(res.sequence),
                ttft_seconds=queue_wait + res.stats.ttft_seconds,
                total_seconds=queue_wait + res.stats.total_seconds,
                itl_seconds=(mean_itl,) * (gen_n - 1) if mean_itl is not None else (),
            )

        sync(device)
        total_seconds = time.perf_counter() - wall_start
        ordered_outputs = tuple(outputs_by_id[req.request_id] for req in requests)
        return EngineRunResult(
            engine_name=self._name,
            outputs=ordered_outputs,
            total_seconds=total_seconds,
            peak_memory_bytes=peak_mem,
            extra={
                "drafted": total_drafted,
                "accepted": total_accepted,
                "acceptance_rate": total_accepted / total_drafted if total_drafted else None,
                "target_forwards": total_target_forwards,
            },
        )


@dataclass(frozen=True)
class ParityReport:
    """Result of checking a `ServingEngine` against `LLMModel.generate` greedy ground truth."""

    engine_name: str
    passed: bool
    num_prompts: int
    mismatches: tuple[str, ...] = ()


@torch.no_grad()
def verify_engine_parity(
    model: LLMModel,
    engine: ServingEngine,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    *,
    eos_id: int | None = None,
) -> ParityReport:
    """Hard parity gate: every prompt's greedy output must match `LLMModel.generate` exactly."""
    model.eval()
    device = next(model.parameters()).device
    requests = [
        GenerationRequest(
            request_id=f"parity_{i}",
            prompt=tuple(int(t) for t in p),
            max_new_tokens=max_new_tokens,
            eos_id=eos_id,
            temperature=0.0,
        )
        for i, p in enumerate(prompts)
    ]
    result = engine.run(requests, respect_arrivals=False)
    mismatches: list[str] = []
    if len(result.outputs) != len(requests):
        mismatches.append(f"expected {len(requests)} outputs, got {len(result.outputs)}")
        return ParityReport(engine.name, False, len(requests), tuple(mismatches))

    for req, out in zip(requests, result.outputs, strict=True):
        idx = torch.tensor([list(req.prompt)], dtype=torch.long, device=device)
        ref = model.generate(idx, max_new_tokens, temperature=0.0, eos_token_id=eos_id)
        ref_tokens = tuple(int(t) for t in ref[0].tolist())
        if out.request_id != req.request_id:
            mismatches.append(
                f"request_id mismatch: expected {req.request_id}, got {out.request_id}"
            )
        if out.tokens != ref_tokens:
            mismatches.append(
                f"{req.request_id}: token mismatch "
                f"(got len={len(out.tokens)} vs ref len={len(ref_tokens)}; "
                f"got={out.tokens[:16]}... ref={ref_tokens[:16]}...)"
            )
    return ParityReport(
        engine_name=engine.name,
        passed=not mismatches,
        num_prompts=len(requests),
        mismatches=tuple(mismatches),
    )
