"""CLI entry point for locked M0-M5 serving benchmarks (`python -m minillm.serving`)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import torch

from minillm.models.model import LLMConfig, LLMModel
from minillm.serving.benchmark import benchmark_engine, format_benchmark_markdown
from minillm.serving.engine import StaticBatchEngine, verify_engine_parity
from minillm.serving.traces import build_standard_suite
from minillm.train.manifest import write_manifest
from minillm.train.pretrained import from_pretrained


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(raw)


def _build_model(profile: str, device: torch.device, seed: int) -> LLMModel:
    torch.manual_seed(seed)
    if profile == "modern-20m":
        cfg = LLMConfig(
            vocab_size=4096,
            context_length=512,
            d_model=384,
            num_layers=6,
            num_heads=6,
            num_kv_heads=2,
            d_ff=1024,
            pos_encoding="rope",
            norm="rmsnorm",
            mlp_type="swiglu",
            bias=False,
            use_sdpa=True,
        )
        return LLMModel(cfg).to(device).eval()
    if profile == "gpt2-shape":
        cfg = LLMConfig(
            vocab_size=50257,
            context_length=1024,
            d_model=768,
            num_layers=12,
            num_heads=12,
            use_sdpa=True,
        )
        return LLMModel(cfg).to(device).eval()
    if profile == "gpt2-pretrained":
        return from_pretrained("gpt2", device=device).eval()
    raise ValueError(
        f"unknown model profile {profile!r}; "
        "choose from 'modern-20m', 'gpt2-shape', 'gpt2-pretrained'"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minillm.serving",
        description="Run locked serving parity checks and ground-truth replay benchmarks.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target torch device: auto, cpu, mps, cuda, cuda:0 (default: auto)",
    )
    parser.add_argument(
        "--profile",
        default="modern-20m",
        choices=("modern-20m", "gpt2-shape", "gpt2-pretrained"),
        help="Reference model configuration (default: modern-20m)",
    )
    parser.add_argument(
        "--scale",
        default="small",
        choices=("tiny", "small", "full"),
        help="Workload suite scale (default: small)",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Static batch size (default: 8)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per workload")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per workload")
    parser.add_argument("--seed", type=int, default=2026, help="Model & trace seed")
    parser.add_argument(
        "--respect-arrivals",
        action="store_true",
        help="Sleep to respect replay arrival timestamps (measures queueing delay)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report + manifest",
    )
    args = parser.parse_args(argv)

    device = _resolve_device(args.device)
    model = _build_model(args.profile, device, args.seed)
    engine = StaticBatchEngine(
        model,
        max_batch_size=args.batch_size,
        name=f"static_batch_m0_b{args.batch_size}",
    )

    # Hard correctness gate before any timing.
    parity_prompts = [[1, 2, 3, 4], [7], [0, 5, 9, 11, 13, 15]]
    parity = verify_engine_parity(model, engine, parity_prompts, max_new_tokens=6)
    if not parity.passed:
        raise RuntimeError(f"Serving parity gate failed: {parity.mismatches}")

    scale: Literal["tiny", "small", "full"] = args.scale
    suite = build_standard_suite(
        vocab_size=model.config.vocab_size,
        context_length=model.config.context_length,
        scale=scale,
        seed=args.seed,
    )
    # Benchmark main suite (W1-W3); keep W_holdout reported separately.
    main_traces = {k: v for k, v in suite.items() if k != "W_holdout"}
    report = benchmark_engine(
        engine,
        main_traces,
        warmup=args.warmup,
        repeats=args.repeats,
        respect_arrivals=args.respect_arrivals,
        context={
            "milestone": "M0",
            "profile": args.profile,
            "device": str(device),
            "scale": args.scale,
            "holdout_sha256": suite["W_holdout"].sha256,
        },
    )
    print(format_benchmark_markdown(report))
    if args.output is not None:
        write_manifest(args.output, report.to_dict())
        print(f"\nSaved M0 report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
