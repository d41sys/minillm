"""Backward-compatible Qwen 4 entry points backed by `minillm.pipelines`."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from minillm.models.model import LLMConfig
from minillm.pipelines import (
    adapt_qsa_sparse,
    apply_ticks,
    build_config,
    distill_qsa_indexer,
    evaluate_qsa,
    get_preset,
    run_pipeline,
    upgrade_to_qsa,
)

__all__ = [
    "adapt_qsa_sparse",
    "distill_qsa_indexer",
    "evaluate_qsa",
    "qwen4_config",
    "run_qwen4_pipeline",
    "upgrade_to_qsa",
]


def qwen4_config(
    vocab_size: int = 1024,
    context_length: int = 256,
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    *,
    num_kv_heads: int | None = None,
    d_ff: int | None = None,
    dropout: float = 0.0,
    attn_type: str | None = None,
    hc_streams: int = 4,
    n_experts: int = 8,
    n_shared_experts: int = 1,
    moe_top_k: int = 2,
    ngram_buckets: int = 2048,
    ngram_layer: int | None = None,
    ngram_gated: bool = True,
    ngram_conv_kernel: int = 4,
    mtp_depth: int = 1,
    mtp_weight: float = 0.3,
    qsa_block: int = 4,
    qsa_topk: int = 16,
    qsa_window: int = 8,
    qsa_index_heads: int = 4,
    qsa_index_dim: int = 32,
    qsa_indexer_fp8: bool = False,
    qsa_kl_weight: float = 0.0,
    kv_cache_quant: str = "none",
    muon_per_head: bool = True,
    rope_theta: float = 10000.0,
) -> LLMConfig:
    """Build a Qwen 4 hybrid `LLMConfig` from `LAB_MATRIX['qwen4']`."""
    spec = get_preset("qwen4")
    ticks: list[str] = [f"kv_qat={kv_cache_quant}"]
    unticks: list[str] = []
    if attn_type is not None:
        ticks.append(f"attention={attn_type}")
    if hc_streams < 2:
        ticks.append("residual=plain")
    if n_experts == 0:
        unticks.append("moe")
    if ngram_buckets == 0:
        unticks.append("ple")
    elif not ngram_gated:
        ticks.append("ple=plain")
    if mtp_depth == 0:
        unticks.append("mtp")
    if not muon_per_head:
        ticks.append("optimizer=muon")
    spec = apply_ticks(spec, tick=ticks, untick=unticks)
    return build_config(
        spec,
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        d_ff=d_ff,
        dropout=dropout,
        hc_streams=hc_streams,
        n_experts=n_experts,
        n_shared_experts=n_shared_experts,
        moe_top_k=moe_top_k,
        ngram_buckets=ngram_buckets,
        ngram_layer=ngram_layer,
        ngram_conv_kernel=ngram_conv_kernel,
        mtp_depth=mtp_depth,
        mtp_weight=mtp_weight,
        qsa_block=qsa_block,
        qsa_topk=qsa_topk,
        qsa_window=qsa_window,
        qsa_index_heads=qsa_index_heads,
        qsa_index_dim=qsa_index_dim,
        qsa_indexer_fp8=qsa_indexer_fp8,
        qsa_kl_weight=qsa_kl_weight,
        rope_theta=rope_theta,
        include_midtrain_qat=True,
    )


def run_qwen4_pipeline(
    config: LLMConfig,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    out_dir: str | Path = "runs/qwen4",
    pretrain_steps: int = 200,
    indexer_steps: int = 50,
    sparse_steps: int = 100,
    pretrain_lr: float = 1e-3,
    indexer_lr: float = 1e-3,
    sparse_lr: float = 3e-4,
    weight_decay: float = 0.1,
    optim: str = "muon",
    lr_schedule: str = "wsd",
    decay_frac: float = 0.2,
    kv_cache_quant: str = "nvfp4",
    qsa_kl_weight: float = 0.05,
    grad_accum_steps: int = 1,
    eval_interval: int = 50,
    eval_batches: int = 20,
    device: torch.device | None = None,
    bf16: bool = False,
) -> dict[str, Any]:
    """Run the 3-stage Qwen 4 pipeline via the unified `pipelines.run_pipeline` runner."""
    opt_choice = "muon_per_head" if (optim == "muon" and config.muon_per_head) else optim
    spec = replace(
        get_preset("qwen4"),
        optimizer=opt_choice,
        lr_schedule=lr_schedule,
        kv_qat=kv_cache_quant,
    )
    return run_pipeline(
        spec,
        config,
        train_loader,
        val_loader,
        out_dir=out_dir,
        pretrain_steps=pretrain_steps,
        indexer_steps=indexer_steps,
        midtrain_steps=sparse_steps,
        pretrain_lr=pretrain_lr,
        indexer_lr=indexer_lr,
        midtrain_lr=sparse_lr,
        weight_decay=weight_decay,
        decay_frac=decay_frac,
        qsa_kl_weight=qsa_kl_weight,
        grad_accum_steps=grad_accum_steps,
        eval_interval=eval_interval,
        eval_batches=eval_batches,
        device=device,
        bf16=bf16,
    )
