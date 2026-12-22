"""Unified multi-stage pipeline runner driven by a `PipelineSpec` from the Lab x Technique matrix.

Runs only the stages ticked in `spec`:
- Stage 1 (Pretrain): base pretraining with `spec.optimizer` and `spec.lr_schedule` (dense attention
  on QSA layers if Stage 2a `qsa_distill` is ticked; float weights/KV if mid-training QAT is
  deferred to Stage 2b).
- Stage 2a (QSA Indexer KL Distillation): runs when `spec.qsa_distill` is ticked on a QSA model
  (`qsa` / `gdn_qsa`). Freezes backbone and minimizes `KL(sg(a_hat) || softmax(I))` against dense
  attention's 4-token block mass distribution.
- Stage 2b (Mid-Training Sparse Adaptation &/or QAT): runs when `spec.qsa_distill`, `spec.kv_qat`,
  or `spec.weight_qat` is ticked. Unfreezes full model, enables sparse QSA + optional KL anchor,
  enables NVFP4/FP8 KV-cache QAT and/or int4/int8/ternary weight QAT (STE), and cools down.
- Stage 3 (Post-Training plan): records exact SFT / RL (`gspo`, `dapo`, `cispo`, `grpo`, `dpo`) /
  OPD commands matching `spec`'s ticks into `pipeline_summary.json`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from minillm.models.model import CausalSelfAttention, LLMConfig, LLMModel, load_continued
from minillm.models.qsa import QwenSparseAttention, qsa_modules, set_qsa_mode
from minillm.pipelines.matrix import PipelineSpec, posttrain_commands
from minillm.train.quantization import check_kv_mode, check_mode, quantize_linears
from minillm.train.train import (
    _BatchStream,
    evaluate_loss,
    get_device,
    get_lr_multiplier,
    save_checkpoint,
    train,
)


def _set_kv_cache_quant(model: LLMModel, mode: str) -> None:
    check_kv_mode(mode)
    model.config.kv_cache_quant = mode
    for m in model.modules():
        if isinstance(m, (CausalSelfAttention, QwenSparseAttention)):
            m.kv_cache_quant = mode


def _set_qsa_kl_weight(model: LLMModel, weight: float) -> None:
    if weight < 0.0:
        raise ValueError(f"qsa_kl_weight must be >= 0, got {weight}")
    model.config.qsa_kl_weight = weight
    for m in qsa_modules(model):
        m.kl_weight = weight


def _set_weight_quant(model: LLMModel, mode: str) -> None:
    check_mode(mode, model.config.activation_bits)
    model.config.weight_quant = mode
    if mode != "none":
        quantize_linears(model, mode, model.config.activation_bits)


def upgrade_to_qsa(
    checkpoint_path: str | Path,
    *,
    device: torch.device | None = None,
    qsa_block: int = 4,
    qsa_topk: int = 16,
    qsa_window: int = 8,
    qsa_index_heads: int = 4,
    qsa_index_dim: int = 32,
    qsa_indexer_fp8: bool = False,
    qsa_kl_weight: float = 0.0,
    kv_cache_quant: str | None = None,
    rope_theta: float | None = None,
    context_length: int | None = None,
) -> tuple[LLMModel, list[str]]:
    """Upgrade a `dense` or `gdn` checkpoint to `qsa` or `gdn_qsa`, preserving backbone weights."""
    payload: dict[str, Any] = torch.load(
        checkpoint_path, map_location=device or torch.device("cpu"), weights_only=True
    )
    base_attn = str(payload["config"].get("attn_type", "dense"))
    target_map = {"dense": "qsa", "gdn": "gdn_qsa", "qsa": "qsa", "gdn_qsa": "gdn_qsa"}
    if base_attn not in target_map:
        raise ValueError(
            f"cannot upgrade attn_type={base_attn!r} to QSA; expected dense, gdn, qsa, or gdn_qsa"
        )
    overrides: dict[str, Any] = {
        "attn_type": target_map[base_attn],
        "qsa_block": qsa_block,
        "qsa_topk": qsa_topk,
        "qsa_window": qsa_window,
        "qsa_index_heads": qsa_index_heads,
        "qsa_index_dim": qsa_index_dim,
        "qsa_indexer_fp8": qsa_indexer_fp8,
        "qsa_kl_weight": qsa_kl_weight,
    }
    if kv_cache_quant is not None:
        overrides["kv_cache_quant"] = kv_cache_quant
    if rope_theta is not None:
        overrides["rope_theta"] = rope_theta
    if context_length is not None:
        overrides["context_length"] = context_length
    return load_continued(checkpoint_path, device=device, **overrides)


@torch.no_grad()
def evaluate_qsa(
    model: LLMModel,
    data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int = 20,
    bf16: bool = False,
) -> dict[str, float]:
    """Measure dense loss, sparse loss, dense-vs-sparse gap, indexer KL, and top-k mass recall."""
    layers = qsa_modules(model)
    if not layers:
        raise ValueError("evaluate_qsa requires a model with QwenSparseAttention layers")

    saved_states = [(m.qsa_mode, m.record_metrics) for m in layers]
    was_training = model.training
    model.to(device)
    model.eval()
    amp: AbstractContextManager[Any] = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
    )
    dense_losses: list[float] = []
    sparse_losses: list[float] = []
    kl_vals: list[float] = []
    recall_vals: list[float] = []

    try:
        for i, (x, y) in enumerate(data_loader):
            if i >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)

            set_qsa_mode(model, "indexer", record_metrics=True)
            with amp:
                d_logits, _ = model(x)
            d_ce = F.cross_entropy(d_logits.float().transpose(1, 2), y)
            dense_losses.append(float(d_ce.item()))

            batch_kls = [float(m.last_kl_loss.item()) for m in layers if m.last_kl_loss is not None]
            batch_rec = [
                float(m.last_topk_recall.item()) for m in layers if m.last_topk_recall is not None
            ]
            if batch_kls:
                kl_vals.append(sum(batch_kls) / len(batch_kls))
            if batch_rec:
                recall_vals.append(sum(batch_rec) / len(batch_rec))

            set_qsa_mode(model, "sparse", record_metrics=False)
            with amp:
                s_logits, _ = model(x)
            s_ce = F.cross_entropy(s_logits.float().transpose(1, 2), y)
            sparse_losses.append(float(s_ce.item()))
    finally:
        for m, (mode, rec) in zip(layers, saved_states, strict=True):
            m.qsa_mode = mode
            m.record_metrics = rec
        model.train(was_training)

    dense_mean = sum(dense_losses) / max(1, len(dense_losses))
    sparse_mean = sum(sparse_losses) / max(1, len(sparse_losses))
    return {
        "dense_loss": dense_mean,
        "sparse_loss": sparse_mean,
        "loss_gap": sparse_mean - dense_mean,
        "indexer_kl": sum(kl_vals) / max(1, len(kl_vals)) if kl_vals else float("nan"),
        "topk_recall": sum(recall_vals) / max(1, len(recall_vals)) if recall_vals else float("nan"),
    }


def distill_qsa_indexer(
    model: LLMModel,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    steps: int = 200,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    warmup_steps: int = 20,
    grad_clip: float = 1.0,
    grad_accum_steps: int = 1,
    eval_interval: int = 50,
    eval_batches: int = 20,
    checkpoint_dir: str | Path = "runs/qsa_indexer",
    device: torch.device | None = None,
    bf16: bool = False,
    lr_schedule: str = "cosine",
    decay_frac: float = 0.2,
    min_lr_ratio: float = 0.1,
) -> dict[str, Any]:
    """Stage 2a: freeze backbone and distill QSA indexers via KL to dense block attention mass."""
    if steps < 1 or grad_accum_steps < 1 or eval_interval < 1 or warmup_steps < 0:
        raise ValueError("need steps, grad_accum_steps, eval_interval >= 1 and warmup_steps >= 0")
    layers = qsa_modules(model)
    if not layers:
        raise ValueError("distill_qsa_indexer requires a model with QwenSparseAttention layers")

    dev = device or get_device()
    model.to(dev)
    amp: AbstractContextManager[Any] = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16) if bf16 else nullcontext()
    )

    before = (
        evaluate_qsa(model, val_loader, dev, max_batches=eval_batches, bf16=bf16)
        if val_loader is not None
        else None
    )

    saved_req = {name: p.requires_grad for name, p in model.named_parameters()}
    saved_training = model.training
    indexer_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        is_idx = ".qsa_indexer_" in name
        p.requires_grad = is_idx
        if is_idx:
            indexer_params.append(p)
    if not indexer_params:
        raise ValueError("model has no qsa_indexer_* parameters to distill")

    optimizer = AdamW(indexer_params, lr=learning_rate, weight_decay=weight_decay)
    stream = _BatchStream(train_loader)
    history: list[dict[str, float]] = []

    try:
        model.eval()
        set_qsa_mode(model, "indexer", record_metrics=True)

        for step in range(steps):
            lr_mult = get_lr_multiplier(
                step,
                warmup_steps=warmup_steps,
                total_steps=steps,
                min_ratio=min_lr_ratio,
                schedule=lr_schedule,
                decay_frac=decay_frac,
            )
            current_lr = learning_rate * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)
            kl_acc = 0.0
            recall_acc = 0.0
            for _ in range(grad_accum_steps):
                x, _ = stream.next()
                x = x.to(dev)
                with amp:
                    model(x)
                kls = [m.last_kl_loss for m in layers if m.last_kl_loss is not None]
                if not kls:
                    raise RuntimeError(
                        "QSA indexer KL loss was empty: sequence length must exceed qsa_block"
                    )
                micro_kl = torch.stack(kls).mean()
                (micro_kl / grad_accum_steps).backward()  # type: ignore[no-untyped-call]
                kl_acc += float(micro_kl.detach().item()) / grad_accum_steps
                recs = [m.last_topk_recall for m in layers if m.last_topk_recall is not None]
                if recs:
                    recall_acc += float(torch.stack(recs).mean().item()) / grad_accum_steps

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(indexer_params, max_norm=grad_clip)
            optimizer.step()

            if step % eval_interval == 0 or step == steps - 1:
                row: dict[str, float] = {
                    "step": float(step),
                    "train_kl": kl_acc,
                    "train_topk_recall": recall_acc,
                    "lr": current_lr,
                }
                if val_loader is not None:
                    val_metrics = evaluate_qsa(
                        model, val_loader, dev, max_batches=eval_batches, bf16=bf16
                    )
                    row["val_kl"] = val_metrics["indexer_kl"]
                    row["val_topk_recall"] = val_metrics["topk_recall"]
                    row["val_loss_gap"] = val_metrics["loss_gap"]
                    model.eval()
                    set_qsa_mode(model, "indexer", record_metrics=True)
                history.append(row)
    finally:
        for name, p in model.named_parameters():
            p.requires_grad = saved_req[name]
        set_qsa_mode(model, "sparse", record_metrics=False)
        model.train(saved_training)

    after = (
        evaluate_qsa(model, val_loader, dev, max_batches=eval_batches, bf16=bf16)
        if val_loader is not None
        else None
    )
    ckpt_path = Path(checkpoint_dir) / "ckpt.pt"
    val_score = after["sparse_loss"] if after is not None else history[-1]["train_kl"]
    save_checkpoint(
        ckpt_path,
        model,
        None,
        steps - 1,
        val_score,
        {"qsa_indexer_metrics": {"before": before, "after": after}},
    )
    return {
        "history": history,
        "before": before,
        "after": after,
        "checkpoint_path": str(ckpt_path),
        "indexer_params": sum(p.numel() for p in indexer_params),
        "steps": steps,
    }


def adapt_qsa_sparse(
    model: LLMModel,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    steps: int = 200,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    warmup_steps: int = 20,
    grad_clip: float = 1.0,
    grad_accum_steps: int = 1,
    eval_interval: int = 50,
    eval_batches: int = 20,
    checkpoint_dir: str | Path = "runs/qsa_sparse",
    device: torch.device | None = None,
    bf16: bool = False,
    optim: str = "muon",
    lr_schedule: str = "wsd",
    decay_frac: float = 0.2,
    min_lr_ratio: float = 0.1,
    qsa_kl_weight: float = 0.05,
    kv_cache_quant: str | None = None,
    weight_quant: str | None = None,
    save_final: bool = True,
) -> dict[str, Any]:
    """Stage 2b: unfreeze full model for sparse QSA adaptation and/or KV/weight QAT."""
    if not qsa_modules(model):
        raise ValueError("adapt_qsa_sparse requires a model with QwenSparseAttention layers")
    dev = device or get_device()
    for p in model.parameters():
        p.requires_grad = True
    set_qsa_mode(model, "sparse", record_metrics=False)
    _set_qsa_kl_weight(model, qsa_kl_weight)
    if kv_cache_quant is not None:
        _set_kv_cache_quant(model, kv_cache_quant)
    if weight_quant is not None:
        _set_weight_quant(model, weight_quant)

    train_res = train(
        model,
        train_loader,
        val_loader,
        max_steps=steps,
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        eval_interval=eval_interval,
        eval_batches=eval_batches,
        checkpoint_dir=checkpoint_dir,
        device=dev,
        grad_accum_steps=grad_accum_steps,
        bf16=bf16,
        optim=optim,
        min_lr_ratio=min_lr_ratio,
        lr_schedule=lr_schedule,
        decay_frac=decay_frac,
        save_final=save_final,
    )
    qsa_eval = (
        evaluate_qsa(model, val_loader, dev, max_batches=eval_batches, bf16=bf16)
        if val_loader is not None
        else None
    )
    return {
        "train_result": train_res,
        "qsa_eval": qsa_eval,
        "checkpoint_path": train_res["checkpoint_path"],
    }


def run_pipeline(
    spec: PipelineSpec,
    config: LLMConfig,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    out_dir: str | Path = "runs/pipeline",
    pretrain_steps: int = 200,
    indexer_steps: int = 50,
    midtrain_steps: int = 100,
    pretrain_lr: float = 1e-3,
    indexer_lr: float = 1e-3,
    midtrain_lr: float = 3e-4,
    weight_decay: float = 0.1,
    decay_frac: float = 0.2,
    qsa_kl_weight: float = 0.05,
    grad_accum_steps: int = 1,
    eval_interval: int = 50,
    eval_batches: int = 20,
    device: torch.device | None = None,
    bf16: bool = False,
) -> dict[str, Any]:
    """Execute the complete multi-stage training pipeline selected by `spec`."""
    if spec.qsa_distill and config.attn_type not in ("qsa", "gdn_qsa"):
        raise ValueError(
            f"spec.qsa_distill requires attention 'qsa' or 'gdn_qsa', got {config.attn_type!r}"
        )
    dev = device or get_device()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    optim = spec.optimizer_name()
    lr_schedule = spec.lr_schedule

    # Stage 1: Base pretraining (float weights/KV when mid-training QAT is ticked, dense on QSA).
    s1_cfg = replace(
        config,
        kv_cache_quant="none",
        weight_quant="none",
        qsa_kl_weight=0.0,
    )
    model = LLMModel(s1_cfg)
    has_qsa = bool(qsa_modules(model))
    if has_qsa and spec.qsa_distill:
        set_qsa_mode(model, "dense", record_metrics=False)

    stage1_dir = root / "stage1_pretrain"
    s1_res = train(
        model,
        train_loader,
        val_loader,
        max_steps=pretrain_steps,
        warmup_steps=max(1, pretrain_steps // 20),
        learning_rate=pretrain_lr,
        weight_decay=weight_decay,
        eval_interval=min(eval_interval, pretrain_steps),
        eval_batches=eval_batches,
        checkpoint_dir=stage1_dir,
        device=dev,
        grad_accum_steps=grad_accum_steps,
        bf16=bf16,
        optim=optim,
        lr_schedule=lr_schedule,
        decay_frac=decay_frac,
        save_final=True,
    )
    s1_val = (
        evaluate_loss(model, val_loader, dev, max_batches=eval_batches, bf16=bf16)
        if val_loader is not None
        else float("nan")
    )
    final_ckpt: str = s1_res["checkpoint_path"]
    stages_run = ["stage1_pretrain"]

    summary: dict[str, Any] = {
        "spec": spec.to_dict(),
        "stages_run": stages_run,
        "stage1_pretrain": {
            "checkpoint": s1_res["checkpoint_path"],
            "val_loss": s1_val if math.isfinite(s1_val) else None,
            "steps": pretrain_steps,
            "tokens": s1_res["tokens"],
            "optimizer": spec.optimizer,
            "lr_schedule": lr_schedule,
        },
    }

    # Stage 2a: QSA Indexer KL Distillation (only when ticked).
    if spec.qsa_distill and has_qsa:
        s2a_res = distill_qsa_indexer(
            model,
            train_loader,
            val_loader,
            steps=indexer_steps,
            learning_rate=indexer_lr,
            warmup_steps=max(1, indexer_steps // 10),
            grad_accum_steps=grad_accum_steps,
            eval_interval=min(eval_interval, indexer_steps),
            eval_batches=eval_batches,
            checkpoint_dir=root / "stage2a_qsa_indexer",
            device=dev,
            bf16=bf16,
            lr_schedule="cosine",
        )
        stages_run.append("stage2a_qsa_indexer")
        final_ckpt = s2a_res["checkpoint_path"]
        summary["stage2a_qsa_indexer"] = {
            "checkpoint": s2a_res["checkpoint_path"],
            "indexer_params": s2a_res["indexer_params"],
            "before": s2a_res["before"],
            "after": s2a_res["after"],
            "steps": indexer_steps,
        }

    # Stage 2b: Mid-Training Sparse Adaptation and/or KV/Weight QAT (only when ticked).
    if spec.needs_midtrain() and midtrain_steps > 0:
        stage2b_dir = root / ("stage2b_qsa_sparse" if has_qsa else "stage2b_midtrain_qat")
        if has_qsa:
            s2b_res = adapt_qsa_sparse(
                model,
                train_loader,
                val_loader,
                steps=midtrain_steps,
                learning_rate=midtrain_lr,
                weight_decay=weight_decay,
                warmup_steps=max(1, midtrain_steps // 10),
                grad_accum_steps=grad_accum_steps,
                eval_interval=min(eval_interval, midtrain_steps),
                eval_batches=eval_batches,
                checkpoint_dir=stage2b_dir,
                device=dev,
                bf16=bf16,
                optim=optim,
                lr_schedule=lr_schedule,
                decay_frac=decay_frac,
                qsa_kl_weight=qsa_kl_weight,
                kv_cache_quant=spec.kv_qat,
                weight_quant=spec.weight_qat,
                save_final=True,
            )
            stages_run.append("stage2b_qsa_sparse")
            final_ckpt = s2b_res["checkpoint_path"]
            summary["stage2b_qsa_sparse"] = {
                "checkpoint": s2b_res["checkpoint_path"],
                "kv_cache_quant": spec.kv_qat,
                "weight_quant": spec.weight_qat,
                "qsa_kl_weight": qsa_kl_weight,
                "qsa_eval": s2b_res["qsa_eval"],
                "steps": midtrain_steps,
                "tokens": s2b_res["train_result"]["tokens"],
            }
        else:
            if spec.kv_qat != "none":
                _set_kv_cache_quant(model, spec.kv_qat)
            if spec.weight_qat != "none":
                _set_weight_quant(model, spec.weight_qat)
            s2b_train = train(
                model,
                train_loader,
                val_loader,
                max_steps=midtrain_steps,
                warmup_steps=max(1, midtrain_steps // 10),
                learning_rate=midtrain_lr,
                weight_decay=weight_decay,
                eval_interval=min(eval_interval, midtrain_steps),
                eval_batches=eval_batches,
                checkpoint_dir=stage2b_dir,
                device=dev,
                grad_accum_steps=grad_accum_steps,
                bf16=bf16,
                optim=optim,
                lr_schedule=lr_schedule,
                decay_frac=decay_frac,
                save_final=True,
            )
            s2b_val = (
                evaluate_loss(model, val_loader, dev, max_batches=eval_batches, bf16=bf16)
                if val_loader is not None
                else float("nan")
            )
            stages_run.append("stage2b_midtrain_qat")
            final_ckpt = s2b_train["checkpoint_path"]
            summary["stage2b_midtrain_qat"] = {
                "checkpoint": s2b_train["checkpoint_path"],
                "kv_cache_quant": spec.kv_qat,
                "weight_quant": spec.weight_qat,
                "val_loss": s2b_val if math.isfinite(s2b_val) else None,
                "steps": midtrain_steps,
                "tokens": s2b_train["tokens"],
            }

    summary["stage3_posttrain"] = posttrain_commands(spec, final_ckpt)
    summary["final_checkpoint"] = final_ckpt
    (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
