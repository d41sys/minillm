"""Core pretraining loop: mixed precision, gradient accumulation, DDP, profiling, and resume.

Optimizers and checkpoint utilities live in dedicated modules:
- `minillm.train.optim`: AdamW, Muon, MuonAdamW, QK-Clip, LR schedules
- `minillm.train.checkpoint`: atomic save/load and RNG state capture/restore
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from minillm.data.dataset import shard_sampler
from minillm.models.model import LLMModel, count_parameters
from minillm.train import distributed as dd
from minillm.train.checkpoint import (
    _atomic_save,
    capture_rng,
    last_checkpoint_path,
    load_checkpoint,
    load_model,
    restore_rng,
    save_checkpoint,
)
from minillm.train.optim import (
    NS_FAST,
    NS_FINAL,
    Muon,
    MuonAdamW,
    apply_qk_clip,
    configure_optimizers,
    dense_attentions,
    get_lr_multiplier,
    newton_schulz,
)

_DTYPES = ("fp32", "bf16", "fp16")
_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
STATE_VERSION = 1
PROFILE_STEPS = 5  # profiler schedule: 1 wait + 1 warmup + 3 recorded optimizer steps


def get_device() -> torch.device:
    """Select best available accelerator in order: mps -> cuda -> cpu.

    Under torchrun (LOCAL_RANK set) cuda means the process's own GPU, `cuda:LOCAL_RANK`.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        local = os.environ.get("LOCAL_RANK")
        return torch.device("cuda", int(local)) if local is not None else torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int = 20,
    bf16: bool = False,
) -> float:
    """Average cross-entropy per window over the first `max_batches` batches."""
    losses = window_losses(model, data_loader, device, max_batches=max_batches, bf16=bf16)
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def window_losses(
    model: nn.Module,
    data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int | None = None,
    bf16: bool = False,
) -> list[float]:
    """Mean cross-entropy of each window (dropout off), in loader order; first batches only."""
    model.eval()
    out: list[float] = []
    non_blocking = device.type == "cuda"
    amp: AbstractContextManager[Any] = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
    )
    for i, (x, y) in enumerate(data_loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        with amp:
            logits, _ = model(x)
        ce = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
        out.extend(ce.mean(dim=1).tolist())
    model.train()
    return out


def flops_per_token(model: LLMModel, seq_len: int) -> int:
    """Approximate training FLOPs per token: 6 N + 12 L d T (PaLM appendix B).

    N counts the parameters one token multiplies with (MoE: only the top-k experts; the tied
    embedding once, as the output projection; the learned position table is a lookup, left out).
    The attention term assumes dense attention over `seq_len` and ignores the causal half, CSA,
    MTP and norms, so it is an estimate for MFU, not a measurement.
    """
    cfg = model.config
    n = count_parameters(model, active=True)
    if cfg.pos_encoding == "learned":
        n -= model.wpe.weight.numel()
    return 6 * n + 12 * cfg.num_layers * cfg.d_model * seq_len


def _resolve_dtype(dtype: str | None, bf16: bool) -> str:
    if dtype is None:
        return "bf16" if bf16 else "fp32"
    if dtype not in _DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}: expected one of {_DTYPES}")
    if bf16 and dtype != "bf16":
        raise ValueError(f"bf16=True conflicts with dtype={dtype!r}")
    return dtype


def _autocast(device: torch.device, precision: str) -> AbstractContextManager[Any]:
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=_AMP_DTYPES[precision])


def _sync(device: torch.device) -> None:
    """Wait for queued device work so a wall-clock read means finished work."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _data_descriptor(loader: object) -> dict[str, Any] | None:
    """What must be identical for a resumed loader to continue the same order over the same data;
    None when the loader's position cannot be saved (not a `ShardSampler` loader)."""
    sampler = shard_sampler(loader)
    if sampler is None:
        return None
    fingerprint = getattr(getattr(loader, "dataset", None), "fingerprint", None)
    return {
        "seed": sampler.seed,
        "shuffle": sampler.shuffle,
        "num_samples": sampler.num_samples,
        "world_size": sampler.world_size,
        "batch_size": getattr(loader, "batch_size", None),
        "fingerprint": fingerprint() if callable(fingerprint) else None,
    }


class _BatchStream:
    """Endless batches from a loader, counting the epoch and the batches taken in it, so the
    position can be saved and a `ShardSampler` loader re-seeked to it."""

    def __init__(
        self, loader: Iterable[tuple[torch.Tensor, torch.Tensor]], epoch: int = 0, consumed: int = 0
    ) -> None:
        self.loader = loader
        self.sampler = shard_sampler(loader)
        self.epoch, self.consumed = epoch, consumed
        self._open()

    def _open(self) -> None:
        if self.sampler is not None:
            batch_size = getattr(self.loader, "batch_size", None) or 1
            self.sampler.seek(self.epoch, self.consumed * batch_size)
        self.it = iter(self.loader)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            batch = next(self.it)
        except StopIteration:
            self.epoch, self.consumed = self.epoch + 1, 0
            self._open()
            try:
                batch = next(self.it)
            except StopIteration:
                raise ValueError("train_loader yields no batches") from None
        self.consumed += 1
        return batch


def _check_resume(
    state: dict[str, Any],
    saved_config: dict[str, Any],
    config: dict[str, Any],
    hparams: dict[str, Any],
    data: dict[str, Any] | None,
) -> None:
    """Raise unless continuing from `state` keeps the run's meaning: same schedule, optimiser
    settings, model, rank count and training data."""
    problems: list[str] = []
    if state.get("version") != STATE_VERSION:
        problems.append(f"state version {state.get('version')!r}, expected {STATE_VERSION}")
    saved_hparams = state["hparams"]
    for key, now in hparams.items():
        if saved_hparams.get(key) != now:
            problems.append(f"{key}: saved {saved_hparams.get(key)!r}, now {now!r}")
    if saved_config != config:
        problems.append("model config differs from the checkpoint's")
    saved_data = state["data"]
    if data is None:
        problems.append(
            "train_loader has no savable position: build it with create_dataloader(..., seed=...)"
        )
    elif data["fingerprint"] is None:
        problems.append("train_loader's dataset has no fingerprint() to verify the data")
    elif saved_data is None:
        problems.append("the checkpoint was written for a loader without a savable position")
    else:
        for key, now in data.items():
            if saved_data.get(key) == now:
                continue
            if key == "fingerprint":
                problems.append("training data changed (token fingerprint differs)")
            else:
                problems.append(f"{key}: saved {saved_data.get(key)!r}, now {now!r}")
    if problems:
        raise ValueError("cannot resume: " + "; ".join(problems))


def train(
    model: LLMModel,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
    max_steps: int = 1000,
    warmup_steps: int = 100,
    learning_rate: float = 6e-4,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_interval: int = 100,
    eval_batches: int = 20,
    checkpoint_dir: str | Path = "runs/minillm",
    device: torch.device | None = None,
    grad_accum_steps: int = 1,
    bf16: bool = False,
    optim: str = "adamw",
    min_lr_ratio: float = 0.1,
    *,
    dtype: str | None = None,
    compile_model: bool = False,
    peak_flops: float | None = None,
    profile_trace: str | Path | None = None,
    resume: str | Path | None = None,
    stop_after: int | None = None,
    log_max_logit: bool = False,
    lr_schedule: str = "cosine",
    decay_frac: float = 0.2,
    z_loss: float = 0.0,
    save_final: bool = False,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Execute pretraining loop.

    `max_steps` is the TOTAL number of optimizer steps, the horizon of the LR schedule; each step
    accumulates `grad_accum_steps` micro-batches. `dtype` is "fp32", "bf16" or "fp16" (with a
    GradScaler); None means "bf16" if `bf16` else "fp32". `compile_model` runs the forward through
    `torch.compile`; evaluation and checkpoints use the plain model.

    Distributed: with an initialised process group every rank must call this with the same
    arguments and a `create_dataloader(..., rank=, world_size=)` train loader. The model is
    wrapped in DDP (dense models skip the all-reduce until the last micro-batch of a step; MoE
    models sync every micro-batch), losses are averaged over ranks, each rank evaluates the full
    `val_loader`, and only rank 0 writes.

    Files: `ckpt.pt` is the best-validation model. `last.pt` (see `last_checkpoint_path`) is
    rewritten at every evaluation step, at `stop_after` and at the end, with the model, optimizer
    and a `train_state` (next step, hyperparameters, per-rank RNG, loader position, history).
    `resume` is such a file and must sit in `checkpoint_dir` (the run continues in place, so
    `ckpt.pt` stays that run's best): training continues with the same schedule and data order,
    bit-exact on the same hardware and rank count (cpu and cuda; not mps, whose RNG is not saved).
    `stop_after` ends the call after that many TOTAL steps
    without changing the schedule, e.g. for time-limited jobs.

    Besides the loss history the result reports tokens, `train_seconds` (without evaluation,
    checkpoints and, with `compile_model`, the first step), tokens/s, CUDA peak memory and
    `flops_per_token`; `mfu` is set only when `peak_flops` (FLOP/s of ONE device at this dtype)
    is given.

    With `model.config.qk_clip` > 0 every optimizer step is followed by QK-clip (`apply_qk_clip`);
    `log_max_logit` adds that step's largest attention logit to each history row, and returns
    `step_loss` and `step_max_logit`: this rank's training loss and largest logit of every step
    run in this call (empty without the flag; a resumed call logs only its own steps). Both
    measure the explicit attention scores, so they skip the fused SDPA kernel in training
    forwards and cannot be combined with `compile_model`.
    """
    if max_steps < 1 or grad_accum_steps < 1 or eval_interval < 1 or warmup_steps < 0:
        raise ValueError(
            "need max_steps, grad_accum_steps, eval_interval >= 1 and warmup_steps >= 0"
        )
    if stop_after is not None and not 1 <= stop_after <= max_steps:
        raise ValueError(f"stop_after must be in [1, max_steps={max_steps}], got {stop_after}")
    if peak_flops is not None and peak_flops <= 0:
        raise ValueError(f"peak_flops must be positive, got {peak_flops}")
    precision = _resolve_dtype(dtype, bf16)
    if device is None:
        device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    world, rank = dd.world_size(), dd.rank()
    distributed = world > 1
    if distributed and device.type == "mps":
        raise ValueError("DDP needs cuda or cpu devices, not mps")
    if resume is not None and device.type == "mps":
        raise ValueError("resume is not supported on mps: its RNG state is not saved")
    sampler = shard_sampler(train_loader)
    if distributed and (sampler is None or sampler.world_size != world or sampler.rank != rank):
        raise ValueError(
            f"rank {rank} of {world} needs a train_loader sharded for it: "
            "create_dataloader(..., seed=, rank=, world_size=); MixedLoader and plain DataLoaders "
            "would feed every rank the same data"
        )

    model.to(device)
    model.train()
    cfg = model.config
    track = cfg.qk_clip > 0 or log_max_logit
    attns = dense_attentions(model) if track else []
    if track and not attns:
        raise ValueError("qk_clip and log_max_logit need dense attention modules")
    if track and compile_model:
        raise ValueError("qk_clip and log_max_logit cannot run under compile_model")
    for m in attns:
        m.track_logits = True
    peak = torch.zeros(())

    optimizer = configure_optimizers(
        model, weight_decay=weight_decay, learning_rate=learning_rate, optim=optim
    )
    scaler = GradScaler(device.type, enabled=precision == "fp16")

    best_val_loss = float("inf")

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "ckpt.pt"
    last_ckpt_path = last_checkpoint_path(ckpt_dir)

    hparams: dict[str, Any] = {
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "grad_accum_steps": grad_accum_steps,
        "optim": optim,
        "min_lr_ratio": min_lr_ratio,
        "dtype": precision,
        "world_size": world,
        "log_max_logit": log_max_logit,
    }
    data = _data_descriptor(train_loader)

    history: list[dict[str, float]] = []
    saved = False
    non_blocking = device.type == "cuda"
    initial_val_loss: float | None = None
    start = 0
    state: dict[str, Any] | None = None
    if resume is not None:
        payload: dict[str, Any] = torch.load(resume, map_location="cpu", weights_only=True)
        state = payload.get("train_state")
        if state is None or "optimizer_state_dict" not in payload:
            raise ValueError(f"{resume} is not a last.pt written by train()")
        _check_resume(state, payload["config"], asdict(cfg), hparams, data)
        if Path(resume).resolve().parent != ckpt_dir.resolve():
            raise ValueError(
                f"cannot resume: {resume} is not in checkpoint_dir {ckpt_dir}; resume continues "
                "the run in place so ckpt.pt (best-val) and last.pt stay one run's files"
            )
        if state["saved"] and not best_ckpt_path.exists():
            raise ValueError(f"cannot resume: the best checkpoint {best_ckpt_path} is missing")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        start, history = state["next_step"], list(state["history"])
        best_val_loss, saved = state["best_val_loss"], state["saved"]
        initial_val_loss = state["initial_val_loss"]
    elif resume_from is not None:
        ckpt_payload = load_checkpoint(resume_from, model, optimizer, device=device)
        start = int(ckpt_payload.get("step", -1)) + 1
        prev_val = ckpt_payload.get("val_loss")
        if isinstance(prev_val, (int, float)) and math.isfinite(prev_val):
            best_val_loss = float(prev_val)

    # Compile first, then DDP, so DDP's hooks sit on the outer module. The optimizer and
    # checkpoints keep the raw `model`, which shares its parameters.
    train_module: nn.Module = cast(nn.Module, torch.compile(model)) if compile_model else model
    ddp: DDP | None = None
    if distributed:
        ids = None
        if device.type == "cuda":
            ids = [device.index if device.index is not None else torch.cuda.current_device()]
        ddp = DDP(
            train_module,
            device_ids=ids,
            # MTP modules, MoE experts, and QSA indexers (in dense stage) may have unused params.
            # MoE then also syncs every micro-batch: DDP skips the reduction of a parameter unused
            # in the last micro-batch, which would leave its accumulated gradient rank-local.
            find_unused_parameters=bool(
                cfg.mtp_depth or cfg.n_experts or cfg.attn_type in ("qsa", "gdn_qsa")
            ),
            broadcast_buffers=False,  # MoE route_bias is averaged below instead of overwritten
        )
        train_module = ddp
        if resume is None:
            dd.seed_rank_streams()

    end = max_steps if stop_after is None else stop_after
    if profile_trace is not None and end - start < PROFILE_STEPS:
        raise ValueError(f"profile_trace needs at least {PROFILE_STEPS} steps in this call")
    epoch = consumed = 0
    if state is not None:
        epoch, consumed = state["data"]["epoch"], state["data"]["consumed"]
    stream = _BatchStream(train_loader, epoch, consumed)
    if state is not None:
        restore_rng(state["rng"][rank], device)  # after iter(): creating it draws from the RNG
    elif val_loader is not None:
        initial_val_loss = evaluate_loss(
            model, val_loader, device=device, max_batches=eval_batches, bf16=precision == "bf16"
        )

    def save_last(step: int) -> None:
        rng = dd.gather_objects(capture_rng(device))  # collective: every rank takes part
        if rank != 0:
            return
        position = None
        if data is not None:
            position = data | {"epoch": stream.epoch, "consumed": stream.consumed}
        train_state = {
            "version": STATE_VERSION,
            "next_step": step + 1,
            "hparams": hparams,
            "data": position,
            "rng": rng,
            "history": history,
            "best_val_loss": best_val_loss,
            "saved": saved,
            "initial_val_loss": initial_val_loss,
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        }
        val = history[-1]["val_loss"] if history else float("nan")
        save_checkpoint(last_ckpt_path, model, optimizer, step, val, {"train_state": train_state})

    moe = distributed and cfg.n_experts > 0
    local_tokens = warm_tokens = 0
    seq_len = cfg.context_length
    train_seconds = warm_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    prof_ctx: AbstractContextManager[Any] = nullcontext()
    trace_path = Path(profile_trace) if profile_trace is not None and rank == 0 else None
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        prof_ctx = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
            on_trace_ready=lambda p: p.export_chrome_trace(str(trace_path)),
        )

    step_loss: list[float] = []
    step_logit: list[float] = []
    t_seg = time.perf_counter()
    with prof_ctx as prof:
        for step in range(start, end):
            # Update learning rate
            lr_mult = get_lr_multiplier(
                step,
                warmup_steps=warmup_steps,
                total_steps=max_steps,
                min_ratio=min_lr_ratio,
                schedule=lr_schedule,
                decay_frac=decay_frac,
            )
            current_lr = learning_rate * lr_mult
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for micro in range(grad_accum_steps):
                x, y = stream.next()
                x = x.to(device, non_blocking=non_blocking)
                y = y.to(device, non_blocking=non_blocking)
                local_tokens += x.numel()
                seq_len = x.size(1)
                # DDP all-reduces during backward, so only the last micro-batch may sync.
                sync_ctx: AbstractContextManager[Any] = nullcontext()
                if ddp is not None and not cfg.n_experts and micro < grad_accum_steps - 1:
                    sync_ctx = ddp.no_sync()
                with sync_ctx:
                    # bf16 keeps fp32's exponent range, so unlike fp16 it needs no GradScaler.
                    with _autocast(device, precision):
                        logits, micro_loss = train_module(x, targets=y)
                        if micro_loss is None:
                            raise RuntimeError(
                                "Model forward did not return loss when targets were provided"
                            )
                        if z_loss > 0.0:
                            micro_loss = (
                                micro_loss
                                + z_loss * torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
                            )
                    micro_loss = micro_loss / grad_accum_steps
                    scaler.scale(micro_loss).backward()
                loss += micro_loss.detach()

            if grad_clip > 0.0:
                scaler.unscale_(optimizer)  # no-op without fp16
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if track:
                peak = apply_qk_clip(model, cfg.qk_clip)  # the raw model: DDP/compile wrap a copy
                if log_max_logit:
                    step_loss.append(float(loss))
                    step_logit.append(float(peak))
            if moe:  # per-rank expert load moved route_bias differently on each rank
                for name, buf in model.named_buffers():
                    if name.endswith("route_bias"):
                        dd.all_reduce(buf)
            if prof is not None:
                prof.step()

            if compile_model and step == start:  # the first step pays the compile
                _sync(device)
                now = time.perf_counter()
                warm_seconds, warm_tokens, t_seg = now - t_seg, local_tokens, now

            report = step % eval_interval == 0 or step == max_steps - 1
            if report or step == end - 1:
                _sync(device)
                train_seconds += time.perf_counter() - t_seg
                if report:
                    mean_loss = dd.all_reduce(loss.clone())
                    val_loss = (
                        evaluate_loss(
                            model,
                            val_loader,
                            device=device,
                            max_batches=eval_batches,
                            bf16=precision == "bf16",
                        )
                        if val_loader is not None
                        else mean_loss.item()
                    )
                    row = {
                        "step": float(step),
                        "train_loss": float(mean_loss.item()),
                        "val_loss": float(val_loss),
                        "lr": float(current_lr),
                    }
                    if log_max_logit:
                        row["max_logit"] = float(peak)
                    history.append(row)
                    # Selecting on one noisy train batch is meaningless, so only val can pick best.
                    if val_loader is not None and not save_final and val_loss < best_val_loss:
                        best_val_loss = val_loss
                        if rank == 0:
                            save_checkpoint(best_ckpt_path, model, optimizer, step, val_loss)
                        saved = True
                save_last(step)
                t_seg = time.perf_counter()

    if save_final or not saved:
        final_loss = history[-1]["val_loss"] if history else float("nan")
        if not math.isfinite(best_val_loss) or save_final:
            best_val_loss = final_loss
        if rank == 0:
            save_checkpoint(best_ckpt_path, model, optimizer, max(start, end) - 1, final_loss)

    totals = torch.tensor([local_tokens, local_tokens - warm_tokens], dtype=torch.float64)
    seconds = torch.tensor([train_seconds, warm_seconds], dtype=torch.float64)
    if distributed:  # on `device`: nccl only reduces CUDA tensors
        totals = dd.all_reduce(totals.to(device), "sum")
        seconds = dd.all_reduce(seconds.to(device), "max")
    tokens, timed_tokens = int(totals[0].item()), int(totals[1].item())
    train_seconds, warm_seconds = float(seconds[0].item()), float(seconds[1].item())
    tokens_per_second: float | None = None
    if timed_tokens and train_seconds > 0:
        tokens_per_second = timed_tokens / train_seconds
    per_token = flops_per_token(model, seq_len)
    mfu: float | None = None
    if peak_flops is not None and tokens_per_second is not None:
        mfu = tokens_per_second / world * per_token / peak_flops
    dd.barrier()  # rank 0 has finished writing before any rank returns

    for m in attns:  # leave the model as found: only qk_clip keeps the measurement on
        m.track_logits = cfg.qk_clip > 0
        m.max_logit = None

    return {
        "history": history,
        "initial_val_loss": initial_val_loss,
        "final_val_loss": best_val_loss,
        "checkpoint_path": str(best_ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
        "next_step": max(start, end),
        "steps_run": max(0, end - start),
        "dtype": precision,
        "world_size": world,
        "tokens": tokens,
        "timed_tokens": timed_tokens,
        "train_seconds": train_seconds,
        "warmup_seconds": warm_seconds,
        "tokens_per_second": tokens_per_second,
        "cuda_peak_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "flops_per_token": per_token,
        "mfu": mfu,
        "profile_trace": str(trace_path) if trace_path and trace_path.exists() else None,
        "step_loss": step_loss,
        "step_max_logit": step_logit,
    }


__all__ = [
    "NS_FAST",
    "NS_FINAL",
    "PROFILE_STEPS",
    "STATE_VERSION",
    "Muon",
    "MuonAdamW",
    "_atomic_save",
    "apply_qk_clip",
    "capture_rng",
    "configure_optimizers",
    "dense_attentions",
    "evaluate_loss",
    "flops_per_token",
    "get_device",
    "get_lr_multiplier",
    "last_checkpoint_path",
    "load_checkpoint",
    "load_model",
    "newton_schulz",
    "restore_rng",
    "save_checkpoint",
    "train",
    "window_losses",
]
