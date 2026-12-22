"""Optimizers and learning-rate schedules: AdamW, Muon (Newton-Schulz), and QK-Clip."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer

from minillm.models.attention import CausalSelfAttention, CompressedSparseAttention
from minillm.train import distributed as dd

# Hybrid Newton-Schulz coefficients (a, b, c): 8 fast steps, then 2 that pin singular values at 1.
# DeepSeek-V4 report section 2.4, eq. 28.
NS_FAST = (3.4445, -4.7750, 2.0315)
NS_FINAL = (2.0, -1.5, 0.5)


def newton_schulz(m: torch.Tensor, fast_steps: int = 8, final_steps: int = 2) -> torch.Tensor:
    """Approximately orthogonalise `m` to U V^T (its SVD with all singular values set to 1).

    Hybrid Newton-Schulz of DeepSeek-V4 report section 2.4: Frobenius-normalise, then iterate
    M <- a M + b (M M^T) M + c (M M^T)^2 M with `NS_FAST` coefficients, then `NS_FINAL` ones.
    Runs on the short side (transposed if tall) so M M^T is the small Gram matrix. On bf16-capable
    CUDA devices, the inner matmuls run in bfloat16 on Tensor Cores (Jordan et al. 2024 / V4).
    """
    orig_dtype = m.dtype
    x: torch.Tensor = m.float()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if x.is_cuda and torch.cuda.is_bf16_supported():
        x = x.to(torch.bfloat16)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.transpose(-2, -1)
    for a, b, c in [NS_FAST] * fast_steps + [NS_FINAL] * final_steps:
        gram = x @ x.transpose(-2, -1)
        x = a * x + (b * gram + c * gram @ gram) @ x
    if tall:
        x = x.transpose(-2, -1)
    return x.to(orig_dtype)


class Muon(Optimizer):
    """Muon (Jordan et al. 2024) as in DeepSeek-V4 report section 2.4, Algorithm 1.

    Per 2-D weight W (n x m): Nesterov momentum, hybrid Newton-Schulz, update scaled by
    sqrt(max(n, m)) * rms so its RMS is `rms` (Liu et al. 2025, Moonlight: lets an AdamW learning
    rate be reused; V4 uses 0.18), then decoupled weight decay: W <- W (1 - lr wd) - lr O.

    A param group with `split_rows = r` orthogonalises each block of r consecutive rows on its
    own and scales by sqrt(max(r, m)): the fused q/k/v matrix then gets one update per head
    (GLM-5 "Muon split"; the fused layout is [q heads, k heads, v heads] with r = head_dim).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 6e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        rms: float = 0.18,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": lr,
                "momentum": momentum,
                "weight_decay": weight_decay,
                "rms": rms,
                "split_rows": 0,
            },
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        for group in self.param_groups:
            lr, mu = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(p))
                buf.mul_(mu).add_(p.grad)
                update = p.grad.add(buf, alpha=mu)
                rows = group.get("split_rows", 0)  # absent in groups of older checkpoints
                if rows:
                    update = newton_schulz(update.view(-1, rows, p.shape[1])).reshape(p.shape)
                    size = max(rows, p.shape[1])
                else:
                    update = newton_schulz(update)
                    size = max(p.shape)
                p.mul_(1.0 - lr * group["weight_decay"])
                p.add_(update, alpha=-lr * group["rms"] * size**0.5)


class MuonAdamW(Optimizer):
    """Muon on its param groups, AdamW on the rest, behind one optimizer.

    The param groups are shared with the two inner optimizers, so a learning-rate schedule that
    writes `param_groups[i]["lr"]` reaches both. The state dict holds one entry per inner one.
    """

    def __init__(self, muon: Muon, adamw: AdamW) -> None:
        self.inner = {"muon": muon, "adamw": adamw}
        super().__init__([g for o in self.inner.values() for g in o.param_groups], {})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        for opt in self.inner.values():
            opt.step()

    def state_dict(self) -> dict[str, Any]:
        return {name: opt.state_dict() for name, opt in self.inner.items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for name, opt in self.inner.items():
            opt.load_state_dict(state_dict[name])
        # loading replaces each inner optimizer's group dicts; re-share them so LR writes land
        self.param_groups = [g for o in self.inner.values() for g in o.param_groups]


def configure_optimizers(
    model: nn.Module,
    weight_decay: float = 0.1,
    learning_rate: float = 6e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    optim: str = "adamw",
) -> Optimizer:
    """Configure AdamW with decoupled weight decay, or Muon + AdamW with `optim="muon"`.

    AdamW applies weight decay to 2D matrix weights (embeddings, linear layers) and excludes 1D
    biases and layer normalizations. With Muon (DeepSeek-V4 report section 2.4) every 2D weight
    outside the embeddings and any parameter named `*head*`, `*router*`, `*hc_*`, `*loop_*` or
    `*ab_proj*` (LM and value heads, MoE gate, mHC / gated residual, loop gates, GDN decay and
    write projection) moves to Muon; the rest stays on AdamW with everything 1D. Muon reuses
    `weight_decay` and `learning_rate`. With `model.config.muon_per_head` the fused q/k/v weight
    `attn.c_attn.weight` forms its own Muon group that orthogonalises every head block separately.
    """
    if optim not in ("adamw", "muon"):
        raise ValueError(f"unknown optimizer {optim!r}: expected 'adamw' or 'muon'")
    cfg: Any = getattr(model, "config", None)  # a bare nn.Module has none
    per_head = bool(getattr(cfg, "muon_per_head", False))
    if per_head and optim != "muon":
        raise ValueError("muon_per_head needs optim='muon'")
    head_dim = cfg.d_model // cfg.num_heads if per_head else 0
    embeddings = {
        id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()
    }
    muon_params: list[torch.nn.Parameter] = []
    split_params: list[torch.nn.Parameter] = []
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        hidden = param.dim() == 2 and id(param) not in embeddings
        keys = ("head", "router", "hc_", "loop_", "ab_proj", "qsa_indexer_", "ngram.")
        hidden = hidden and not any(key in name for key in keys)
        if optim == "muon" and hidden and per_head and name.endswith("attn.c_attn.weight"):
            split_params.append(param)
        elif optim == "muon" and hidden:
            muon_params.append(param)
        elif param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    adamw_params = [*decay_params, *no_decay_params]
    use_fused = bool(adamw_params) and all(
        p.is_cuda and p.is_floating_point() for p in adamw_params
    )
    adamw = AdamW(optim_groups, lr=learning_rate, betas=betas, eps=eps, fused=use_fused)
    if optim == "adamw":
        return adamw
    groups: list[dict[str, Any]] = [{"params": muon_params}] if muon_params else []
    if per_head:
        if not split_params:
            raise ValueError("muon_per_head found no attn.c_attn.weight to split")
        groups.append({"params": split_params, "split_rows": head_dim})
    muon = Muon(groups or muon_params, lr=learning_rate, weight_decay=weight_decay)
    return MuonAdamW(muon, adamw)


def dense_attentions(model: nn.Module) -> list[CausalSelfAttention]:
    """Dense attention modules: the ones that measure (and QK-clip) their attention maximum."""
    return [
        m
        for m in model.modules()
        if isinstance(m, CausalSelfAttention) and not isinstance(m, CompressedSparseAttention)
    ]


@torch.no_grad()
def apply_qk_clip(model: nn.Module, tau: float) -> torch.Tensor:
    """QK-clip (Kimi K2 report section 2.1) from the logits measured since the last call.

    Each dense attention module records, per head, the max of q.k / sqrt(d) over every token pair
    seen in training forwards. The maxima are all-reduced (MAX) across ranks first, so every
    replica clips identically and stays equal. A head with maximum S > tau gets
    gamma = tau / S and its q and k rows of the fused `c_attn` (weight and bias) are scaled by
    sqrt(gamma): its logits become exactly tau. A grouped-query k head serves several q heads and
    takes the smallest gamma of its group (a head may then shrink a little more than needed).
    `tau <= 0` only reads and resets the maxima. Returns the largest measured logit (0 if none).
    """
    attns = [m for m in dense_attentions(model) if m.max_logit is not None]
    if not attns:
        return torch.zeros(())
    peaks = torch.stack([m.max_logit for m in attns if m.max_logit is not None])
    dd.all_reduce(peaks, "max")
    for m, s in zip(attns, peaks, strict=True):
        m.max_logit = None
        if tau <= 0:
            continue
        gamma = tau / s.clamp(min=tau)  # (heads,), 1 where the head is within tau
        k_gamma = gamma.view(m.kv_heads, -1).min(dim=1).values
        scale = torch.cat(
            (
                gamma.sqrt().repeat_interleave(m.head_dim),
                k_gamma.sqrt().repeat_interleave(m.head_dim),
                torch.ones(m.kv_dim, device=s.device),  # v rows are untouched
            )
        )
        m.c_attn.weight.mul_(scale.unsqueeze(1).to(m.c_attn.weight.dtype))
        if m.c_attn.bias is not None:
            m.c_attn.bias.mul_(scale.to(m.c_attn.bias.dtype))
    return peaks.max()


def get_lr_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.1,
    schedule: str = "cosine",
    decay_frac: float = 0.2,
) -> float:
    """Compute learning rate schedule multiplier (`cosine`, `wsd`, or `constant`) with warmup."""
    if schedule not in ("cosine", "wsd", "constant"):
        raise ValueError(f"unknown lr schedule {schedule!r}: expected cosine, wsd, or constant")
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if schedule == "constant":
        return 1.0
    if step >= total_steps:
        return min_ratio
    if schedule == "wsd":
        post = max(1, total_steps - warmup_steps)
        decay_steps = max(1, round(post * decay_frac))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        progress = float(step - decay_start) / float(max(1, total_steps - decay_start))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
