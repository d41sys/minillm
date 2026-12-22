"""Supervised Fine-Tuning (SFT) with Alpaca-format templates and prompt-token loss masking."""

from __future__ import annotations

import json
import math
import urllib.request
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from minillm.data.bpe import BPETokenizer
from minillm.models.model import LLMModel
from minillm.train.train import configure_optimizers, get_device, get_lr_multiplier

ALPACA_TEMPLATE_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)

ALPACA_TEMPLATE_WITHOUT_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)

ALPACA_DATA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
)


def format_prompt(instruction: str, input_text: str = "") -> str:
    """Format instruction and optional input into standard Alpaca template."""
    if input_text.strip():
        return ALPACA_TEMPLATE_WITH_INPUT.format(
            instruction=instruction.strip(), input=input_text.strip()
        )
    return ALPACA_TEMPLATE_WITHOUT_INPUT.format(instruction=instruction.strip())


def build_sft_example(
    instruction: str,
    response: str,
    tokenizer: BPETokenizer,
    input_text: str = "",
    max_length: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize prompt and response with prompt-token loss masking.

    Returns:
        (input_ids, targets): where targets for all prompt tokens are -100.
    """
    prompt = format_prompt(instruction, input_text)
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response)

    eos_id = tokenizer.eos_token_id
    full_ids = prompt_ids + response_ids + [eos_id]

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]

    # Model input: x = full_ids[:-1]
    # Model target: y = full_ids[1:]
    x = full_ids[:-1]
    y = full_ids[1:]

    # Position i of x predicts y[i] = full_ids[i + 1]. Targets with index
    # < len(prompt_ids) - 1 are prompt tokens, so they are masked with -100;
    # the first unmasked target is the first response token.
    targets = list(y)
    mask_len = min(len(prompt_ids) - 1, len(targets))
    for i in range(mask_len):
        targets[i] = -100

    return torch.tensor(x, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset of instruction-response pairs with prompt masking and padding."""

    def __init__(
        self,
        records: Sequence[dict[str, str]],
        tokenizer: BPETokenizer,
        max_length: int = 256,
    ) -> None:
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []
        for r in records:
            x, y = build_sft_example(
                instruction=r.get("instruction", ""),
                response=r.get("output", ""),
                input_text=r.get("input", ""),
                tokenizer=tokenizer,
                max_length=max_length,
            )
            if (y != -100).any():  # a prompt filling max_length leaves no response to learn from
                self.examples.append((x, y))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[idx]


def sft_collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad batch of varying length examples to the maximum length in the batch."""
    max_len = max(len(x) for x, _ in batch)
    padded_x = []
    padded_y = []

    for x, y in batch:
        pad_len = max_len - len(x)
        if pad_len > 0:
            x_pad = torch.cat([x, torch.full((pad_len,), pad_id, dtype=torch.long)])
            y_pad = torch.cat([y, torch.full((pad_len,), -100, dtype=torch.long)])
        else:
            x_pad = x
            y_pad = y
        padded_x.append(x_pad)
        padded_y.append(y_pad)

    return torch.stack(padded_x), torch.stack(padded_y)


def download_alpaca_data(
    dest_path: str | Path = "data/raw/alpaca_1k.json",
    sample_size: int = 1000,
) -> Path:
    """Download Stanford Alpaca and keep the first `sample_size` rows; raises on failure."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target
    req = urllib.request.Request(ALPACA_DATA_URL, headers={"User-Agent": "minillm"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data[:sample_size], f, indent=2)
    return target


@torch.no_grad()
def evaluate_sft_loss(
    model: nn.Module,
    dataset: SFTDataset,
    batch_size: int = 16,
    device: torch.device | None = None,
    bf16: bool = False,
) -> float:
    """Token-weighted mean cross-entropy over unmasked response tokens."""
    if device is None:
        device = get_device()
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=sft_collate_fn)
    amp: AbstractContextManager[Any] = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
    )
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with amp:
            logits, _ = model(x)
        targets = y.view(-1)
        n_tok = int((targets != -100).sum().item())
        if n_tok == 0:
            continue
        loss = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            targets,
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += n_tok
    model.train()
    return total_loss / total_tokens if total_tokens > 0 else float("nan")


def train_sft(
    model: LLMModel,
    dataset: SFTDataset,
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
    device: torch.device | None = None,
    optim: str = "adamw",
    val_dataset: SFTDataset | None = None,
    weight_decay: float = 0.01,
    grad_accum_steps: int = 1,
    bf16: bool = False,
    lr_schedule: str = "constant",
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.1,
    select_best: bool = False,
    compile_model: bool = False,
) -> dict[str, Any]:
    """Train SFT model on instruction-response dataset."""
    if device is None:
        device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    model.to(device)
    model.train()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=sft_collate_fn)
    optimizer = configure_optimizers(
        model, learning_rate=learning_rate, weight_decay=weight_decay, optim=optim
    )
    run_model: nn.Module = torch.compile(model) if compile_model else model  # type: ignore[assignment]

    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, grad_accum_steps)))
    total_opt_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = 0 if lr_schedule == "constant" else max(1, round(total_opt_steps * warmup_frac))
    opt_step = 0
    non_blocking = device.type == "cuda"

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(epochs):
        total_loss = 0.0
        micro_count = 0
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader):
            is_boundary = (i + 1) % grad_accum_steps == 0 or (i + 1) == len(loader)
            if i % grad_accum_steps == 0:
                lr_mult = get_lr_multiplier(
                    opt_step,
                    warmup_steps=warmup_steps,
                    total_steps=total_opt_steps,
                    min_ratio=min_lr_ratio,
                    schedule=lr_schedule,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = learning_rate * lr_mult

            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)
            amp: AbstractContextManager[Any] = (
                torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                if bf16
                else nullcontext()
            )
            with amp:
                _, loss = run_model(x, targets=y)
            if loss is not None:
                rem = len(loader) - (i // grad_accum_steps) * grad_accum_steps
                denom = min(grad_accum_steps, rem)
                (loss / denom).backward()
                total_loss += float(loss.item())
                micro_count += 1

            if is_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        avg_loss = total_loss / max(1, micro_count)
        rec: dict[str, Any] = {"epoch": epoch + 1, "loss": avg_loss}
        if val_dataset is not None and len(val_dataset) > 0:
            vloss = evaluate_sft_loss(
                run_model, val_dataset, batch_size=max(batch_size, 16), device=device, bf16=bf16
            )
            rec["val_loss"] = vloss
            if select_best and vloss < best_val:
                best_val = vloss
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    out: dict[str, Any] = {
        "history": history,
        "final_loss": history[-1]["loss"] if history else 0.0,
    }
    if val_dataset is not None and len(val_dataset) > 0:
        out["best_val_loss"] = best_val if best_state is not None else history[-1]["val_loss"]
        out["best_epoch"] = best_epoch
    return out
