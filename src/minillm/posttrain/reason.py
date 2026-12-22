"""Verifiable reasoning tasks and the rollout helpers shared by every RL stage.

The tasks are multi-digit addition and subtraction (`a-b` with a >= b, so no negative answers). A
completion has the form `<think>7+5+0=12 4+8+1=13</think><answer>132</answer>`: one step per
column, right to left, with the carry (for `-`: `x-y-borrow=s`, where s may be negative, the digit
is s mod 10 and the next borrow is 1 when s < 0). A program checks the answer, so the reward
needs no learned model. This is "RL with verifiable rewards", the setup behind DeepSeek-R1 and the
synthesized, verifiable tasks of DeepSeek-V4.1's post-training.

Digits are tokenized one byte each (`reasoning_tokenizer`): BPE merges like "12" or "345"
would hide the column structure the model has to learn.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.data.bpe import BPETokenizer
from minillm.eval.stats import pass_all
from minillm.models.model import LLMModel
from minillm.posttrain.sft import SFTDataset

ANSWER_RE = re.compile(r"<answer>(\d+)</answer>")
FORMAT_RE = re.compile(r"<think>[^<]*</think><answer>\d+</answer>")
THINK_RE = re.compile(r"<think>([^<]*)")
OPS = ("+", "-")


@dataclass(frozen=True)
class Task:
    """One problem `a + b` or `a - b` (with a >= b, so the answer is never negative)."""

    a: int
    b: int
    op: str = "+"

    @property
    def prompt(self) -> str:
        return f"{self.a}{self.op}{self.b}="

    @property
    def answer(self) -> str:
        return str(self.a + self.b if self.op == "+" else self.a - self.b)

    def steps(self) -> list[str]:
        """Column-wise steps with carries (borrows), right to left."""
        xs, ys = str(self.a)[::-1], str(self.b)[::-1]
        add = self.op == "+"
        carry, steps = 0, list[str]()
        for i in range(max(len(xs), len(ys))):
            x = int(xs[i]) if i < len(xs) else 0
            y = int(ys[i]) if i < len(ys) else 0
            s = x + y + carry if add else x - y - carry
            steps.append(f"{x}{self.op}{y}{self.op}{carry}={s}")
            carry = s // 10 if add else int(s < 0)
        return steps

    def solution(self) -> str:
        """Reference completion: the column steps, then the answer."""
        return f"<think>{' '.join(self.steps())}</think><answer>{self.answer}</answer>"


def make_task(rng: random.Random, digits: int, op: str = "+") -> Task:
    """Sample a task whose operands both have exactly `digits` digits (0-9 when digits=1)."""
    lo = 0 if digits == 1 else 10 ** (digits - 1)
    hi = 10**digits - 1
    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
    if op == "-" and a < b:
        a, b = b, a
    return Task(a, b, op)


def sample_task(rng: random.Random, digits: int, ops: Sequence[str] = "+") -> Task:
    """`make_task` with the operator drawn uniformly from `ops` (no RNG draw for a single one)."""
    return make_task(rng, digits, ops[0] if len(ops) == 1 else rng.choice(ops))


def equation_corpus(rng: random.Random, n: int, max_digits: int, ops: Sequence[str] = "+") -> str:
    """Pretraining text: bare equations `a+b=c` (or `a-b=c`), one per line, no reasoning traces."""
    lines: list[str] = []
    for _ in range(n):
        t = sample_task(rng, rng.randint(1, max_digits), ops)
        lines.append(f"{t.prompt}{t.answer}")
    return "\n".join(lines) + "\n"


def reasoning_tokenizer() -> BPETokenizer:
    """Byte-level tokenizer with no merges: every digit and symbol is its own token."""
    tok = BPETokenizer()
    tok.initialize()
    return tok


def parse_answer(completion: str) -> str | None:
    """The first `<answer>...</answer>` number in a completion, or None."""
    m = ANSWER_RE.search(completion)
    return m.group(1) if m else None


def accuracy_reward(task: Task, completion: str) -> float:
    """1.0 when the parsed answer equals the true sum, else 0.0."""
    return 1.0 if parse_answer(completion) == task.answer else 0.0


def format_reward(completion: str) -> float:
    """1.0 when the whole completion is exactly one think block followed by one answer."""
    return 1.0 if FORMAT_RE.fullmatch(completion.strip()) else 0.0


def think_tokens(completion: str) -> int:
    """Reasoning tokens: characters after `<think>` up to the next tag (bytewise tokenizer)."""
    m = THINK_RE.search(completion)
    return len(m.group(1)) if m else 0


def effort_prefix(effort: int | None) -> str:
    """Prompt prefix that requests reasoning effort `effort` (`e9:`); empty when None."""
    return "" if effort is None else f"e{effort}:"


@torch.no_grad()
def sample_batch(
    model: LLMModel,
    prompts: list[list[int]],
    n: int,
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0,
) -> list[list[int]]:
    """Sample `n` completions of each prompt in one `generate` call (prompts of one length).

    Row `i * n + j` is completion `j` of prompt `i`. Each is cut after its first EOS (kept).
    """
    device = next(model.parameters()).device
    x = torch.tensor([p for p in prompts for _ in range(n)], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens, temperature=temperature, eos_token_id=eos_id)
    completions: list[list[int]] = []
    for row in out[:, len(prompts[0]) :].tolist():
        completions.append(row[: row.index(eos_id) + 1] if eos_id in row else row)
    return completions


def sample_group(
    model: LLMModel,
    prompt_ids: list[int],
    n: int,
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0,
) -> list[list[int]]:
    """Sample `n` completions of one prompt. Each is cut after its first EOS (kept)."""
    return sample_batch(model, [prompt_ids], n, max_new_tokens, eos_id, temperature)


def build_batch(
    prompts: list[list[int]],
    completions: list[list[int]],
    pad_id: int,
    keeps: list[list[bool]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded `(input_ids, labels)` for prompt+completion pairs.

    `labels[i, t]` is the token predicted at position t; prompt and padding targets are -100,
    so only completion tokens are scored. `keeps[i][j] = False` also drops completion token j
    (a tool observation: it is context, not something the policy wrote).
    """
    rows = [p + c for p, c in zip(prompts, completions, strict=True)]
    width = max(len(r) for r in rows) - 1
    x = torch.full((len(rows), width), pad_id, dtype=torch.long)
    y = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, (row, p) in enumerate(zip(rows, prompts, strict=True)):
        n = len(row) - 1
        x[i, :n] = torch.tensor(row[:-1])
        y[i, :n] = torch.tensor(row[1:])
        y[i, : len(p) - 1] = -100
        for j, keep in enumerate(keeps[i] if keeps else ()):
            if not keep:
                y[i, len(p) - 1 + j] = -100
    return x, y


def per_token_log_probs(
    model: nn.Module, input_ids: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob of every label token, `(B, T)`, and the mask of positions that count."""
    logits, _ = model(input_ids)
    mask = labels != -100
    logps = torch.gather(
        F.log_softmax(logits.float(), dim=-1), 2, labels.clamp(min=0).unsqueeze(2)
    ).squeeze(2)
    return logps * mask, mask


def decode_completion(tok: BPETokenizer, ids: list[int]) -> str:
    """Completion text without the EOS token."""
    return tok.decode([i for i in ids if i != tok.eos_token_id])


def sft_trace_dataset(
    tasks: list[Task],
    tok: BPETokenizer,
    efforts: tuple[int, ...] = (),
    nothink_frac: float = 0.0,
    seed: int = 0,
) -> SFTDataset:
    """Cold-start SFT data (DeepSeek-R1 style): raw prompt, reference trace + EOS, prompt masked.

    With `efforts`, each prompt gets a random effort prefix. A `nothink_frac` share of traces
    is the non-think form `<think></think><answer>N</answer>`, drawn independently of the effort
    so that RL has to learn which effort should think.
    """
    rng = random.Random(seed)
    ds = SFTDataset([], tok)
    for t in tasks:
        prefix = effort_prefix(rng.choice(efforts)) if efforts else ""
        nothink = nothink_frac > 0 and rng.random() < nothink_frac
        solution = f"<think></think><answer>{t.answer}</answer>" if nothink else t.solution()
        x, y = build_batch(
            [tok.encode(prefix + t.prompt)], [[*tok.encode(solution), tok.eos_token_id]], pad_id=0
        )
        ds.examples.append((x[0], y[0]))
    return ds


@torch.no_grad()
def evaluate_reasoning(
    model: LLMModel,
    tok: BPETokenizer,
    n_per_digit: int = 50,
    seed: int = 0,
    max_new_tokens: int = 100,
    effort: int | None = None,
    ops: Sequence[str] = "+",
) -> dict[str, Any]:
    """Greedy accuracy, format rate and mean completion tokens (EOS included) on fixed tasks.

    `n_per_digit` tasks for each digit count 1-5, drawn from `Random(seed)` with the operator
    drawn from `ops`, so every model is scored on the same tasks. With `effort`, every prompt
    carries its prefix. Returns the overall means plus `per_digit[d]` and `per_op[op]` (accuracy
    over all digit counts); `think_tokens` counts only reasoning tokens.
    """
    rng = random.Random(seed)
    device = next(model.parameters()).device
    eos = tok.eos_token_id
    per_digit: dict[int, dict[str, float]] = {}
    by_op: dict[str, list[float]] = {op: [] for op in ops}
    for d in range(1, 6):
        tasks = [sample_task(rng, d, ops) for _ in range(n_per_digit)]
        # Both operands have d digits, so every prompt of this group has the same length.
        prefix = effort_prefix(effort)
        x = torch.tensor(
            [tok.encode(prefix + t.prompt) for t in tasks], dtype=torch.long, device=device
        )
        out = model.generate(x, max_new_tokens, temperature=0.0, eos_token_id=eos)
        rows = [r[: r.index(eos) + 1] if eos in r else r for r in out[:, x.size(1) :].tolist()]
        texts = [decode_completion(tok, r) for r in rows]
        correct = [accuracy_reward(t, s) for t, s in zip(tasks, texts, strict=True)]
        for t, c in zip(tasks, correct, strict=True):
            by_op[t.op].append(c)
        per_digit[d] = {
            "accuracy": sum(correct) / n_per_digit,
            "format": sum(format_reward(s) for s in texts) / n_per_digit,
            "mean_tokens": sum(len(r) for r in rows) / n_per_digit,
            "think_tokens": sum(think_tokens(s) for s in texts) / n_per_digit,
        }
    overall = {k: sum(v[k] for v in per_digit.values()) / len(per_digit) for k in per_digit[1]}
    per_op = {op: sum(v) / max(1, len(v)) for op, v in by_op.items()}
    return {**overall, "per_digit": per_digit, "per_op": per_op}


@torch.no_grad()
def evaluate_reliability(
    model: LLMModel,
    tok: BPETokenizer,
    n_per_digit: int,
    k: int,
    seed: int = 0,
    max_new_tokens: int = 100,
    ops: Sequence[str] = "+",
    max_digits: int = 3,
) -> dict[int, dict[str, float | int]]:
    """pass@k and pass^k per digit count 1..`max_digits` from the same `k` samples per task.

    Each of `n_per_digit` fixed tasks (the same as `evaluate_reasoning` with the same seed) gets
    `k` completions at temperature 1. With `c` correct, the task counts for `pass_at_k` when
    c >= 1 (any sample right) and for `pass_all_k` as `pass_all(k, c, k)`, i.e. 1 when c == k
    (every sample right, the reliability measure), else 0. Both are means over tasks, plus the
    task count `n` and `k`. Tasks are sampled 20 at a time, so memory stays small on a shared GPU.
    """
    if n_per_digit < 1 or k < 1:
        raise ValueError(f"need n_per_digit >= 1 and k >= 1, got {n_per_digit} and {k}")
    rng = random.Random(seed)
    eos = tok.eos_token_id
    out: dict[int, dict[str, float | int]] = {}
    for d in range(1, max_digits + 1):
        tasks = [sample_task(rng, d, ops) for _ in range(n_per_digit)]
        any_hits = 0
        all_hits = 0.0
        for lo in range(0, n_per_digit, 20):
            chunk = tasks[lo : lo + 20]
            ids = [tok.encode(t.prompt) for t in chunk]
            rows = sample_batch(model, ids, k, max_new_tokens, eos)
            for i, t in enumerate(chunk):
                c = sum(
                    accuracy_reward(t, decode_completion(tok, r)) == 1.0
                    for r in rows[i * k : (i + 1) * k]
                )
                any_hits += c >= 1
                all_hits += pass_all(k, c, k)
        out[d] = {
            "pass_at_k": any_hits / n_per_digit,
            "pass_all_k": all_hits / n_per_digit,
            "n": n_per_digit,
            "k": k,
        }
    return out


def evaluate_pass_at_k(
    model: LLMModel,
    tok: BPETokenizer,
    n_per_digit: int,
    k: int,
    seed: int = 0,
    max_new_tokens: int = 100,
    ops: Sequence[str] = "+",
    max_digits: int = 3,
) -> dict[int, float]:
    """pass@k per digit count 1..`max_digits`: share of fixed tasks with a correct answer among
    `k` samples at temperature 1 (see `evaluate_reliability`, which also reports pass^k)."""
    rel = evaluate_reliability(model, tok, n_per_digit, k, seed, max_new_tokens, ops, max_digits)
    return {d: float(v["pass_at_k"]) for d, v in rel.items()}
