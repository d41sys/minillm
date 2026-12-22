import re
from typing import Any

import pytest
import torch

from minillm.models.model import LLMConfig, LLMModel
from minillm.posttrain import reason
from minillm.posttrain.opd import train_opd
from minillm.posttrain.reason import evaluate_pass_at_k, evaluate_reliability, reasoning_tokenizer

CFG = LLMConfig(vocab_size=258, context_length=64, d_model=32, num_layers=2, num_heads=4)


def _model(seed: int) -> LLMModel:
    torch.manual_seed(seed)
    return LLMModel(CFG).eval()


def _run(patience: int) -> dict[str, Any]:
    return train_opd(
        _model(2),
        _model(3),
        steps=4,
        batch_size=2,
        digits=1,
        max_new_tokens=8,
        eval_every=1,
        eval_tasks=4,
        device=torch.device("cpu"),
        patience=patience,
    )


def test_patience_stops_when_greedy_accuracy_never_improves() -> None:
    # A random model never answers correctly: accuracy is 0 at step 0 and 1, so one stale eval.
    res = _run(patience=1)
    assert res["steps_done"] == 1 and len(res["history"]) == 2


def test_no_patience_runs_every_step() -> None:
    res = _run(patience=0)
    assert res["steps_done"] == 4 and len(res["history"]) == 5


def test_pass_at_k_shape_and_range() -> None:
    p = evaluate_pass_at_k(_model(0), reasoning_tokenizer(), 3, 2, max_new_tokens=8, ops="+-")
    assert sorted(p) == [1, 2, 3] and all(0.0 <= v <= 1.0 for v in p.values())


def _stub_sampler(monkeypatch: pytest.MonkeyPatch, calls: list[int]) -> None:
    """Prompt i of a call gets i % (n + 1) correct completions out of n, then wrong ones."""
    tok = reasoning_tokenizer()

    def stub(
        model: Any,
        prompts: list[list[int]],
        n: int,
        max_new_tokens: int,
        eos_id: int,
        temperature: float = 1.0,
    ) -> list[list[int]]:
        calls.append(len(prompts))
        rows: list[list[int]] = []
        for i, prompt in enumerate(prompts):
            m = re.fullmatch(r"(\d+)([+-])(\d+)=", tok.decode(prompt))
            assert m is not None
            a, op, b = int(m[1]), m[2], int(m[3])
            right = str(a + b if op == "+" else a - b)
            for j in range(n):
                answer = right if j < i % (n + 1) else "wrong"
                rows.append([*tok.encode(f"<answer>{answer}</answer>"), eos_id])
        return rows

    monkeypatch.setattr(reason, "sample_batch", stub)


def test_reliability_separates_any_from_all_with_one_sampling_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    _stub_sampler(monkeypatch, calls)
    # 4 tasks per digit with 0, 1, 2 and 3 of k=3 samples correct: any 3/4, all 1/4
    out = evaluate_reliability(_model(0), reasoning_tokenizer(), 4, 3, ops="+-", max_digits=2)
    expected = {"pass_at_k": 0.75, "pass_all_k": 0.25, "n": 4, "k": 3}
    assert out == {1: expected, 2: expected}
    assert calls == [4, 4]  # one batched sampling call per digit count, nothing sampled twice
    # the old contract: pass@k per digit, from the same code path
    calls.clear()
    old = evaluate_pass_at_k(_model(0), reasoning_tokenizer(), 4, 3, ops="+-", max_digits=2)
    assert old == {1: 0.75, 2: 0.75} and calls == [4, 4]


def test_reliability_scores_tasks_across_sampling_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    _stub_sampler(monkeypatch, calls)
    # chunks of 20 and 5 tasks: correct counts 0,1,2,3 repeating in each chunk
    out = evaluate_reliability(_model(0), reasoning_tokenizer(), 25, 3, max_digits=1)
    assert calls == [20, 5]
    assert out[1]["pass_at_k"] == pytest.approx(18 / 25)
    assert out[1]["pass_all_k"] == pytest.approx(6 / 25)


def test_reliability_rejects_empty_task_set_or_k() -> None:
    with pytest.raises(ValueError):
        evaluate_reliability(_model(0), reasoning_tokenizer(), 0, 2)
    with pytest.raises(ValueError):
        evaluate_reliability(_model(0), reasoning_tokenizer(), 3, 0)
