import copy
import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from minillm.models.model import LLMConfig, LLMModel
from minillm.posttrain.grpo import (
    LaggedSampler,
    clip_fraction,
    grpo_step,
    sampler_logps,
    train_grpo,
)
from minillm.posttrain.reason import reasoning_tokenizer

TINY = LLMConfig(vocab_size=258, context_length=64, d_model=32, num_layers=2, num_heads=4)


class Table(nn.Module):
    """A context-free policy: the same trainable logits at every position."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(logits))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.logits.expand(*x.shape, -1), None


def test_behavior_logps_come_from_the_tempered_sampling_distribution() -> None:
    model = Table([math.log(4.0), 0.0])  # T=1: p = (4/5, 1/5); T=0.5: logits / 0.5 -> (16/17, 1/17)
    args = ([[1]], [[0, 1]])
    cold = sampler_logps(model, *args, pad_id=0, temperature=0.5)
    assert cold.flatten().tolist() == pytest.approx([math.log(16 / 17), math.log(1 / 17)], abs=1e-6)
    plain = sampler_logps(model, *args, pad_id=0)
    assert plain.flatten().tolist() == pytest.approx([math.log(4 / 5), math.log(1 / 5)], abs=1e-6)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature > 0"):
            sampler_logps(model, *args, pad_id=0, temperature=bad)


def _step(is_mask: tuple[float, float] | None) -> tuple[Table, dict[str, float]]:
    """One group of two one-token completions; the policy is uniform over 3 tokens, the sampler
    gave token 0 probability 1/12 (ratio 4) and token 1 probability 1/3 (ratio 1)."""
    policy: Any = Table([0.0, 0.0, 0.0])
    behavior = torch.tensor([[math.log(1 / 12)], [math.log(1 / 3)]])
    stats: dict[str, float] = {}
    grpo_step(
        policy,
        copy.deepcopy(policy),
        torch.optim.SGD(policy.parameters(), lr=0.0),  # lr 0: only the gradient is of interest
        [[2], [2]],
        [[0], [1]],
        torch.tensor([[0.0, 1.0]]),  # advantages (-0.5, +0.5): token 0 is a worsening-side ratio 4
        pad_id=2,
        beta=0.0,
        std_norm=False,
        max_len=1,
        is_mask=is_mask,
        stats=stats,
        behavior_logps=behavior,
    )
    return policy, stats


def test_is_mask_drops_the_outside_token_but_keeps_the_denominator() -> None:
    plain, _ = _step(None)
    # Token 0 (ratio 4, A < 0: the PPO min leaves it unclipped) contributes (2/3, -1/3, -1/3),
    # token 1 (ratio 1, A > 0) contributes (1/12, -1/6, 1/12): total (3/4, -1/2, -1/4).
    assert plain.logits.grad is not None
    assert plain.logits.grad.tolist() == pytest.approx([0.75, -0.5, -0.25], abs=1e-6)
    masked, stats = _step((0.5, 2.0))
    # Only token 1 stays. Its loss is -(1/2) * (3 p_1) * 0.5: the 1/2 still counts the dropped
    # row, so the gradient is (1/12, -1/6, 1/12), not the (1/6, -1/3, 1/6) of a mean over survivors.
    assert masked.logits.grad is not None
    assert masked.logits.grad.tolist() == pytest.approx([1 / 12, -1 / 6, 1 / 12], abs=1e-6)
    assert stats["masked"] == pytest.approx(0.5)
    # clip counts the dropped token too: ratio 4 > 1.2 and nothing below 0.8
    assert (stats["clip"], stats["clip_high"], stats["clip_low"]) == (0.5, 0.5, 0.0)
    assert stats["entropy"] == pytest.approx(math.log(3), abs=1e-6)
    assert stats["kl"] == pytest.approx(0.0, abs=1e-6)  # policy == ref, beta only weights it


def test_grpo_step_rejects_an_empty_band_and_a_misaligned_behavior_tensor() -> None:
    policy = Table([0.0, 0.0, 0.0])
    args: Any = (policy, policy, torch.optim.SGD(policy.parameters(), lr=0.0))
    batch = ([[2], [2]], [[0], [1]], torch.tensor([[0.0, 1.0]]), 2)
    with pytest.raises(ValueError, match="is_mask"):
        grpo_step(*args, *batch, is_mask=(1.0, 0.5))
    with pytest.raises(ValueError, match="behavior_logps"):
        grpo_step(*args, *batch, behavior_logps=torch.zeros(2, 3))


def test_every_policy_loss_variant_reports_its_own_clip_fraction() -> None:
    old = torch.zeros(1, 4)
    logps = torch.log(torch.tensor([[0.5, 1.0, 1.1, 1.5]]))
    mask = torch.ones(1, 4, dtype=torch.bool)

    def frac(**kw: Any) -> float:
        return clip_fraction(logps, old, mask, **kw)

    ppo = {"clip_eps": 0.2, "clip_eps_high": 0.4}  # bounds [0.8, 1.4]: 0.5 below, 1.5 above
    assert frac(**ppo) == pytest.approx(0.5)
    assert frac(**ppo, side="low") == pytest.approx(0.25)
    assert frac(**ppo, side="high") == pytest.approx(0.25)
    cispo = {"clip_eps": 1.0, "clip_eps_high": 0.28, "policy_loss": "cispo"}  # [0, 1.28]
    assert frac(**cispo) == pytest.approx(0.25)
    assert frac(**cispo, side="low") == 0.0
    # GSPO tests the sequence ratio exp(mean log r) = 0.825 ** 0.25 = 0.953 for all four tokens
    assert frac(clip_eps=0.1, policy_loss="gspo") == 0.0
    assert frac(clip_eps=0.04, policy_loss="gspo") == 1.0


def test_lagged_sampler_serves_the_state_from_lag_updates_ago_with_bounded_memory() -> None:
    net = LLMModel(TINY)

    def level(m: nn.Module) -> float:
        return next(m.parameters()).mean().item()

    with torch.no_grad():
        next(net.parameters()).fill_(0.0)
    ring = LaggedSampler(net, lag=2)
    model, age = ring.current()
    assert (level(model), age) == (0.0, 0)
    seen = []
    for version in range(1, 6):
        with torch.no_grad():
            next(net.parameters()).fill_(float(version))  # the state after update `version`
        ring.updated()
        model, age = ring.current()
        seen.append((level(model), age, len(ring.states)))
        assert model is ring.behavior and model is not net
        assert not any(p.requires_grad for p in model.parameters())
    # oldest state available first (the start policy), then exactly two updates behind
    assert seen == [(0.0, 1, 2), (0.0, 2, 3), (1.0, 2, 3), (2.0, 2, 3), (3.0, 2, 3)]
    assert LaggedSampler(net, lag=0).current() == (net, 0)
    with pytest.raises(ValueError, match="lag"):
        LaggedSampler(net, lag=-1)


def _run(
    lag: int = 0,
    steps: int = 3,
    flat_steps: tuple[int, ...] = (),
    temperature: float = 1.0,
    **kw: Any,
) -> list[dict[str, float]]:
    """Tiny GPT, lr large enough that one update moves every token probability. The scripted
    reward alternates 0, 1, 0, 1 inside each group of 4 (never all equal), except in `flat_steps`
    where every completion scores 0.5, so that step has no surviving group and no update."""
    torch.manual_seed(0)
    policy = LLMModel(TINY)
    tasks, group, calls = 3, 4, [0]

    def reward(_t: object, _c: str) -> float:
        i, calls[0] = calls[0], calls[0] + 1
        return 0.5 if i // (tasks * group) in flat_steps else float(i % 2)

    out = train_grpo(
        policy,
        copy.deepcopy(policy),
        reasoning_tokenizer(),
        steps=steps,
        tasks_per_step=tasks,
        group_size=group,
        digits=(1, 1),
        max_new_tokens=6,
        temperature=temperature,
        lr=1e-2,
        clip_eps=1e-3,
        reward_fn=reward,
        lag=lag,
        device=torch.device("cpu"),
        **kw,
    )
    history: list[dict[str, float]] = out["history"]
    return history


def test_policy_age_counts_updates_not_loop_iterations() -> None:
    history = _run(lag=2, steps=5, flat_steps=(1,))
    assert history[1]["drop_rate"] == 1.0  # step 1 ran no update
    # step 2 is two iterations after the start but one update after it
    assert [h["lag"] for h in history] == [0.0, 1.0, 1.0, 2.0, 2.0]


def test_a_stale_rollout_clips_and_masks_even_at_mu_1_while_lag_0_does_not() -> None:
    band = (0.99, 1.01)
    fresh = _run(lag=0, is_mask=band)
    assert [h["clip"] for h in fresh] == [0.0] * 3  # ratio is exactly 1 on the first step
    assert [h["masked"] for h in fresh] == [0.0] * 3
    stale = _run(lag=2, is_mask=band)
    assert (stale[0]["clip"], stale[0]["masked"]) == (0.0, 0.0)  # nothing to lag behind yet
    for h in stale[1:]:
        assert h["clip"] > 0.0 and h["masked"] > 0.0
        assert h["clip_high"] + h["clip_low"] == pytest.approx(h["clip"])
    for h in fresh + stale:
        assert 0.0 < h["entropy"] <= math.log(TINY.vocab_size) + 1e-3


def test_masking_with_mu_above_one_acts_even_without_lag() -> None:
    history = _run(lag=0, steps=1, mu=4, is_mask=(0.99, 1.01))
    assert history[0]["masked"] > 0.0  # inner steps 2 to 4 have moved the policy


def test_a_tempered_sampler_makes_the_ratio_differ_from_one_at_lag_0() -> None:
    assert _run(steps=1)[0]["clip"] == 0.0
    # pi / pi_sampler with the sampler at T=0.5: the denominator is not the current policy
    assert _run(steps=1, temperature=0.5)[0]["clip"] > 0.5


@pytest.mark.parametrize("lag", [0, 2])
@pytest.mark.parametrize("temperature", [0.0, -0.5])
def test_nonpositive_temperature_is_rejected_at_any_lag(lag: int, temperature: float) -> None:
    # greedy decoding has no sampling distribution to correct the ratio against
    with pytest.raises(ValueError, match="temperature > 0"):
        _run(steps=1, lag=lag, temperature=temperature)


def test_a_negative_lag_is_rejected() -> None:
    with pytest.raises(ValueError, match="lag"):
        _run(steps=1, lag=-1)
