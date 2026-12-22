import json
from pathlib import Path
from typing import Any

import pytest

from minillm.cli import app as cli
from minillm.models.model import LLMConfig, LLMModel
from minillm.posttrain.coding import UnsupportedSandbox
from minillm.posttrain.reason import reasoning_tokenizer
from minillm.train.train import load_model, save_checkpoint

TOK = reasoning_tokenizer()
TINY = LLMConfig(
    vocab_size=TOK.vocab_size, context_length=160, d_model=32, num_layers=2, num_heads=4
)


def _checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "base.pt"
    save_checkpoint(path, LLMModel(TINY), None, 0, 0.0)
    return path


def _grpo_argv(base: Path, out: Path, *extra: str) -> list[str]:
    return [
        "grpo", "--base", str(base), "--out", str(out), "--steps", "2", "--tasks", "2",
        "--group", "2", "--max-new-tokens", "6", "--min-digits", "1", "--max-digits", "1",
        "--eval-n", "1", "--log-every", "1", *extra,
    ]  # fmt: skip


def test_grpo_off_policy_flags_reach_train_grpo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}
    real = cli.train_grpo

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "train_grpo", spy)
    out = tmp_path / "out" / "ckpt.pt"
    argv = _grpo_argv(
        _checkpoint(tmp_path), out, "--lag", "1", "--is-mask-low", "0.5", "--is-mask-high", "2"
    )
    cli.main(argv)
    assert seen["lag"] == 1 and seen["is_mask"] == (0.5, 2.0)
    history = json.loads((out.parent / "history.json").read_text())
    assert len(history) == 2 and all("masked" in h and "lag" in h for h in history)
    assert out.is_file()


def test_grpo_defaults_stay_on_policy_and_a_half_band_is_rejected(tmp_path: Path) -> None:
    args = cli.build_parser().parse_args(["grpo"])
    assert args.lag == 0 and cli.is_mask_band(args) is None
    base = _checkpoint(tmp_path)
    for flag in ("--is-mask-low", "--is-mask-high"):
        args = cli.build_parser().parse_args(_grpo_argv(base, tmp_path / "o.pt", flag, "1"))
        with pytest.raises(SystemExit, match="go together"):
            cli.is_mask_band(args)
    chain = ["--chain", "think", "--lag", "1"]
    args = cli.build_parser().parse_args(_grpo_argv(base, tmp_path / "o.pt", *chain))
    with pytest.raises(SystemExit, match="do not apply"):
        cli.cmd_grpo(args)


def test_grpo_help_says_the_default_mu_makes_the_ratio_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["grpo", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "importance ratio is exactly 1" in text and "--is-mask-low" in text


def test_coding_sft_command_trains_and_saves_a_loadable_checkpoint(tmp_path: Path) -> None:
    out = tmp_path / "coding" / "ckpt.pt"
    cli.main(
        ["coding-sft", "--base", str(_checkpoint(tmp_path)), "--n", "6", "--epochs", "1",
         "--batch-size", "3", "--out", str(out)]
    )  # fmt: skip
    assert load_model(out).config.context_length == TINY.context_length


@pytest.mark.parametrize("command", ["coding-grpo", "coding-eval"])
def test_coding_commands_stop_before_any_work_without_a_sandbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    def unsupported() -> str:
        raise UnsupportedSandbox("no bwrap here")

    monkeypatch.setattr(cli, "check_sandbox", unsupported)
    flag = "--base" if command == "coding-grpo" else "--checkpoint"
    with pytest.raises(SystemExit, match="coding sandbox unavailable: no bwrap here"):
        cli.main([command, flag, str(tmp_path / "missing.pt")])


def test_coding_grpo_flags_are_parsed() -> None:
    args = cli.build_parser().parse_args(
        ["coding-grpo", "--reward-mode", "proxy_guard", "--mu", "2", "--workers", "2"]
    )
    assert args.reward_mode == "proxy_guard" and args.mu == 2 and args.workers == 2
    assert args.max_new_tokens == 48 and args.lr == 1e-4
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["coding-grpo", "--reward-mode", "bogus"])


def test_experiment_subcommands_are_the_loops_own_commands(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    root = str(tmp_path)
    cases = {
        "calibrate": ["--root", root],
        "run": ["--root", root, "--arm", "random"],
        "report": ["--root", root],
        "finalize": ["--root", root, "--test", "test.jsonl"],
    }
    for name, rest in cases.items():
        args = cli.build_parser().parse_args(["experiment", name, *rest])
        assert args.action == name and args.func.__name__ == "cmd_experiment"
    # the agent arm needs a proposer: the loop's own error and exit code 2 come through the CLI
    with pytest.raises(SystemExit) as info:
        cli.main(["experiment", "run", "--root", root, "--arm", "agent"])
    assert info.value.code == 2 and "needs --proposer" in capsys.readouterr().err
