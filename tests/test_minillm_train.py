import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from minillm.data.bpe import BPETokenizer
from minillm.data.dataset import create_dataloader
from minillm.models.model import LLMConfig, LLMModel, count_parameters
from minillm.posttrain.dpo import PreferenceDataset, PreferenceSample
from minillm.posttrain.sft import SFTDataset, format_prompt
from minillm.train.manifest import build_manifest, file_sha256, write_manifest
from minillm.train.train import capture_rng, load_checkpoint, restore_rng, save_checkpoint, train

CPU = torch.device("cpu")
TINY = LLMConfig(vocab_size=50, context_length=8, d_model=16, num_layers=1, num_heads=2)


def _ids() -> list[int]:
    torch.manual_seed(0)
    return torch.randint(0, 50, (8 * 8 + 1,)).tolist()  # 8 windows


def test_checkpoint_exists_even_when_val_never_improves(tmp_path: Path) -> None:
    ids = _ids()
    loader = create_dataloader(ids, 8, batch_size=2, shuffle=False)
    torch.manual_seed(0)
    model = LLMModel(TINY)
    # lr=0 keeps every val loss equal to the initial one, so nothing "improves"
    res = train(
        model, loader, loader, max_steps=2, eval_interval=1, learning_rate=0.0,
        checkpoint_dir=tmp_path, device=CPU,
    )  # fmt: skip
    assert Path(res["checkpoint_path"]).exists()
    load_checkpoint(res["checkpoint_path"], LLMModel(TINY))


def test_without_val_loader_the_final_model_is_saved(tmp_path: Path) -> None:
    loader = create_dataloader(_ids(), 8, batch_size=2, shuffle=False)
    torch.manual_seed(0)
    model = LLMModel(TINY)
    res = train(model, loader, None, max_steps=3, eval_interval=1, checkpoint_dir=tmp_path,
                device=CPU)  # fmt: skip
    loaded = LLMModel(TINY)
    payload = load_checkpoint(res["checkpoint_path"], loaded)
    assert payload["step"] == 2
    for a, b in zip(model.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(a, b)


def test_grad_accum_matches_the_larger_batch(tmp_path: Path) -> None:
    ids = _ids()
    models = []
    for name, batch, accum in (("accum", 2, 2), ("big", 4, 1)):
        torch.manual_seed(0)
        model = LLMModel(TINY)
        loader = create_dataloader(ids, 8, batch_size=batch, shuffle=False)
        train(model, loader, None, max_steps=1, warmup_steps=1, grad_accum_steps=accum,
              checkpoint_dir=tmp_path / name, device=CPU)  # fmt: skip
        models.append(model)
    for a, b in zip(models[0].parameters(), models[1].parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_fully_masked_examples_are_skipped() -> None:
    tok = BPETokenizer()
    tok.train("Below is an instruction. Write a response. hello world good bad", 280)
    max_length = len(tok.encode(format_prompt("hi"), allow_special=True)) + 8
    long_prompt = "hi " * 100  # the prompt alone overflows max_length: no target survives
    records = [
        {"instruction": "hi", "output": "hello"},
        {"instruction": long_prompt, "output": "hello"},
    ]
    assert len(SFTDataset(records, tok, max_length=max_length)) == 1
    pairs = [
        PreferenceSample("hi", "good", "bad"),
        PreferenceSample(long_prompt, "good", "bad"),
    ]
    assert len(PreferenceDataset(pairs, tok, max_length=max_length)) == 1


DROPOUT = LLMConfig(
    vocab_size=50, context_length=8, d_model=16, num_layers=1, num_heads=2, dropout=0.1
)


def _resumable(
    root: Path,
    *,
    optim: str = "adamw",
    cfg: LLMConfig = DROPOUT,
    ids: list[int] | None = None,
    seed: int = 7,
    init_seed: int = 0,
    **kw: Any,
) -> tuple[dict[str, Any], LLMModel]:
    """One shuffled, dropout-on run: 2 steps per epoch (4 batches), 2 micro-batches per step."""
    ids = ids or _ids()
    torch.manual_seed(init_seed)
    model = LLMModel(cfg)
    loader = create_dataloader(ids, 8, batch_size=2, seed=seed)
    val = create_dataloader(ids[:33], 8, batch_size=2, shuffle=False, drop_last=False)
    args: dict[str, Any] = {
        "max_steps": 6, "warmup_steps": 1, "learning_rate": 1e-2, "eval_interval": 2,
        "grad_accum_steps": 2, "checkpoint_dir": root, "device": CPU, "optim": optim,
    }  # fmt: skip
    return train(model, loader, val, **(args | kw)), model


@pytest.mark.parametrize("optim", ["adamw", "muon"])
@pytest.mark.parametrize("stop", [3, 4])  # mid-epoch, and exactly at an epoch end
def test_resume_gives_the_same_final_weights(tmp_path: Path, optim: str, stop: int) -> None:
    full, full_model = _resumable(tmp_path / "full", optim=optim)
    part, _ = _resumable(tmp_path / "part", optim=optim, stop_after=stop)
    assert part["next_step"] == stop and part["steps_run"] == stop
    resumed, resumed_model = _resumable(
        tmp_path / "part", optim=optim, init_seed=99, resume=part["last_checkpoint_path"]
    )
    assert resumed["steps_run"] == 6 - stop and resumed["next_step"] == 6
    for (name, a), b in zip(
        full_model.state_dict().items(), resumed_model.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b), name
    assert resumed["history"] == full["history"]
    assert resumed["initial_val_loss"] == full["initial_val_loss"]
    assert resumed["final_val_loss"] == full["final_val_loss"]


@pytest.fixture
def stopped(tmp_path: Path) -> dict[str, Any]:
    return _resumable(tmp_path / "run", stop_after=2)[0]


def test_last_checkpoint_loads_with_weights_only_and_keeps_best_contract(
    stopped: dict[str, Any],
) -> None:
    payload = torch.load(stopped["last_checkpoint_path"], weights_only=True)
    state = payload["train_state"]
    assert payload["step"] == 1 and state["next_step"] == 2
    assert state["hparams"]["max_steps"] == 6 and len(state["rng"]) == 1
    assert state["data"]["epoch"] == 0 and state["data"]["consumed"] == 4  # epoch not yet rolled
    load_checkpoint(stopped["last_checkpoint_path"], LLMModel(DROPOUT))
    load_checkpoint(stopped["checkpoint_path"], LLMModel(DROPOUT))  # ckpt.pt still exists
    assert "train_state" not in torch.load(stopped["checkpoint_path"], weights_only=True)


@pytest.mark.parametrize(
    ("changed", "match"),
    [
        ({"max_steps": 8}, "max_steps"),
        ({"warmup_steps": 2}, "warmup_steps"),
        ({"learning_rate": 1e-3}, "learning_rate"),
        ({"grad_accum_steps": 1}, "grad_accum_steps"),
        ({"optim": "muon"}, "optim"),
        ({"dtype": "bf16"}, "dtype"),
        ({"seed": 8}, "seed"),
        ({"cfg": TINY}, "model config"),
    ],
)
def test_resume_rejects_changed_settings(
    tmp_path: Path, stopped: dict[str, Any], changed: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _resumable(tmp_path / "again", resume=stopped["last_checkpoint_path"], **changed)


def test_resume_rejects_same_size_but_different_training_data(
    tmp_path: Path, stopped: dict[str, Any]
) -> None:
    ids = _ids()
    other = [*ids[:-1], (ids[-1] + 1) % 50]  # same length, one token differs
    with pytest.raises(ValueError, match="training data changed"):
        _resumable(tmp_path / "x", ids=other, resume=stopped["last_checkpoint_path"])


def test_resume_rejects_other_world_size_and_foreign_files(
    tmp_path: Path, stopped: dict[str, Any]
) -> None:
    payload = torch.load(stopped["last_checkpoint_path"], weights_only=True)
    payload["train_state"]["hparams"]["world_size"] = 2
    torch.save(payload, tmp_path / "two.pt")
    with pytest.raises(ValueError, match="world_size"):
        _resumable(tmp_path / "a", resume=tmp_path / "two.pt")
    with pytest.raises(ValueError, match=r"not a last\.pt"):
        _resumable(tmp_path / "b", resume=stopped["checkpoint_path"])
    with pytest.raises(FileNotFoundError):
        _resumable(tmp_path / "c", resume=tmp_path / "missing.pt")


def test_resume_needs_a_loader_whose_position_can_be_saved(
    tmp_path: Path, stopped: dict[str, Any]
) -> None:
    unseeded = create_dataloader(_ids(), 8, batch_size=2)  # shuffles from the global RNG
    with pytest.raises(ValueError, match="savable position"):
        train(
            LLMModel(DROPOUT), unseeded, None, max_steps=6, warmup_steps=1, learning_rate=1e-2,
            grad_accum_steps=2, checkpoint_dir=tmp_path, device=CPU,
            resume=stopped["last_checkpoint_path"],
        )  # fmt: skip


@pytest.mark.parametrize(
    "bad",
    [
        {"max_steps": 0},
        {"grad_accum_steps": 0},
        {"stop_after": 0},
        {"stop_after": 4},  # beyond max_steps=3
        {"bf16": True, "dtype": "fp16"},
        {"dtype": "int8"},
        {"peak_flops": 0.0},
        {"profile_trace": "trace.json"},  # 3 steps cannot fill the profiler schedule
    ],
)
def test_invalid_training_arguments_are_rejected(tmp_path: Path, bad: dict[str, Any]) -> None:
    loader = create_dataloader(_ids(), 8, batch_size=2, shuffle=False)
    args: dict[str, Any] = {"max_steps": 3, "checkpoint_dir": tmp_path, "device": CPU} | bad
    with pytest.raises(ValueError):
        train(LLMModel(TINY), loader, None, **args)


def test_rng_state_round_trips_through_a_weights_only_file(tmp_path: Path) -> None:
    def draw() -> list[Any]:
        return [random.random(), np.random.rand(), torch.rand(2).tolist()]

    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    torch.save(capture_rng(CPU), tmp_path / "rng.pt")
    expected = draw()
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    restore_rng(torch.load(tmp_path / "rng.pt", weights_only=True), CPU)
    assert draw() == expected


def test_failed_save_keeps_the_old_checkpoint_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ckpt.pt"
    model = LLMModel(TINY)
    save_checkpoint(path, model, None, 1, 0.5)

    def broken_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        f.write(b"half a checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, model, None, 2, 0.4)
    monkeypatch.undo()
    assert torch.load(path, weights_only=True)["step"] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt.pt"]


def test_result_reports_tokens_throughput_flops_and_a_bounded_profile(tmp_path: Path) -> None:
    loader = create_dataloader(_ids(), 8, batch_size=2, seed=0)
    model = LLMModel(TINY)
    trace = tmp_path / "trace.json"
    res = train(
        model, loader, None, max_steps=6, warmup_steps=1, eval_interval=3, grad_accum_steps=2,
        checkpoint_dir=tmp_path, device=CPU, peak_flops=1e12, profile_trace=trace,
    )  # fmt: skip
    assert res["tokens"] == res["timed_tokens"] == 6 * 2 * 2 * 8
    assert res["world_size"] == 1 and res["dtype"] == "fp32" and res["warmup_seconds"] == 0.0
    assert res["train_seconds"] > 0 and res["tokens_per_second"] > 0
    n = count_parameters(model, active=True) - model.wpe.weight.numel()
    assert res["flops_per_token"] == 6 * n + 12 * TINY.num_layers * TINY.d_model * 8
    assert res["mfu"] == pytest.approx(res["tokens_per_second"] * res["flops_per_token"] / 1e12)
    assert res["cuda_peak_bytes"] is None
    assert res["profile_trace"] == str(trace) and trace.exists()
    plain = train(
        LLMModel(TINY), loader, None, max_steps=2, checkpoint_dir=tmp_path / "p", device=CPU
    )
    assert plain["mfu"] is None and plain["profile_trace"] is None  # no peak given, none invented


def test_bf16_flag_and_dtype_argument_agree(tmp_path: Path) -> None:
    loader = create_dataloader(_ids(), 8, batch_size=2, shuffle=False)
    old = train(LLMModel(TINY), loader, None, max_steps=2, bf16=True, device=CPU,
                checkpoint_dir=tmp_path / "old")  # fmt: skip
    new = train(LLMModel(TINY), loader, None, max_steps=2, dtype="bf16", device=CPU,
                checkpoint_dir=tmp_path / "new")  # fmt: skip
    assert old["dtype"] == new["dtype"] == "bf16"
    assert all(math.isfinite(row["train_loss"]) for row in old["history"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 GradScaler needs CUDA")
def test_fp16_trains_with_a_grad_scaler_and_resumes(tmp_path: Path) -> None:
    dev = torch.device("cuda")
    kw: dict[str, Any] = {"dtype": "fp16", "device": dev, "max_steps": 4, "eval_interval": 1}
    part, _ = _resumable(tmp_path / "r", stop_after=2, **kw)
    assert torch.load(part["last_checkpoint_path"], weights_only=True)["train_state"]["scaler"]
    done, _ = _resumable(tmp_path / "r", resume=part["last_checkpoint_path"], **kw)
    assert done["next_step"] == 4 and all(math.isfinite(r["train_loss"]) for r in done["history"])


def test_manifest_records_hashes_config_and_context(tmp_path: Path) -> None:
    data = tmp_path / "train.bin"
    data.write_bytes(b"abc" * 1000)
    manifest = build_manifest(
        {"lr": 1e-3, "path": tmp_path}, {"train": data}, context={"issue": 60}, seed=3
    )
    assert manifest["data"]["train"]["sha256"] == hashlib.sha256(b"abc" * 1000).hexdigest()
    assert manifest["data"]["train"]["sha256"] == file_sha256(data)
    assert manifest["data"]["train"]["bytes"] == 3000
    assert manifest["config"]["lr"] == 1e-3 and manifest["context"] == {"issue": 60}
    assert manifest["seed"] == 3 and manifest["world_size"] == 1
    assert set(manifest["git"]) == {"commit", "dirty"} and "torch" in manifest["packages"]
    assert {"platform", "python", "gpus"} <= set(manifest["hardware"])
    out = tmp_path / "sub" / "manifest.json"
    write_manifest(out, manifest)
    assert json.loads(out.read_text()) == manifest
    assert [p.name for p in out.parent.iterdir()] == ["manifest.json"]
    with pytest.raises(FileNotFoundError):
        build_manifest({}, {"gone": tmp_path / "nope.bin"})
    cfg_manifest = build_manifest(TINY, {})  # a dataclass config works too
    assert cfg_manifest["config"]["d_model"] == 16


def test_resume_never_reports_a_best_checkpoint_it_does_not_have(
    tmp_path: Path, stopped: dict[str, Any]
) -> None:
    last = stopped["last_checkpoint_path"]
    with pytest.raises(ValueError, match="checkpoint_dir"):  # settings match, directory does not
        _resumable(tmp_path / "other", resume=last)
    assert not (tmp_path / "other" / "ckpt.pt").exists()
    Path(stopped["checkpoint_path"]).unlink()  # saved=True in the state, but the file is gone
    with pytest.raises(ValueError, match=r"ckpt\.pt"):
        _resumable(tmp_path / "run", resume=last)


def test_resume_is_refused_on_mps(tmp_path: Path, stopped: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="mps"):
        _resumable(
            tmp_path / "run", resume=stopped["last_checkpoint_path"], device=torch.device("mps")
        )
