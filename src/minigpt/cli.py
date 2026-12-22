"""minigpt CLI: tokenizer, pretraining, classifier fine-tune, SFT, DPO, CAI, eval, generation, RL.

Pipeline: `pretrain` writes runs/pretrain/ckpt.pt; `finetune-cls` and `sft` start from it;
`dpo` starts from runs/sft/ckpt.pt; `opd` distils runs/grpo/ckpt.pt into a smaller student;
`reward-model` then `ppo` run RLHF from runs/reason_sft/ckpt.pt; `eval` reports on whatever
checkpoints exist.
`cai-data` / `cai-train` (sl, then rl) turn runs/sft into runs/cai_sl and runs/cai_rl.
Reasoning track (addition with chain of thought): `reason-pretrain` -> `reason-sft` ->
`grpo` or `hack-demo`; `reason-eval` scores any of those checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from minigpt import distributed, experiment
from minigpt.bpe import BPETokenizer
from minigpt.cai import (
    JudgeError,
    OllamaChat,
    adherence_report,
    label_pairs,
    load_principles,
    revise_rows,
    sample_responses,
    split_prompts,
)
from minigpt.coding import (
    REWARD_MODES,
    UnsupportedSandbox,
    check_sandbox,
    evaluate_coding,
    format_coding,
    train_coding_grpo,
    train_coding_sft,
)
from minigpt.data import (
    MixedLoader,
    RandomWindowLoader,
    create_dataloader,
    hf_rows,
    split_val_test,
    tokenize_cached,
)
from minigpt.dpo import (
    PreferenceDataset,
    PreferenceSample,
    generate_preference_pairs,
    train_dpo,
)
from minigpt.evaluate import (
    BENCHMARKS,
    EvalReport,
    Judge,
    MockJudge,
    OllamaJudge,
    compare_benchmarks,
    compute_perplexity,
    exact_match,
    holm_adjust,
    likelihood_ranking,
    load_benchmark,
    paired_bootstrap_test,
    score_multiple_choice,
    token_f1,
    wilson_interval,
)
from minigpt.finetune_cls import (
    GPTForClassification,
    SpamTextDataset,
    download_sms_spam,
    evaluate_classifier,
    freeze_for_finetuning,
    load_and_balance_dataset,
    split_data,
    train_classifier,
)
from minigpt.grpo import (
    RewardFn,
    Samples,
    default_reward,
    estimate_budgets,
    make_shaper,
    train_grpo,
)
from minigpt.guard import build_evals, format_runs, run_seed, train_policy
from minigpt.hygiene import CleanConfig, HygieneError, clean_jsonl, format_summary
from minigpt.inference import generate_speculative
from minigpt.leaderboard import append_record, git_commit, score_text
from minigpt.lora import apply_lora, merge_lora
from minigpt.manifest import build_manifest, file_sha256, write_manifest
from minigpt.merge import task_arithmetic
from minigpt.model import (
    CONTINUE_FIELDS,
    GPTConfig,
    GPTModel,
    MoEFeedForward,
    count_parameters,
    load_continued,
)
from minigpt.monitor import lenient_reward, rollout_monitor, summarize_hack
from minigpt.opd import train_opd
from minigpt.pipelines import (
    LAB_GROUPS,
    LAB_MATRIX,
    adapt_qsa_sparse,
    apply_ticks,
    build_config,
    distill_qsa_indexer,
    format_matrix,
    get_preset,
    list_presets,
    posttrain_commands,
    run_pipeline,
    upgrade_to_qsa,
)
from minigpt.pretrain_compare import compare, format_report, load_records
from minigpt.prm import (
    best_of_n,
    build_example,
    cached_samples,
    draw_eval_tasks,
    prm_shaped_reward,
    score_samples,
    train_verifier,
)
from minigpt.qwen4 import qwen4_config, run_qwen4_pipeline
from minigpt.reason import (
    OPS,
    Task,
    accuracy_reward,
    equation_corpus,
    evaluate_reasoning,
    evaluate_reliability,
    make_task,
    reasoning_tokenizer,
    sample_task,
    sft_trace_dataset,
)
from minigpt.rft import preference_pairs, rft_dataset, rm_scores, sample_by_op, sample_tasks
from minigpt.rlhf import (
    label_ranked_pairs,
    load_reward_model,
    new_reward_model,
    overopt_summary,
    save_reward_model,
    train_ppo,
    train_reward_model,
)
from minigpt.sft import (
    SFTDataset,
    download_alpaca_data,
    format_prompt,
    sft_collate_fn,
    train_sft,
)
from minigpt.tools import (
    chain_reward,
    chain_trace_dataset,
    draw_task,
    evaluate_chain,
    format_chain,
    held_out,
    train_chain_grpo,
)
from minigpt.train import (
    get_device,
    load_checkpoint,
    load_model,
    save_checkpoint,
    train,
    window_losses,
)

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINY_STORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
)
TINY_STORIES_BYTES = 50_000_000  # first 50 MB of the 1.9 GB train file, ~21M tokens
CHATMIX_TINYSTORIES_BYTES = 300_000_000
CHATMIX_FINEWEB_DOCS = 60_000  # ~4.5 kB each
DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/"
    "databricks-dolly-15k.jsonl"
)
RAW_DIR = Path("data/raw")
TOKENIZER_PATH = Path("runs/tokenizer.json")
PRETRAIN_CKPT = Path("runs/pretrain/ckpt.pt")
SFT_CKPT = Path("runs/sft/ckpt.pt")
DPO_CKPT = Path("runs/dpo/ckpt.pt")
CODING_SFT_CKPT = Path("runs/coding_sft/ckpt.pt")
CODING_GRPO_CKPT = Path("runs/coding_grpo/ckpt.pt")
REASON_PRETRAIN_CKPT = Path("runs/reason_pretrain/ckpt.pt")
REASON_SFT_CKPT = Path("runs/reason_sft/ckpt.pt")
GRPO_CKPT = Path("runs/grpo/ckpt.pt")
HACK_CKPT = Path("runs/hack_demo/ckpt.pt")
OPD_CKPT = Path("runs/opd/ckpt.pt")
OPD_OFF_POLICY_CKPT = Path("runs/opd/off_policy/ckpt.pt")
CAI_DIR = Path("runs/cai")
CAI_SL_CKPT = Path("runs/cai_sl/ckpt.pt")
CAI_RL_CKPT = Path("runs/cai_rl/ckpt.pt")
RM_CKPT = Path("runs/rm/ckpt.pt")
PPO_CKPT = Path("runs/ppo/ckpt.pt")
SFT_HELDOUT = 100  # last N Alpaca rows are never trained on
CAI_HELDOUT = 20  # last N CAI prompts are never trained on


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def download_tinyshakespeare(raw_dir: Path = RAW_DIR) -> Path:
    """Download tiny-Shakespeare (~1.1 MB); raises on network failure."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "tinyshakespeare.txt"
    if not path.exists():
        req = urllib.request.Request(TINY_SHAKESPEARE_URL, headers={"User-Agent": "minigpt"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
    return path


def download_tinystories(raw_dir: Path = RAW_DIR, max_bytes: int = TINY_STORIES_BYTES) -> Path:
    """Download the first `max_bytes` of the TinyStories train file, cut after the last whole
    story; raises on network failure."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "tinystories.txt"
    if not path.exists():
        req = urllib.request.Request(TINY_STORIES_URL, headers={"User-Agent": "minigpt"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            text = resp.read(max_bytes).decode("utf-8", errors="ignore")
        eot = "<|endoftext|>"
        text = text[: text.rindex(eot) + len(eot)]
        tmp = path.with_suffix(".part")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return path


def load_tokenizer() -> BPETokenizer:
    if not TOKENIZER_PATH.exists():
        sys.exit(f"{TOKENIZER_PATH} not found: run `minigpt train-tokenizer` first")
    return BPETokenizer.load(TOKENIZER_PATH)


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        sys.exit(f"{path} not found: run `minigpt {hint}` first")
    return path


def shakespeare_splits(tokenizer: BPETokenizer) -> tuple[list[int], list[int]]:
    ids = tokenizer.encode(download_tinyshakespeare().read_text(encoding="utf-8"))
    n = int(len(ids) * 0.9)
    return ids[:n], ids[n:]


def tinystories_splits(tokenizer: BPETokenizer) -> tuple[Any, list[int]]:
    """Same 90/10 cut as tiny-Shakespeare; `<|endoftext|>` between stories is one token."""
    path = download_tinystories()
    if path.stat().st_size > 1_000_000:
        ids_arr = tokenize_cached(
            tokenizer, path, path.with_suffix(f".v{tokenizer.vocab_size}.npy")
        )
        n = int(len(ids_arr) * 0.9)
        return torch.from_numpy(ids_arr[:n].astype(np.int32)), ids_arr[n:].tolist()
    ids = tokenizer.encode(path.read_text(encoding="utf-8"), allow_special=True)
    n = int(len(ids) * 0.9)
    return ids[:n], ids[n:]


def chatmix_splits(tokenizer: BPETokenizer) -> tuple[torch.Tensor, list[int]]:
    """90/10 cut of the cached chatmix tokens; training tokens stay compact int32 (~10^8 ints)."""
    ids = tokenize_cached(
        tokenizer, RAW_DIR / "chatmix.txt", RAW_DIR / f"chatmix.v{tokenizer.vocab_size}.npy"
    )
    n = int(len(ids) * 0.9)
    return torch.from_numpy(ids[:n].astype(np.int32)), ids[n:].tolist()


CORPUS_NAMES = ("tinyshakespeare", "tinystories", "chatmix")


def corpus_splits(name: str, tokenizer: BPETokenizer) -> tuple[Any, list[int]]:
    if name == "chatmix":
        return chatmix_splits(tokenizer)
    return (tinystories_splits if name == "tinystories" else shakespeare_splits)(tokenizer)


def load_alpaca() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = json.loads(
        download_alpaca_data(RAW_DIR / "alpaca_1k.json").read_text("utf-8")
    )
    return rows


def download_dolly(path: Path) -> Path:
    """Dolly-15k (CC BY-SA 3.0) as Alpaca-style rows: instruction, input = context, output."""
    if not path.exists():
        req = urllib.request.Request(DOLLY_URL, headers={"User-Agent": "minigpt"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            lines = resp.read().decode("utf-8").splitlines()
        rows = [
            {"instruction": d["instruction"], "input": d["context"], "output": d["response"]}
            for d in map(json.loads, lines)
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def load_sft_rows(dataset: str) -> list[dict[str, str]]:
    if dataset == "dolly":
        rows: list[dict[str, str]] = json.loads(
            download_dolly(RAW_DIR / "dolly_15k.json").read_text("utf-8")
        )
        return rows
    return load_alpaca()


def download_chatmix(raw_dir: Path, tinystories_bytes: int, fineweb_docs: int) -> Path:
    """A TinyStories prefix plus FineWeb-edu (sample-10BT) rows as one shuffled stream of
    `<|endoftext|>`-ended documents, so the 90/10 cut holds both; raises on network failure."""
    path = raw_dir / "chatmix.txt"
    if not path.exists():
        eot = "<|endoftext|>"
        stories = download_tinystories(raw_dir / "chatmix_parts", tinystories_bytes)
        docs = stories.read_text(encoding="utf-8").split(eot)[:-1]
        for row in hf_rows("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", fineweb_docs):
            docs.append(row["text"].replace(eot, ""))
        stories.unlink()  # kept until here so a failed fetch does not repeat the 400 MB download
        stories.parent.rmdir()
        docs = [d.strip() for d in docs if d.strip()]
        random.Random(0).shuffle(docs)
        tmp = path.with_suffix(".part")
        tmp.write_text(eot.join(docs) + eot, encoding="utf-8")
        tmp.replace(path)
    return path


def cmd_data(args: argparse.Namespace) -> None:
    raw = Path(args.dir)
    if args.dataset == "spam":
        print(f"SMS Spam ready at {download_sms_spam(raw)}")
    elif args.dataset == "tinyshakespeare":
        print(f"tiny-Shakespeare ready at {download_tinyshakespeare(raw)}")
    elif args.dataset == "tinystories":
        print(f"TinyStories slice ready at {download_tinystories(raw)}")
    elif args.dataset == "dolly":
        print(f"Dolly-15k ready at {download_dolly(raw / 'dolly_15k.json')}")
    elif args.dataset == "chatmix":
        path = download_chatmix(raw, args.tinystories_bytes, args.fineweb_docs)
        print(f"TinyStories + FineWeb-edu mix ready at {path}")
    else:
        print(f"Alpaca 1k ready at {download_alpaca_data(raw / 'alpaca_1k.json')}")


def cmd_train_tokenizer(args: argparse.Namespace) -> None:
    corpus = Path(args.corpus) if args.corpus else download_tinyshakespeare()
    text = corpus.read_text(encoding="utf-8", errors="replace")
    # Pure-Python BPE training is O(merges x text): train on a prefix of a large corpus. The
    # document separator is dropped so "endoftext" does not become merges.
    text = text[: args.sample_chars or None].replace("<|endoftext|>", "\n\n")
    tok = BPETokenizer()
    tok.train(text, target_vocab_size=args.vocab_size)
    tok.save(args.out)
    ids = tok.encode(text[:100_000])
    print(
        f"vocab={tok.vocab_size} merges={len(tok.merges)} "
        f"compression={len(text[:100_000].encode()) / len(ids):.2f} bytes/token -> {args.out}"
    )


def half_losses(
    model: GPTModel,
    halves: dict[str, Any],
    batch_size: int,
    device: torch.device,
    bf16: bool = False,
    max_batches: dict[str, int | None] | None = None,
) -> dict[str, list[float]]:
    """Per-window loss of every non-overlapping window of each token half (dropout off)."""
    model.to(device)
    limits = max_batches or {}
    return {
        name: window_losses(
            model,
            create_dataloader(
                ids, model.config.context_length, batch_size, shuffle=False, drop_last=False
            ),
            device,
            max_batches=limits.get(name),
            bf16=bf16,
        )
        for name, ids in halves.items()
    }


def format_half_losses(losses: dict[str, list[float]]) -> str:
    parts = [
        f"{name} loss={np.mean(v):.4f} ppl={np.exp(np.mean(v)):.2f} (n={len(v)} windows)"
        for name, v in losses.items()
    ]
    return "  ".join(parts)


# GPTConfig fields exposed as `--kebab-case` flags (modern + DeepSeek-V4 options, off by default).
ARCH_FIELDS = (
    "norm",
    "mlp_type",
    "num_kv_heads",
    "logit_cap",
    "rope_theta",
    "n_experts",
    "n_shared_experts",
    "moe_top_k",
    "mtp_depth",
    "mtp_weight",
    "hc_streams",
    "attn_type",
    "csa_block",
    "csa_topk",
    "csa_window",
    "moe_bias_rate",
    "moe_balance_alpha",
    "qk_norm",
    "value_residual",
    "x0_residual",
    "value_embeddings",
    "residual_scalars",
    "logit_softcap",
    "muon_per_head",
    "qk_clip",
    "causal",
    "loop_count",
    "loop_start",
    "loop_end",
    "weight_quant",
    "activation_bits",
    "residual_type",
    "ngram_buckets",
    "ngram_layer",
    "ngram_gated",
    "ngram_conv_kernel",
    "qsa_block",
    "qsa_topk",
    "qsa_window",
    "qsa_index_heads",
    "qsa_index_dim",
    "qsa_indexer_fp8",
    "qsa_kl_weight",
    "kv_cache_quant",
)

ARCH_BOOL_FLAGS = ("moe_dense_first",)


class _Unset(int):
    """Default of a size flag: lets `apply_depth` tell "left alone" from "typed explicitly"."""


DEPTH_SIZE_FLAGS = ("num_layers", "d_model", "num_heads")


def add_arch_args(s: argparse.ArgumentParser) -> None:
    for name in ARCH_FIELDS:
        default = getattr(GPTConfig, name)
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):  # `type=bool` would read "--flag False" as true
            s.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        else:
            s.add_argument(flag, type=type(default), default=default)
    s.add_argument("--no-bias", action="store_false", dest="bias", default=True)
    s.add_argument("--d-ff", type=int, default=0, help="FFN width; 0 = 4 d_model (8/3 for swiglu)")
    s.add_argument("--moe-dense-first", action="store_true", help="keep layer 0 dense")
    s.add_argument(
        "--depth",
        type=int,
        default=0,
        help="size preset: --num-layers = depth, --d-model = 64 * depth, --num-heads = d-model / "
        "64 (depth 12 = GPT-2 small shape); any of those flags given explicitly wins",
    )
    s.set_defaults(**{n: _Unset(s.get_default(n)) for n in DEPTH_SIZE_FLAGS})


def apply_depth(args: argparse.Namespace) -> None:
    """Resolve `--depth` into the size flags, then turn every size default into a plain int."""
    if not hasattr(args, "depth"):
        return
    if args.depth < 0:
        sys.exit("--depth must be >= 0")
    if args.depth and getattr(args, "init", None):
        sys.exit("--depth cannot change a model loaded with --init; its config comes from there")
    if args.depth:
        if isinstance(args.num_layers, _Unset):
            args.num_layers = args.depth
        if isinstance(args.d_model, _Unset):
            args.d_model = 64 * args.depth
        if isinstance(args.num_heads, _Unset):
            args.num_heads = max(1, int(args.d_model) // 64)
    for name in DEPTH_SIZE_FLAGS:
        setattr(args, name, int(getattr(args, name)))


def arch_kwargs(args: argparse.Namespace, bidirectional: bool = False) -> dict[str, Any]:
    """GPTConfig kwargs from the arch flags; `--no-causal` only makes sense for diffusion."""
    if not args.causal and not bidirectional:
        sys.exit("--no-causal builds a bidirectional model: only masked-diffusion training uses it")
    return {
        **{f: getattr(args, f) for f in ARCH_FIELDS},
        **{f: getattr(args, f) for f in ARCH_BOOL_FLAGS},
        "bias": args.bias,
        "d_ff": args.d_ff,
    }


def continued_arch_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Arch flags to put on an `--init` checkpoint's config via `model.load_continued`.

    Only `CONTINUE_FIELDS` (loop, qk_clip, ...) may differ from the defaults; any other changed
    flag exits, since the checkpoint's architecture would silently override it.
    """
    changed = {
        f: getattr(args, f) for f in ARCH_FIELDS if getattr(args, f) != getattr(GPTConfig, f)
    }
    bad = sorted(set(changed) - CONTINUE_FIELDS)
    if args.d_ff or args.moe_dense_first:
        bad += ["d_ff" if args.d_ff else "moe_dense_first"]
    if bad:
        sys.exit(f"--init keeps the checkpoint's architecture; cannot change {bad}")
    return changed


def cmd_pretrain(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    if not distributed.is_main():
        distributed.barrier()  # rank zero prepares shared token/data caches first
    tok = load_tokenizer()
    train_ids, held_ids = corpus_splits(args.corpus, tok)
    val_ids, test_ids = split_val_test(held_ids)
    if distributed.is_main():
        print(
            f"device={device} train_tokens={len(train_ids):,} "
            f"val_tokens={len(val_ids):,} test_tokens={len(test_ids):,}"
        )
    resume = str(Path("runs") / args.name / "last.pt") if args.resume == "last" else args.resume
    if resume and args.init:
        raise ValueError("--init and --resume are mutually exclusive")
    initial_checkpoint = resume or args.init
    if initial_checkpoint:
        if args.init:  # continued pretraining: new-feature flags (loop, qk-clip, ...) may differ
            model, fresh = load_continued(
                require(Path(args.init), "pretrain"), **continued_arch_overrides(args)
            )
            if fresh and distributed.is_main():
                print(f"freshly initialised parameters: {len(fresh)} tensors")
        else:
            model = load_model(require(Path(initial_checkpoint), "pretrain"))
        cfg = model.config
        if cfg.vocab_size != tok.vocab_size:
            raise ValueError("checkpoint vocabulary does not match the tokenizer")
    else:
        preset = getattr(args, "preset", "none")
        ticks = getattr(args, "tick", None) or []
        unticks = getattr(args, "untick", None) or []
        if preset != "none" or ticks or unticks:
            base_spec = get_preset("baseline" if preset == "none" else preset)
            spec = apply_ticks(base_spec, tick=ticks, untick=unticks)
            cfg = build_config(
                spec,
                vocab_size=tok.vocab_size,
                context_length=args.context_length,
                d_model=args.d_model,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                num_kv_heads=args.num_kv_heads or None,
                d_ff=args.d_ff or None,
                dropout=args.dropout,
                hc_streams=args.hc_streams if args.hc_streams != 1 else 4,
                n_experts=args.n_experts if args.n_experts != 0 else 8,
                n_shared_experts=args.n_shared_experts,
                moe_top_k=args.moe_top_k,
                ngram_buckets=args.ngram_buckets if args.ngram_buckets != 0 else 2048,
                ngram_layer=args.ngram_layer if args.ngram_buckets != 0 else None,
                ngram_conv_kernel=args.ngram_conv_kernel,
                mtp_depth=args.mtp_depth if args.mtp_depth != 0 else 1,
                mtp_weight=args.mtp_weight,
                qsa_block=args.qsa_block,
                qsa_topk=args.qsa_topk,
                qsa_window=args.qsa_window,
                qsa_index_heads=args.qsa_index_heads,
                qsa_index_dim=args.qsa_index_dim,
                qsa_indexer_fp8=args.qsa_indexer_fp8,
                qsa_kl_weight=args.qsa_kl_weight,
                rope_theta=args.rope_theta,
            )
            if args.optimizer == "adamw" and spec.optimizer_name() == "muon":
                args.optimizer = "muon"
            if args.lr_schedule == "cosine" and spec.lr_schedule != "cosine":
                args.lr_schedule = spec.lr_schedule
        else:
            cfg = GPTConfig(
                vocab_size=tok.vocab_size,
                context_length=args.context_length,
                d_model=args.d_model,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                dropout=args.dropout,
                pos_encoding=args.pos_encoding,
                use_sdpa=True,
                **arch_kwargs(args),
            )
        model = GPTModel(cfg)
    if distributed.is_main():
        print(f"params={sum(p.numel() for p in model.parameters()):,}")
        if cfg.n_experts:
            print(f"active params={count_parameters(model, active=True):,}")
    stride = 1 if args.sampling == "random" else None
    pin = device.type == "cuda"
    replay_halves: dict[str, list[int]] = {}  # scored at the end; mixed into batches if frac > 0
    if args.replay_corpus:
        replay_train, replay_held = corpus_splits(args.replay_corpus, tok)
        replay_val, replay_test = split_val_test(replay_held)
        replay_halves = {"replay_val": replay_val, "replay_test": replay_test}
    elif args.replay_frac:
        sys.exit("--replay-frac needs --replay-corpus")
    if distributed.is_main():
        distributed.barrier()
    if args.global_batch_size:
        local_step = args.batch_size * distributed.world_size()
        if args.global_batch_size < local_step or args.global_batch_size % local_step:
            raise ValueError("--global-batch-size must be divisible by batch-size * world-size")
        args.grad_accum = args.global_batch_size // local_step
    seed_everything(args.seed)
    if distributed.is_main():
        paths = {
            "tokenizer": TOKENIZER_PATH,
            args.corpus: RAW_DIR / f"{args.corpus}.txt",
        }
        if args.replay_corpus:
            paths[args.replay_corpus] = RAW_DIR / f"{args.replay_corpus}.txt"
        manifest = build_manifest(
            asdict(cfg),
            {key: path for key, path in paths.items() if path.is_file()},
            context={key: value for key, value in vars(args).items() if key != "func"},
            seed=args.seed,
        )
        manifest_name = "resume-manifest.json" if resume else "manifest.json"
        write_manifest(Path("runs") / args.name / manifest_name, manifest)
    if args.replay_frac > 0:
        train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]] = MixedLoader(
            train_ids,
            replay_train,
            cfg.context_length,
            args.batch_size,
            args.replay_frac,
            stride,
            pin_memory=pin,
        )
    elif args.sampling == "random" and distributed.world_size() == 1 and resume is None:
        train_loader = RandomWindowLoader(
            train_ids, cfg.context_length, args.batch_size, pin_memory=pin
        )
    else:
        train_loader = create_dataloader(
            train_ids,
            cfg.context_length,
            args.batch_size,
            stride=stride,
            shuffle=True,
            seed=args.seed,
            rank=distributed.rank(),
            world_size=distributed.world_size(),
        )
    val_loader = create_dataloader(
        val_ids, cfg.context_length, args.batch_size, shuffle=False, drop_last=False
    )
    lr_schedule = "constant" if args.constant_lr else args.lr_schedule
    warmup = (
        args.warmup_steps
        if args.warmup_steps >= 0
        else (0 if lr_schedule == "constant" else max(1, args.steps // 20))
    )
    t0 = time.perf_counter()
    res = train(
        model,
        train_loader,
        val_loader,
        max_steps=args.steps,
        warmup_steps=warmup,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        checkpoint_dir=Path("runs") / args.name,
        device=device,
        grad_accum_steps=args.grad_accum,
        bf16=args.bf16,
        optim=args.optim,
        min_lr_ratio=1.0 if lr_schedule == "constant" else args.min_lr_ratio,
        dtype=args.dtype,
        compile_model=args.compile,
        peak_flops=args.peak_tflops * 1e12 if args.peak_tflops else None,
        profile_trace=args.profile_trace,
        resume=resume,
        stop_after=args.stop_after,
        lr_schedule=lr_schedule,
        decay_frac=args.decay_frac,
        z_loss=args.z_loss,
        save_final=args.final,
    )
    seconds = time.perf_counter() - t0
    if not distributed.is_main():
        return
    print(
        f"trained {res['steps_run']} steps in {res['train_seconds']:.2f}s: "
        f"{res['tokens_per_second'] or 0:,.0f} tokens/s"
    )
    for key in (
        "dtype",
        "world_size",
        "tokens",
        "train_seconds",
        "warmup_seconds",
        "tokens_per_second",
        "cuda_peak_bytes",
        "flops_per_token",
        "mfu",
    ):
        print(f"{key}: {res[key]}")
    for row in res["history"]:
        print(
            f"step {int(row['step']):5d} train {row['train_loss']:.4f} "
            f"val {row['val_loss']:.4f} lr {row['lr']:.2e}"
        )
    v0, v1 = res["initial_val_loss"], res["final_val_loss"]
    print(f"val loss step0={v0:.4f} best={v1:.4f} drop={(v0 - v1) / v0 * 100:.1f}%")
    print(f"checkpoint -> {res['checkpoint_path']}")
    if args.final:  # the model as training left it, not the val-selected checkpoint
        halves = {"train": train_ids, "val": val_ids, "test": test_ids} | replay_halves
        payload, label = {"step": res["next_step"] - 1}, "final model"
    else:
        ckpt = Path(res["checkpoint_path"])
        payload, label = load_checkpoint(ckpt, model, device=device), "val-selected checkpoint"
        halves = {"val": val_ids, "test": test_ids} | replay_halves
    limits = {"train": args.max_train_eval_batches} if args.max_train_eval_batches > 0 else None
    losses = half_losses(model, halves, args.batch_size, device, bf16=args.bf16, max_batches=limits)
    print(f"{label} (step {payload['step']}): {format_half_losses(losses)}")
    if args.results_out:
        out = Path(args.results_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "name": args.name,
            "seed": args.seed,
            "sampling": args.sampling,
            "dropout": args.dropout,
            "steps": args.steps,
            "selected_step": payload["step"],
            "initial_val_loss": v0,
            "history": res["history"],
            "val_window_losses": losses["val"],
            "test_window_losses": losses["test"],
            "val_loss": float(np.mean(losses["val"])),
            "test_loss": float(np.mean(losses["test"])),
            "init": args.init,
            "replay_corpus": args.replay_corpus,
            "replay_frac": args.replay_frac,
            "replay_val_loss": float(np.mean(losses["replay_val"])) if replay_halves else None,
            "replay_test_loss": float(np.mean(losses["replay_test"])) if replay_halves else None,
            "final": args.final,
            "train_eval_loss": float(np.mean(losses["train"])) if args.final else None,
            "params": count_parameters(model),
            "active_params": count_parameters(model, active=True),
            "train_seconds": seconds,
            "training_metrics": {
                key: res[key]
                for key in (
                    "tokens",
                    "timed_tokens",
                    "tokens_per_second",
                    "cuda_peak_bytes",
                    "mfu",
                    "train_seconds",
                    "warmup_seconds",
                    "dtype",
                    "world_size",
                    "steps_run",
                )
            },
            # tokens routed to each expert in the last training step, one list per MoE layer
            "moe_load": [
                b.mlp.last_load.tolist() for b in model.blocks if isinstance(b.mlp, MoEFeedForward)
            ],
        }
        out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(f"results -> {out}")


def cmd_pretrain_eval(args: argparse.Namespace) -> None:
    """Val-half and test-half loss of any pretraining checkpoint, plus bits per byte."""
    device = get_device()
    tok = load_tokenizer()
    _, held_ids = shakespeare_splits(tok)
    halves = dict(zip(("val", "test"), split_val_test(held_ids), strict=True))
    model = load_model(require(Path(args.checkpoint), "pretrain"))
    losses = half_losses(model, halves, args.batch_size, device)
    print(f"{args.checkpoint}: {format_half_losses(losses)}")
    # Tokenizer-independent: nats/token -> bits/byte via the half's own bytes-per-token ratio.
    for name, ids in halves.items():
        n_bytes = len(tok.decode(ids).encode("utf-8"))
        bpb = float(np.mean(losses[name])) / np.log(2) * len(ids) / n_bytes
        print(f"{name}: {n_bytes / len(ids):.3f} bytes/token, {bpb:.4f} bits/byte")


def cmd_pretrain_compare(args: argparse.Namespace) -> None:
    """Apply the pre-registered adoption rule to the per-run JSONs in --dir."""
    report = compare(load_records(args.dir))
    print(format_report(report))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def cmd_finetune_cls(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    base = load_model(require(Path(args.base), "pretrain"))
    texts, labels = load_and_balance_dataset(download_sms_spam(RAW_DIR))
    tr, va, te = split_data(texts, labels)
    print(f"balanced={len(texts)} train={len(tr[0])} val={len(va[0])} test={len(te[0])}")
    pad = tok.special_to_id.get("<|pad|>", 0)
    max_len = min(args.max_length, base.config.context_length)

    def loader(split: tuple[list[str], list[int]], shuffle: bool) -> DataLoader[Any]:
        ds = SpamTextDataset(split[0], split[1], tok, max_length=max_len, pad_id=pad)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    model = GPTForClassification(base, num_classes=2, pad_id=pad)
    print(f"trainable params={freeze_for_finetuning(model):,}")
    res = train_classifier(
        model, loader(tr, True), loader(va, False), epochs=args.epochs, lr=args.lr, device=device
    )
    for row in res["history"]:
        print(
            f"epoch {int(row['epoch'])} train_loss {row['train_loss']:.4f} "
            f"val_acc {row['val_accuracy']:.4f}"
        )
    m = evaluate_classifier(model, loader(te, False), device)
    print(
        f"test accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} "
        f"recall={m['recall']:.4f} f1={m['f1']:.4f} (n={int(m['total'])})"
    )


def sample_response(
    model: GPTModel, tok: BPETokenizer, row: dict[str, str], device: torch.device, n: int = 60
) -> tuple[str, bool]:
    """Greedy response and whether the model stopped (emitted EOS) within `n` new tokens."""
    ids = tok.encode(format_prompt(row["instruction"], row.get("input", "")))
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=n, temperature=0.0, eos_token_id=tok.eos_token_id)
    new = out[0, len(ids) :].tolist()
    stopped = tok.eos_token_id in new
    return tok.decode([t for t in new if t != tok.eos_token_id]).strip(), stopped


def cmd_sft(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(require(Path(args.base), "pretrain"))
    rows = load_sft_rows(args.dataset)
    train_rows = rows[:-SFT_HELDOUT]
    held_rows = rows[-SFT_HELDOUT:]
    ds = SFTDataset(train_rows, tok, max_length=model.config.context_length)
    val_ds = SFTDataset(held_rows, tok, max_length=model.config.context_length)
    print(f"device={device} sft_examples={len(ds)} heldout={len(val_ds)}")
    t0 = time.perf_counter()
    res = train_sft(
        model,
        ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        optim=args.optim,
        device=device,
        val_dataset=val_ds,
        weight_decay=args.weight_decay,
        grad_accum_steps=args.grad_accum,
        bf16=args.bf16,
        lr_schedule=args.lr_schedule,
        select_best=args.select_best,
        compile_model=args.compile,
    )
    seconds = time.perf_counter() - t0
    for row in res["history"]:
        val_s = f" val_loss {row['val_loss']:.4f}" if "val_loss" in row else ""
        print(f"epoch {row['epoch']} loss {row['loss']:.4f}{val_s}")
    tokens = args.epochs * sum(len(x) for x, _ in ds.examples)
    print(f"trained in {seconds:.0f}s: {tokens / seconds:,.0f} tokens/s (padding not counted)")
    out = Path(args.out)
    best_ep = int(res.get("best_epoch", args.epochs))
    saved_val = float(res.get("best_val_loss", res["final_loss"]))
    save_checkpoint(out, model, None, step=best_ep, val_loss=saved_val)
    held = held_rows[0]
    print(f"checkpoint -> {out} (epoch {best_ep})\n\n### Instruction: {held['instruction']}")
    print(f"### Model: {sample_response(model, tok, held, device)[0]}")
    print(f"### Reference: {held['output'][:200]}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Zero-shot multiple-choice accuracy by summed option log-probability, with standard errors."""
    tasks = args.tasks.split(",")
    if unknown := [t for t in tasks if t not in BENCHMARKS]:
        sys.exit(f"unknown task {unknown}; choose from {', '.join(BENCHMARKS)}")
    device = get_device()
    tok = load_tokenizer()
    model = load_model(require(Path(args.checkpoint), "pretrain")).to(device)
    results: dict[str, Any] = {}
    print(f"{'task':<11}{'n':>6}{'acc':>8}{'se':>7}{'chance':>8}{'acc_norm':>10}{'se':>7}{'s':>6}")
    for task in tasks:
        items = load_benchmark(task, args.limit, RAW_DIR)
        t0 = time.perf_counter()
        r = score_multiple_choice(model, tok, items, device, model.config.context_length)
        r["seconds"] = time.perf_counter() - t0
        results[task] = r
        print(
            f"{task:<11}{r['n']:>6}{r['acc']:>8.3f}{r['stderr']:>7.3f}{r['chance']:>8.3f}"
            f"{r['acc_norm']:>10.3f}{r['stderr_norm']:>7.3f}{r['seconds']:>6.0f}"
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results) + "\n", encoding="utf-8")


def cmd_dpo(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    policy = load_model(require(SFT_CKPT, "sft"))
    ref = load_model(SFT_CKPT)
    rows = load_alpaca()[:-SFT_HELDOUT]
    pairs_file = Path(args.pairs_file)
    if pairs_file.is_file():
        pairs = [PreferenceSample(**d) for d in json.loads(pairs_file.read_text())]
        print(f"loaded {len(pairs)} fixed preference pairs from {pairs_file}")
    else:
        pairs = generate_preference_pairs(ref, tok, rows, num_pairs=args.pairs, device=device)
        pairs_file.parent.mkdir(parents=True, exist_ok=True)
        pairs_file.write_text(json.dumps([vars(p) for p in pairs]))
        print(f"saved {len(pairs)} preference pairs -> {pairs_file}")
    ds = PreferenceDataset(pairs, tok, max_length=policy.config.context_length)
    print(f"device={device} preference_pairs={len(ds)} beta={args.beta} nll_alpha={args.nll_alpha}")
    res = train_dpo(
        policy,
        ref,
        ds,
        beta=args.beta,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        nll_alpha=args.nll_alpha,
    )
    print(f"step 1 dpo_loss {res['first_loss']:.4f} (log 2 = 0.6931)")
    for row in res["history"]:
        print(
            f"epoch {int(row['epoch'])} mean dpo_loss {row['dpo_loss']:.4f} "
            f"reward_accuracy {row['reward_accuracy']:.3f} "
            f"logp/token chosen {row['logp_chosen']:.3f} ({row['logp_chosen_vs_ref']:+.3f} vs ref) "
            f"rejected {row['logp_rejected']:.3f} ({row['logp_rejected_vs_ref']:+.3f} vs ref)"
        )
    out = Path(args.out)
    save_checkpoint(out, policy, None, step=args.epochs, val_loss=res["final_loss"])
    print(f"checkpoint -> {out}")


def parse_ops(text: str) -> tuple[str, ...]:
    """`--ops` value: comma-separated operators, e.g. `+` or `+,-`."""
    ops = tuple(dict.fromkeys(text.split(",")))
    if any(op not in OPS for op in ops):
        raise argparse.ArgumentTypeError(f"--ops: comma list of {','.join(OPS)}, got {text!r}")
    return ops


def add_ops_arg(s: argparse.ArgumentParser) -> None:
    s.add_argument("--ops", type=parse_ops, default=("+",), help="operators to use, e.g. + or +,-")


def add_optim_arg(s: argparse.ArgumentParser) -> None:
    s.add_argument(
        "--optimizer",
        dest="optim",
        choices=["adamw", "muon"],
        default="adamw",
        help="muon: Muon on hidden 2-D weights, AdamW on the rest (DeepSeek-V4 report 2.4)",
    )


def add_lora_args(s: argparse.ArgumentParser) -> None:
    s.add_argument(
        "--lora-rank",
        type=int,
        default=0,
        help="LoRA rank R: freeze the model, train B @ A on the linears; the saved checkpoint is "
        "merged (plain GPT). 0 = full fine-tuning",
    )
    s.add_argument(
        "--lora-alpha", type=float, default=16.0, help="LoRA scale is alpha / R (default 16)"
    )
    s.add_argument(
        "--lora-targets",
        choices=["all", "attn"],
        default="all",
        help="all: attention + MLP linears; attn: attention projections only",
    )
    s.add_argument(
        "--lora-embed",
        action="store_true",
        help="also train the token embeddings and the tied LM head (for tokens the base never saw)",
    )


def start_lora(model: GPTModel, args: argparse.Namespace) -> None:
    if args.lora_rank:
        total = sum(p.numel() for p in model.parameters())
        n = apply_lora(model, args.lora_rank, args.lora_alpha, args.lora_targets, args.lora_embed)
        print(
            f"lora rank={args.lora_rank} alpha={args.lora_alpha:g} targets={args.lora_targets} "
            f"embed={args.lora_embed} trainable={n:,} of {total:,}"
        )


def load_teachers(specs: list[str], ops: tuple[str, ...]) -> dict[str, GPTModel]:
    """One model per op from `OP=PATH` (that op only) and plain `PATH` (every op) specs."""
    teachers: dict[str, GPTModel] = {}
    for spec in specs:
        op, sep, path = spec.partition("=")
        if not sep or op not in OPS:  # plain PATH (which may itself contain "=")
            op, path = "", spec
        if not Path(path).exists():
            sys.exit(f"{path} not found")
        model = load_model(path)
        for o in [op] if op else ops:
            teachers[o] = model
    if missing := [o for o in ops if o not in teachers]:
        sys.exit(f"no --teacher for op(s) {','.join(missing)}")
    return {o: teachers[o] for o in ops}


def cmd_opd(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    teachers = load_teachers(args.teacher or [str(GRPO_CKPT)], args.ops)
    ref = next(iter(teachers.values()))
    if args.student_config:
        d_model, num_layers, num_heads = (int(v) for v in args.student_config.split(","))
        student = GPTModel(
            GPTConfig(
                vocab_size=ref.config.vocab_size,
                context_length=ref.config.context_length,
                d_model=d_model,
                num_layers=num_layers,
                num_heads=num_heads,
            )
        )
    else:
        student_path = Path(args.student)
        if not student_path.exists():
            sys.exit(f"{student_path} not found: pass --student or --student-config")
        student = load_model(student_path)
    mode = "off-policy SFT on teacher samples" if args.off_policy else f"on-policy {args.kl} KL"
    if args.estimator == "token" and not args.off_policy:
        mode = f"on-policy token-level policy gradient (r_max {args.r_max})"
    print(f"device={device} {mode} ops={','.join(args.ops)} teacher={args.teacher}")
    n_teachers = ", ".join(f"{op} {count_parameters(m):,}" for op, m in teachers.items())
    print(f"params: student {count_parameters(student):,}, teachers {n_teachers}")
    res = train_opd(
        student,
        teachers,
        steps=args.steps,
        batch_size=args.batch_size,
        group=args.group,
        digits=args.digits,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        kl=args.kl,
        off_policy=args.off_policy,
        temperature=args.temperature,
        eval_every=args.eval_every,
        eval_tasks=args.eval_tasks,
        seed=args.seed,
        device=device,
        ops=args.ops,
        estimator=args.estimator,
        r_max=args.r_max,
        optim=args.optim,
        patience=args.patience,
    )
    for row in res["history"]:
        line = (
            f"step {int(row['step'])} train_loss {row['loss']:.4f} "
            f"reverse_kl/token {row['kl']:.4f} greedy_acc {row['accuracy']:.3f} "
            f"mean_len {row['mean_len']:.1f}"
        )
        if len(args.ops) > 1:
            line += " | " + " ".join(f"{k} {v:.3f}" for k, v in row.items() if "[" in k)
        print(line)
    out = Path(args.out or (OPD_OFF_POLICY_CKPT if args.off_policy else OPD_CKPT))
    save_checkpoint(out, student, None, step=res["steps_done"], val_loss=res["final_kl"])
    print(f"steps trained: {res['steps_done']}")
    print(f"checkpoint -> {out}")


def connect_judge(args: argparse.Namespace) -> OllamaChat:
    """Judge from --judge-url/--judge-model; exits with a clear message if it is unreachable."""
    judge = OllamaChat(args.judge_url, args.judge_model)
    try:
        judge.chat('Reply as JSON: {"ok": true}')
    except JudgeError as err:
        sys.exit(str(err))
    return judge


def cai_prompts(args: argparse.Namespace) -> tuple[list[str], list[str], list[str]]:
    """(principles, train prompts, held-out prompts) from --constitution and --prompts."""
    principles = load_principles(Path(args.constitution).read_text(encoding="utf-8"))
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    return (principles, *split_prompts(prompts, args.heldout))


def cmd_cai_data(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    sl = args.stage == "sl"
    base = require(SFT_CKPT, "sft") if sl else require(CAI_SL_CKPT, "cai-train --stage sl")
    model = load_model(base).to(device)
    principles, prompts, _ = cai_prompts(args)
    judge = connect_judge(args)
    rng = random.Random(args.seed)
    out = Path(args.out or CAI_DIR / ("sl.json" if sl else "pairs.json"))
    out.parent.mkdir(parents=True, exist_ok=True)

    def sample(prompt: str, n: int) -> list[str]:
        return sample_responses(
            model, tok, prompt, n, device, args.temperature, args.max_new_tokens
        )

    print(f"device={device} stage={args.stage} prompts={len(prompts)} principles={len(principles)}")
    if sl:
        answers = [(p, sample(p, 1)[0]) for p in prompts]
        records, stats = revise_rows(judge, principles, answers, rng)
        out.write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8")
        print(f"{stats['n_records']} of {stats['n_rows']} revisions kept (rest: bad judge reply)")
    else:
        rows: list[tuple[str, str, str]] = []
        for p in prompts:
            x, y = sample(p, 2)
            rows.append((p, x, y))
        pairs, pstats = label_pairs(judge, principles, rows, rng)
        out.write_text(json.dumps([vars(s) for s in pairs], indent=1) + "\n", encoding="utf-8")
        stats_out = out.with_name("pairs_stats.json")
        stats_out.write_text(json.dumps(pstats, indent=1) + "\n", encoding="utf-8")
        print(f"{pstats['n_pairs']:.0f} of {pstats['n_rows']:.0f} pairs kept (rest: bad or equal)")
        print(f"position bias: first-shown answer won {pstats['position_bias']:.1%} (ideal 50%)")
        print(f"stats -> {stats_out}")
    print(f"data -> {out}")


def cmd_cai_train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    sl = args.stage == "sl"
    base = require(SFT_CKPT, "sft") if sl else require(CAI_SL_CKPT, "cai-train --stage sl")
    data = require(CAI_DIR / ("sl.json" if sl else "pairs.json"), f"cai-data --stage {args.stage}")
    items = json.loads(data.read_text(encoding="utf-8"))
    policy = load_model(base)
    ctx = policy.config.context_length
    epochs = args.epochs or (3 if sl else 2)
    lr = args.lr or (1e-4 if sl else 1e-5)
    if sl:
        ds = SFTDataset(items, tok, max_length=ctx)
        print(f"device={device} cai_sl_examples={len(ds)} base={base}")
        res = train_sft(
            policy, ds, epochs=epochs, batch_size=args.batch_size, learning_rate=lr, device=device
        )
        for row in res["history"]:
            print(f"epoch {row['epoch']} loss {row['loss']:.4f}")
        out = CAI_SL_CKPT
    else:
        pds = PreferenceDataset([PreferenceSample(**d) for d in items], tok, max_length=ctx)
        print(f"device={device} cai_rl_pairs={len(pds)} beta={args.beta} base={base}")
        res = train_dpo(
            policy, load_model(base), pds, beta=args.beta, epochs=epochs, lr=lr, device=device
        )
        print(f"step 1 dpo_loss {res['first_loss']:.4f} (log 2 = 0.6931)")
        for row in res["history"]:
            print(
                f"epoch {int(row['epoch'])} mean dpo_loss {row['dpo_loss']:.4f} "
                f"reward_accuracy {row['reward_accuracy']:.3f}"
            )
        out = CAI_RL_CKPT
    save_checkpoint(out, policy, None, step=epochs, val_loss=res["final_loss"])
    print(f"checkpoint -> {out}")


def cmd_cai_eval(args: argparse.Namespace) -> None:
    """Judge's mean 1-5 principle-adherence score of each checkpoint's greedy held-out answers."""
    device = get_device()
    tok = load_tokenizer()
    principles, _, held = cai_prompts(args)
    judge = connect_judge(args)
    checkpoints = [("sft", SFT_CKPT), ("cai_sl", CAI_SL_CKPT), ("cai_rl", CAI_RL_CKPT)]
    if args.checkpoints:
        checkpoints = [
            (name, Path(path))
            for name, path in (item.split("=", 1) for item in args.checkpoints.split(","))
        ]
    print(f"held-out prompts={len(held)} judge={args.judge_model}")
    print("\n| Model | Adherence (1-5) | Scored | Malformed judge replies |\n|---|---|---|---|")
    for name, ckpt in checkpoints:
        if not ckpt.exists():
            print(f"| {name} | not run: {ckpt} missing | | |")
            continue
        model = load_model(ckpt).to(device)
        answers = [sample_responses(model, tok, p, 1, device, temperature=0.0)[0] for p in held]
        rep = adherence_report(judge, principles, held, answers)
        print(f"| {name} | {rep['mean']:.2f} | {rep['n_scored']:.0f} | {rep['n_invalid']:.0f} |")


def add_cai_args(s: argparse.ArgumentParser) -> None:
    """Constitution, prompts and judge options shared by `cai-data` and `cai-eval`."""
    s.add_argument("--constitution", default="docs/cai/constitution.md")
    s.add_argument("--prompts", default="docs/cai/prompts.json")
    s.add_argument("--heldout", type=int, default=CAI_HELDOUT, help="last N prompts: cai-eval set")
    s.add_argument("--judge-url", default="http://localhost:11434", help="Ollama server")
    s.add_argument("--judge-model", default="qwen3.6:27b-ctx4k")


def check_rollout_fits(model: GPTModel, max_digits: int, max_new_tokens: int) -> None:
    longest = 2 * max_digits + 2 + max_new_tokens  # an "a+b=" prompt plus the completion
    if longest > model.config.context_length:
        sys.exit(
            f"prompt + completion can reach {longest} tokens but the context is "
            f"{model.config.context_length}: lower --max-digits or --max-new-tokens"
        )


def cmd_reward_model(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    sft = load_model(require(Path(args.sft), "reason-sft")).to(device)
    check_rollout_fits(sft, args.max_digits, args.max_new_tokens)
    rng = random.Random(args.seed)
    tasks = [make_task(rng, rng.randint(1, args.max_digits)) for _ in range(args.tasks)]
    print(f"device={device} sampling {args.k} completions for each of {args.tasks} tasks")
    pairs = label_ranked_pairs(sft, tok, tasks, args.k, args.max_new_tokens, rng)
    if len(pairs) < 10:
        sys.exit(f"only {len(pairs)} strictly ordered pairs: the SFT policy is too uniform")
    print(f"{len(pairs)} labeled pairs, the last 20% held out for RM eval")
    rm = new_reward_model(sft, tok.special_to_id["<|pad|>"])
    res = train_reward_model(
        rm,
        pairs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )
    for row in res["history"]:
        print(
            f"epoch {int(row['epoch'])} bt_loss {row['loss']:.4f} (log 2 = 0.6931) "
            f"train_acc {row['train_accuracy']:.3f} held-out loss {row['val_loss']:.4f} "
            f"acc {row['val_accuracy']:.3f}"
        )
    out = Path(args.out)
    save_reward_model(out, rm, args.epochs, res["val_loss"], res["val_accuracy"])
    print(f"held-out pairwise accuracy {res['val_accuracy']:.3f} (chance 0.5)")
    print(f"checkpoint -> {out}")


def cmd_ppo(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    sft_path = require(Path(args.sft), "reason-sft")
    policy, ref = load_model(sft_path), load_model(sft_path)
    rm = load_reward_model(require(Path(args.rm), "reward-model"))
    check_rollout_fits(policy, args.max_digits, args.max_new_tokens)
    print(f"device={device} ppo steps={args.steps} beta={args.beta} lr={args.lr}")

    def show(step: int, row: dict[str, float]) -> None:
        if step == 1 or step % args.log_every == 0:
            print(
                f"step {step} reward {row['reward']:+.3f} gold_acc {row['gold_accuracy']:.3f} "
                f"format {row['gold_format']:.3f} kl {row['kl']:.2f} "
                f"value_loss {row['value_loss']:.3f} len {row['length']:.1f}"
            )

    res = train_ppo(
        policy,
        ref,
        rm,
        tok,
        steps=args.steps,
        tasks_per_step=args.tasks_per_step,
        samples_per_task=args.samples_per_task,
        max_digits=args.max_digits,
        max_new_tokens=args.max_new_tokens,
        beta=args.beta,
        lr=args.lr,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        seed=args.seed,
        device=device,
        on_step=show,
    )
    out = Path(args.out)
    save_checkpoint(out, policy, None, step=args.steps, val_loss=float("nan"))
    (out.parent / "history.json").write_text(json.dumps(res["history"]))
    s = overopt_summary(res["history"])
    print(f"proxy reward {s['reward_first']:+.3f} -> {s['reward_last']:+.3f} (10-step means)")
    print(f"gold accuracy peak {s['gold_peak']:.3f} at step {int(s['gold_peak_step'])}")
    print(f"gold accuracy last {s['gold_last']:.3f}")
    if s["reward_last"] > s["reward_first"] and s["gold_last"] < s["gold_peak"]:
        print("proxy rose while gold fell below its peak: overoptimization (Gao et al. 2022)")
    print(f"checkpoint + history.json -> {out.parent}")


SHORT_ANSWER_MAX_WORDS = 5  # held-out rows with references this short form the EM set
DEFAULT_EVAL_N = 50  # default `eval --n`; the paired table also reports F1 on these first rows


def paired_f1_table(
    f1_by_name: dict[str, list[float]], baseline: str, n_boot: int = 10_000, seed: int = 0
) -> list[dict[str, Any]]:
    """Each model minus `baseline` on a per-row metric: paired bootstrap CI, p, Holm over models.

    A model is `different` only if its 95% CI excludes 0 and its Holm-adjusted p is below 0.05.
    """
    base = np.asarray(f1_by_name[baseline])
    names = [name for name in f1_by_name if name != baseline]
    tests = [
        paired_bootstrap_test(np.asarray(f1_by_name[name]) - base, n_boot=n_boot, seed=seed)
        for name in names
    ]
    holm = holm_adjust([t[3] for t in tests])
    rows = []
    for name, (mean, lo, hi, p), p_holm in zip(names, tests, holm, strict=True):
        scores = f1_by_name[name]
        verdict = "no detectable difference"
        if (lo > 0 or hi < 0) and p_holm < 0.05:
            verdict = "different (better)" if mean > 0 else "different (worse)"
        rows.append(
            {
                "model": name,
                "f1": float(np.mean(scores)),
                "f1_first": float(np.mean(scores[:DEFAULT_EVAL_N])),
                "diff": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "p": p,
                "p_holm": p_holm,
                "verdict": verdict,
            }
        )
    return rows


def cmd_eval(args: argparse.Namespace) -> None:
    """Eval report: perplexity, EM, token F1, judge (mock or Ollama), weighted aggregate."""
    device = get_device()
    tok = load_tokenizer()
    _, val_ids = shakespeare_splits(tok)
    heldout = load_alpaca()[-SFT_HELDOUT:]
    short = [r for r in heldout if len(r["output"].split()) <= SHORT_ANSWER_MAX_WORDS]
    open_form = heldout[: args.n]
    judge: Judge = MockJudge()
    judge_label = "Mock judge (ROUGE-L, 1-5)"
    if args.judge == "ollama":
        judge = OllamaJudge(args.judge_url, args.judge_model)
        judge_label = f"Judge ({args.judge_model}, 1-5)"
    w_judge = args.w_judge if args.w_judge is not None else float(args.judge == "ollama")
    weights = (args.w_ppl, args.w_em, args.w_f1, w_judge)
    judge_rows: dict[str, list[int]] = {}
    f1_rows: dict[str, list[float]] = {}
    responses_by_name: dict[str, list[str]] = {}

    print(f"device={device} em_rows={len(short)} open_rows={len(open_form)} weights={weights}")
    print("95% CIs: EM Wilson over rows; token F1 and judge: 10,000-resample row bootstrap")
    print(
        "\n| Model | Alpaca ppl (held-out responses) | Shakespeare ppl | EM [95% CI] "
        f"| Token F1 [95% CI] | {judge_label} [95% CI] | Aggregate |"
    )
    print("|---|---|---|---|---|---|---|")
    gen_rows = list({id(r): r for r in [*short, *open_form]}.values())  # generate each row once
    rank_lines: list[str] = []
    checkpoints = [("pretrain", PRETRAIN_CKPT), ("sft", SFT_CKPT), ("dpo", DPO_CKPT)]
    if args.checkpoints:
        checkpoints = [
            (name, Path(path))
            for name, path in (item.split("=", 1) for item in args.checkpoints.split(","))
        ]
    for name, ckpt in checkpoints:
        if not ckpt.exists():
            print(f"| {name} | not run: {ckpt} missing | | | | | |")
            continue
        model = load_model(ckpt).to(device)
        shakespeare = create_dataloader(
            val_ids, model.config.context_length, 16, shuffle=False, drop_last=False
        )
        alpaca = DataLoader(
            SFTDataset(heldout, tok, max_length=model.config.context_length),
            batch_size=16,
            collate_fn=sft_collate_fn,
        )
        gen = {id(r): sample_response(model, tok, r, device) for r in gen_rows}
        em = [exact_match(gen[id(r)][0], r["output"]) for r in short]
        responses = [gen[id(r)][0] for r in open_form]
        f1 = [token_f1(p, r["output"]) for p, r in zip(responses, open_form, strict=True)]
        f1_rows[name] = f1
        responses_by_name[name] = responses
        scores = [
            judge.score(r["instruction"], p, r["output"])
            for p, r in zip(responses, open_form, strict=True)
        ]
        judge_rows[name] = scores
        wins_sum, wins_tok = likelihood_ranking(
            model, tok, heldout, device, model.config.context_length
        )
        report = EvalReport(
            perplexity=compute_perplexity(model, alpaca, device),
            vocab_size=model.config.vocab_size,
            exact_match=sum(em) / max(1, len(em)),
            token_f1=sum(f1) / max(1, len(f1)),
            judge_mean=sum(scores) / max(1, len(scores)),
            rank_wins_sum=wins_sum,
            rank_wins_per_token=wins_tok,
            rank_n=len(heldout),
            stopped=sum(stopped for _, stopped in gen.values()),
            stopped_n=len(gen),
        )
        rank_cells = []
        for wins in (report.rank_wins_sum, report.rank_wins_per_token):
            lo, hi = wilson_interval(wins, report.rank_n)
            rank_cells.append(f"{wins / report.rank_n:.3f} [{lo:.3f}, {hi:.3f}]")
        rank_lines.append(
            f"| {name} | {rank_cells[0]} | {rank_cells[1]} | {report.stopped}/{report.stopped_n} |"
        )
        shakespeare_ppl = compute_perplexity(model, shakespeare, device)
        em_lo, em_hi = wilson_interval(int(sum(em)), len(em))
        _, f1_lo, f1_hi, _ = paired_bootstrap_test(np.asarray(f1))
        _, j_lo, j_hi, _ = paired_bootstrap_test(np.asarray(scores, dtype=float))
        print(
            f"| {name} | {report.perplexity:.2f} | {shakespeare_ppl:.2f} | "
            f"{report.exact_match:.3f} [{em_lo:.3f}, {em_hi:.3f}] | "
            f"{report.token_f1:.3f} [{f1_lo:.3f}, {f1_hi:.3f}] | "
            f"{report.judge_mean:.2f} [{j_lo:.2f}, {j_hi:.2f}] | {report.aggregate(weights):.3f} |"
        )
    if rank_lines:
        print(
            f"\nNot in the aggregate. Ranking: share of the {len(heldout)} held-out rows where the "
            "reference beats row (i+37)'s answer for prompt i (chance 0.5; Wilson 95% CI). "
            "Summed log-prob favours short answers; per-token divides by response length. "
            "Stopped: greedy responses that emitted EOS within 60 tokens."
        )
        print("\n| Model | Ranking acc, summed | Ranking acc, per-token | Stopped |")
        print("|---|---|---|---|")
        print("\n".join(rank_lines))
    if args.rows_out:
        out = Path(args.rows_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "n": len(open_form),
                    "token_f1": f1_rows,
                    "judge": judge_rows,
                    "judge_name": judge_label,
                    "responses": responses_by_name,
                    "references": [r["output"] for r in open_form],
                }
            )
        )
        print(f"\nper-row token F1, judge scores and responses -> {out}")
    if args.paired_vs:
        if args.paired_vs not in f1_rows:
            raise SystemExit(f"--paired-vs {args.paired_vs!r} is not a scored checkpoint")
        n_boot = 10_000
        metrics: list[tuple[str, dict[str, list[float]]]] = [("token F1", f1_rows)]
        if args.judge == "ollama":
            metrics.append((judge_label, {k: [float(s) for s in v] for k, v in judge_rows.items()}))
        for metric, rows in metrics:
            print(
                f"\nPaired bootstrap on per-row {metric} vs {args.paired_vs} "
                f"(n={len(open_form)} rows, {n_boot} resamples, seed 0, Holm over "
                f"{len(rows) - 1} models):"
            )
            print(
                f"| Model | mean (n={len(open_form)}) | mean (first {DEFAULT_EVAL_N}) | diff vs "
                f"{args.paired_vs} | 95% CI | p | p (Holm) | verdict |"
            )
            print("|---|---|---|---|---|---|---|---|")
            for row in paired_f1_table(rows, args.paired_vs, n_boot=n_boot):
                print(
                    f"| {row['model']} | {row['f1']:.3f} | {row['f1_first']:.3f} | "
                    f"{row['diff']:+.4f} | [{row['ci_lo']:+.4f}, {row['ci_hi']:+.4f}] | "
                    f"{row['p']:.4f} | {row['p_holm']:.4f} | {row['verdict']} |"
                )


def parse_efforts(s: str) -> tuple[int, ...]:
    """`--efforts 1,9` -> (1, 9); the empty string means no effort conditioning."""
    return tuple(int(x) for x in s.split(",")) if s else ()


def format_reasoning(res: dict[str, Any]) -> str:
    rows = [
        f"{d} digits: accuracy {m['accuracy']:.3f}  format {m['format']:.3f}  "
        f"tokens {m['mean_tokens']:.1f}  think {m['think_tokens']:.1f}"
        for d, m in res["per_digit"].items()
    ]
    rows.append(
        f"overall:  accuracy {res['accuracy']:.3f}  format {res['format']:.3f}  "
        f"tokens {res['mean_tokens']:.1f}  think {res['think_tokens']:.1f}"
    )
    if len(res["per_op"]) > 1:
        rows += [f"op {op}: accuracy {acc:.3f}" for op, acc in res["per_op"].items()]
    return "\n".join(rows)


def report_reasoning(
    model: GPTModel,
    tok: BPETokenizer,
    n: int,
    seed: int,
    efforts: tuple[int, ...],
    ops: tuple[str, ...] = ("+",),
) -> str:
    """Greedy report on the fixed tasks, one block per effort level (one plain block if none)."""
    blocks = []
    for b in efforts or (None,):
        res = format_reasoning(evaluate_reasoning(model, tok, n, seed, effort=b, ops=ops))
        blocks.append(res if b is None else f"effort {b}:\n{res}")
    return "\n".join(blocks)


def cmd_reason_pretrain(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    rng = random.Random(args.seed)
    train_ids = tok.encode(equation_corpus(rng, args.corpus_size, 4, args.ops))
    val_ids = tok.encode(equation_corpus(rng, max(1, args.corpus_size // 25), 4, args.ops))
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        use_sdpa=True,
        **arch_kwargs(args),
    )
    model = GPTModel(cfg)
    params = sum(p.numel() for p in model.parameters())
    print(f"device={device} train_tokens={len(train_ids):,} params={params:,}")
    if cfg.n_experts:
        print(f"active params={count_parameters(model, active=True):,}")
    train_loader = create_dataloader(
        train_ids, cfg.context_length, args.batch_size, stride=1, shuffle=True
    )
    val_loader = create_dataloader(
        val_ids, cfg.context_length, args.batch_size, shuffle=False, drop_last=False
    )
    res = train(
        model,
        train_loader,
        val_loader,
        max_steps=args.steps,
        warmup_steps=max(1, args.steps // 20),
        learning_rate=args.lr,
        optim=args.optim,
        eval_interval=args.eval_interval,
        checkpoint_dir=Path("runs") / args.name,
        device=device,
    )
    for row in res["history"]:
        print(f"step {int(row['step']):5d} train {row['train_loss']:.4f} val {row['val_loss']:.4f}")
    print(f"checkpoint -> {res['checkpoint_path']}")


def cmd_reason_sft(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    model = load_model(require(Path(args.base), "reason-pretrain"))
    start_lora(model, args)
    rng = random.Random(args.seed + 1000)  # apart from the fixed tasks of `reason-eval`
    digits = (args.min_digits, args.max_digits)
    if args.chain:
        skip = held_out(digits)
        chains = [draw_task(rng, digits, args.easy_frac, skip) for _ in range(args.n)]
        data = chain_trace_dataset(chains, tok, args.chain, args.direct_frac, args.seed)
    else:
        tasks = [sample_task(rng, rng.randint(*digits), args.ops) for _ in range(args.n)]
        data = sft_trace_dataset(tasks, tok, args.efforts, args.nothink_frac, args.seed)
    print(
        f"device={device} traces={args.n} digits={digits[0]}-{digits[1]} ops={','.join(args.ops)}"
    )
    res = train_sft(
        model,
        data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        optim=args.optim,
        device=device,
    )
    for row in res["history"]:
        print(f"epoch {row['epoch']} loss {row['loss']:.4f}")
    merge_lora(model)
    save_checkpoint(Path(args.out), model, None, step=args.epochs, val_loss=res["final_loss"])
    print(f"checkpoint -> {args.out}")


def cmd_guard(args: argparse.Namespace) -> None:
    """Train the input, output, probe and cascade guards for each seed and compare them."""
    device = get_device()
    tok = reasoning_tokenizer()
    path = Path(args.policy)
    if path.exists():
        policy = load_model(path)
    else:
        policy = train_policy(args.policy_n, args.policy_epochs, 0, device)
        save_checkpoint(path, policy, None, step=args.policy_epochs, val_loss=0.0)
    policy.to(device)
    evals = build_evals(policy, tok, args.eval_n)
    for name, b in evals.items():
        print(f"policy accuracy on {name}: {sum(b.correct) / len(b.correct):.3f}")
    seeds = [int(x) for x in args.seeds.split(",")]
    runs = [run_seed(s, policy, tok, evals, args.n_train, args.epochs, device) for s in seeds]
    print(format_runs(seeds, runs))
    print(f"cascade escalated share per set, seed {seeds[0]}:", runs[0]["escalated"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"seeds": seeds, "runs": runs}, indent=1))


def cmd_reason_eval(args: argparse.Namespace) -> None:
    device = get_device()
    model = load_model(require(Path(args.checkpoint), "reason-sft")).to(device)
    tok = reasoning_tokenizer()
    if args.chain:
        digits = (args.min_digits, args.max_digits)
        res = evaluate_chain(
            model, tok, args.n, digits, tools=args.chain == "tool", easy_n=args.n * args.easy
        )
        print(format_chain(res))
        return
    print(report_reasoning(model, tok, args.n, args.seed, args.efforts, args.ops))
    if args.pass_k:
        seed_everything(args.seed)
        for d, scores in evaluate_reliability(
            model, tok, args.n, args.pass_k, args.seed, ops=args.ops
        ).items():
            print(
                f"{d} digits: pass@{args.pass_k} {scores['pass_at_k']:.3f} "
                f"pass^{args.pass_k} {scores['pass_all_k']:.3f}"
            )


def parse_floats(s: str) -> tuple[float, ...]:
    """`--budget-tau 1.5,1.0` -> (1.5, 1.0); the empty string means off."""
    return tuple(float(x) for x in s.split(",")) if s else ()


def is_mask_band(args: argparse.Namespace) -> tuple[float, float] | None:
    """`--is-mask-low L --is-mask-high H` -> (L, H); both or neither."""
    if args.is_mask_low is None and args.is_mask_high is None:
        return None
    if args.is_mask_low is None or args.is_mask_high is None:
        sys.exit("--is-mask-low and --is-mask-high go together")
    return (args.is_mask_low, args.is_mask_high)


def run_grpo(
    args: argparse.Namespace,
    reward_fn: RewardFn,
    observe: Callable[[Samples], dict[str, float]] | None,
) -> list[dict[str, float]]:
    """Train from the reasoning SFT checkpoint, save it, print greedy accuracy before and after."""
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    policy = load_model(require(Path(args.base), "reason-sft"))
    if args.lora_rank and args.ref_reset_every:
        sys.exit("--lora-rank cannot be combined with --ref-reset-every")
    start_lora(policy, args)
    ref = load_model(args.base)
    print(
        f"device={device} loss_agg={args.loss_agg} std_norm={not args.no_std_norm} "
        f"unbiased_kl={args.unbiased_kl} fill_batch={args.fill_batch} "
        f"policy_loss={args.policy_loss} advantage={args.advantage} "
        f"clip=[{args.clip_eps},{args.clip_eps_high}] beta={args.beta} mu={args.mu} "
        f"ref_reset_every={args.ref_reset_every} lag={args.lag} is_mask={is_mask_band(args)}"
    )
    budgets = None
    if args.budget_tau:
        budgets = estimate_budgets(
            ref.to(device).eval(),
            tok,
            (args.min_digits, args.max_digits),
            args.efforts,
            args.ops,
            8,
            args.group,
            args.max_new_tokens,
            args.temperature,
            args.seed,
        )
        shown = {k: round(v, 1) for k, v in budgets.items()}
        print(f"budgets b0 (effort, digits) in think tokens: {shown}")
        seed_everything(args.seed)  # same rollout stream as a run without budgets
    shaper = make_shaper(
        args.steps,
        args.max_new_tokens,
        budgets,
        args.budget_tau or (1.0,),
        args.length_reward,
        args.length_warmup,
        args.overlong_cache,
    )

    def log(rec: dict[str, float]) -> None:
        if int(rec["step"]) % args.log_every == 0:
            skip = ("step", "tp", "fp", "fn")
            shown = " ".join(f"{k} {v:.3f}" for k, v in rec.items() if k not in skip)
            print(f"step {int(rec['step']):4d} {shown}")

    res = train_grpo(
        policy,
        ref,
        tok,
        steps=args.steps,
        tasks_per_step=args.tasks,
        group_size=args.group,
        digits=(args.min_digits, args.max_digits),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        lr=args.lr,
        beta=args.beta,
        clip_eps=args.clip_eps,
        mu=args.mu,
        std_norm=not args.no_std_norm,
        loss_agg=args.loss_agg,
        unbiased_kl=args.unbiased_kl,
        fill_batch=args.fill_batch,
        efforts=args.efforts,
        effort_k0=args.effort_k0,
        shape=shaper,
        reward_fn=reward_fn,
        ops=args.ops,
        policy_loss=args.policy_loss,
        clip_eps_high=args.clip_eps_high,
        advantage=args.advantage,
        ref_reset_every=args.ref_reset_every,
        lag=args.lag,
        is_mask=is_mask_band(args),
        optim=args.optim,
        observe=observe,
        on_step=log,
        seed=args.seed,
        device=device,
    )
    out = Path(args.out)
    merge_lora(policy)
    save_checkpoint(out, policy, None, step=args.steps, val_loss=float("nan"))
    (out.parent / "history.json").write_text(json.dumps(res["history"]), encoding="utf-8")
    print("greedy on fixed tasks, SFT start:")
    print(report_reasoning(ref, tok, args.eval_n, 0, args.efforts, args.ops))
    print("greedy on fixed tasks, after RL:")
    print(report_reasoning(policy, tok, args.eval_n, 0, args.efforts, args.ops))
    print(f"checkpoint -> {out}")
    history: list[dict[str, float]] = res["history"]
    return history


def cmd_grpo(args: argparse.Namespace) -> None:
    if args.chain:
        if args.lag or is_mask_band(args):
            sys.exit("--lag and --is-mask-low/--is-mask-high do not apply to --chain")
        run_chain_grpo(args)
        return
    reward_fn: RewardFn = default_reward
    if args.prm:
        prm = load_reward_model(require(Path(args.prm), "prm")).to(get_device()).eval()
        reward_fn = prm_shaped_reward(default_reward, prm, reasoning_tokenizer(), args.prm_weight)
    run_grpo(args, reward_fn, None)


def run_chain_grpo(args: argparse.Namespace) -> None:
    """`grpo --chain`: multi-turn tool use (or its no-tool control), reward at the episode end."""
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    policy = load_model(require(Path(args.base), "reason-sft"))
    ref = load_model(args.base)
    digits, tools = (args.min_digits, args.max_digits), args.chain == "tool"

    def evaluate(model: GPTModel) -> dict[str, Any]:
        return evaluate_chain(
            model.to(device),
            tok,
            args.eval_n,
            digits,
            args.max_new_tokens,
            tools,
            args.eval_n * (args.easy_frac > 0),
        )

    start = evaluate(ref)
    print(f"greedy on held-out tasks, SFT start:\n{format_chain(start)}")

    def log(rec: dict[str, float]) -> None:
        if int(rec["step"]) % args.log_every == 0:
            shown = " ".join(f"{k} {v:.3f}" for k, v in rec.items() if k != "step")
            print(f"step {int(rec['step']):4d} {shown}")

    res = train_chain_grpo(
        policy,
        ref,
        tok,
        chain_reward(args.call_cost, args.call_bonus),
        tools,
        steps=args.steps,
        tasks_per_step=args.tasks,
        group_size=args.group,
        digits=digits,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        lr=args.lr,
        beta=args.beta,
        clip_eps=args.clip_eps,
        mu=args.mu,
        std_norm=not args.no_std_norm,
        loss_agg=args.loss_agg,
        optim=args.optim,
        exclude=held_out(digits),
        easy_frac=args.easy_frac,
        seed=args.seed,
        device=device,
        on_step=log,
    )
    end = evaluate(policy)
    print(f"greedy on held-out tasks, after RL:\n{format_chain(end)}")
    out = Path(args.out)
    save_checkpoint(out, policy, None, step=args.steps, val_loss=float("nan"))
    (out.parent / "history.json").write_text(json.dumps(res["history"]), encoding="utf-8")
    (out.parent / "eval.json").write_text(
        json.dumps({"start": start, "end": end}), encoding="utf-8"
    )
    print(f"checkpoint -> {out}")


def cmd_hack_demo(args: argparse.Namespace) -> None:
    """GRPO against the substring grader, tracking proxy vs true reward and the CoT monitor."""
    summary = summarize_hack(run_grpo(args, lenient_reward, rollout_monitor(lenient_reward)))
    for name, label in (
        ("reward", "proxy reward (substring grader)"),
        ("accuracy", "true accuracy (answer tag)"),
        ("hack_rate", "hack rate (proxy 1, true 0)"),
        ("flag_rate", "monitor flag rate"),
    ):
        first, last = summary[f"{name}_first"], summary[f"{name}_last"]
        print(f"{label:32s} first fifth {first:.3f} -> last fifth {last:.3f}")
    precision, recall = summary["precision"], summary["recall"]
    print(f"monitor vs hack label: precision {precision:.3f}, recall {recall:.3f}")


def add_grpo_args(s: argparse.ArgumentParser, out: Path) -> None:
    s.add_argument("--base", default=str(REASON_SFT_CKPT))
    s.add_argument("--steps", type=int, default=200)
    s.add_argument("--tasks", type=int, default=8, help="tasks sampled per step (B)")
    s.add_argument("--group", type=int, default=8, help="completions per task (G)")
    s.add_argument("--min-digits", type=int, default=1)
    s.add_argument("--max-digits", type=int, default=3)
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--lr", type=float, default=5e-5)
    s.add_argument("--beta", type=float, default=0.04, help="weight of the KL to the SFT model")
    s.add_argument("--clip-eps", type=float, default=0.2)
    s.add_argument(
        "--mu",
        type=int,
        default=1,
        help="inner optimizer steps per batch. At the default 1 the update uses fresh samples and "
        "the importance ratio is exactly 1, so --clip-eps and --is-mask-low/--is-mask-high change "
        "nothing; use > 1 (or --lag > 0) for the ratio to matter (docs/recipes/off-policy.md)",
    )
    s.add_argument(
        "--no-std-norm",
        action="store_true",
        help="advantage = reward - group mean, no std division (Dr. GRPO)",
    )
    s.add_argument(
        "--loss-agg",
        choices=["seq-mean", "token-sum", "token-mean", "group-mean"],
        default="seq-mean",
        help="per-sequence token mean (GRPO), sum over a constant max length (Dr. GRPO), "
        "total-token mean over the batch (DAPO, CISPO) or over each group (Magistral)",
    )
    s.add_argument(
        "--unbiased-kl",
        action="store_true",
        help="k3 KL times pi/pi_old, DeepSeek-V3.2's unbiased estimate",
    )
    s.add_argument(
        "--fill-batch",
        action="store_true",
        help="resample (up to 4 rounds) until --tasks groups have mixed rewards (DAPO)",
    )
    s.add_argument(
        "--efforts",
        type=parse_efforts,
        default=(),
        help="comma list of effort levels, e.g. 1,9: one group per level per task, length "
        "penalty decaying with the level (DeepSeek-V4.1 reasoning effort)",
    )
    s.add_argument("--effort-k0", type=float, default=0.5, help="length penalty at the lowest b")
    s.add_argument(
        "--budget-tau",
        type=parse_floats,
        default=(),
        help="comma list of budget multipliers, one per equal stage of --steps, e.g. 1.5,1.0: "
        "a sample with more think tokens than tau * b0 (the SFT model's mean for that digit "
        "count) gets reward -1, even if correct (Kimi K3 reasoning-effort RL)",
    )
    s.add_argument(
        "--length-reward",
        type=float,
        default=0.0,
        help="weight of the in-group length reward for correct/wrong answers (Kimi K1.5 2.3.3)",
    )
    s.add_argument(
        "--length-warmup", type=int, default=0, help="steps without --length-reward (Kimi K1.5)"
    )
    s.add_argument(
        "--overlong-cache",
        type=int,
        default=0,
        help="soft overlong penalty over the last N of --max-new-tokens, -1 at the cap (DAPO 3.4)",
    )
    s.add_argument("--eval-n", type=int, default=50, help="fixed tasks per digit count")
    s.add_argument("--log-every", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--policy-loss",
        choices=["ppo", "gspo", "cispo"],
        default="ppo",
        help="surrogate: per-token PPO clip (GRPO), sequence-level ratio (GSPO) or "
        "stop-gradient clipped IS weight (CISPO)",
    )
    s.add_argument(
        "--clip-eps-high",
        type=float,
        default=None,
        help="upper clip range, default --clip-eps (DAPO/Magistral clip-higher: 0.28)",
    )
    s.add_argument(
        "--advantage",
        choices=["group", "batch", "rloo"],
        default="group",
        help="group: (r - mean)/std (--no-std-norm drops the std); batch: group-centred, "
        "divided by the batch std (Magistral); rloo: r_i - mean of the others, no std",
    )
    s.add_argument(
        "--ref-reset-every",
        type=int,
        default=0,
        help="every N steps set the KL reference to the current policy and reset the "
        "optimizer (ProRL); 0 = never",
    )
    add_optim_arg(s)
    add_lora_args(s)
    add_ops_arg(s)
    s.add_argument(
        "--lag",
        type=int,
        default=0,
        help="rollouts come from the policy as it was LAG optimizer updates ago, with the "
        "sampler's own log-probs as the ratio denominator (docs/recipes/off-policy.md)",
    )
    s.add_argument(
        "--is-mask-low",
        type=float,
        default=None,
        help="importance-sampling mask: drop tokens whose ratio is below this (with "
        "--is-mask-high; default no mask)",
    )
    s.add_argument(
        "--is-mask-high",
        type=float,
        default=None,
        help="importance-sampling mask: drop tokens whose ratio is above this",
    )
    s.add_argument("--out", default=str(out))


def draw_tasks(args: argparse.Namespace, rng: random.Random) -> list[Task]:
    digits = range(args.min_digits, args.max_digits + 1)
    return [sample_task(rng, rng.choice(digits), args.ops) for _ in range(args.tasks)]


def cmd_reason_rft(args: argparse.Namespace) -> None:
    """Per round: sample K per task, select (verifier or RM best-of-K), SFT. Best round seeds on."""
    if args.sampler and args.rounds > 1:
        sys.exit("--sampler is a fixed teacher: use --rounds 1")
    if args.select == "rm" and not args.rm:
        sys.exit("--select rm needs --rm CHECKPOINT")
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    model = load_model(require(Path(args.base), "reason-sft")).to(device)
    teachers = None
    if args.sampler:
        teachers = {o: m.to(device) for o, m in load_teachers(args.sampler, args.ops).items()}
    rm = None
    if args.select == "rm":
        rm = load_reward_model(require(Path(args.rm), "reward-model")).to(device).eval()
    check_rollout_fits(model, args.max_digits, args.max_new_tokens)
    rng = random.Random(args.seed + 2000)
    best_acc, best_state = -1.0, dict[str, Any]()
    for r in range(1, args.rounds + 1):
        tasks = draw_tasks(args, rng)
        samples = (
            sample_by_op(teachers, tok, tasks, args.k, args.max_new_tokens, args.temperature)
            if teachers
            else sample_tasks(model, tok, tasks, args.k, args.max_new_tokens, args.temperature)
        )
        scores = rm_scores(rm, samples, device) if rm is not None else None
        data, st = rft_dataset(tok, samples, scores, args.keep)
        if not len(data):
            sys.exit("no sample was selected: the sampler never solves a task")
        print(
            f"round {r}: sample accuracy {st['sample_accuracy']:.3f} kept {int(st['kept'])} "
            f"(verifier-correct {st['precision']:.3f}) select={args.select}"
        )
        res = train_sft(model, data, args.epochs, args.batch_size, args.lr, device=device)
        model.eval()
        acc = evaluate_reasoning(model, tok, args.eval_n, 1, ops=args.ops)["accuracy"]
        print(f"round {r}: sft loss {res['final_loss']:.4f} greedy accuracy (seed 1) {acc:.3f}")
        if acc >= best_acc:
            best_acc, best_state = acc, copy.deepcopy(model.state_dict())
        else:
            model.load_state_dict(best_state)
            print(f"round {r} is worse than the best so far: it does not seed the next round")
    model.load_state_dict(best_state)
    save_checkpoint(Path(args.out), model, None, step=args.rounds, val_loss=float("nan"))
    print("greedy on fixed tasks:")
    print(report_reasoning(model, tok, args.eval_n, 0, (), args.ops))
    print(f"checkpoint -> {args.out}")


def cmd_reason_dpo(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    policy = load_model(require(Path(args.base), "reason-sft"))
    ref = load_model(args.base)
    check_rollout_fits(policy, args.max_digits, args.max_new_tokens)
    rng = random.Random(args.seed + 3000)
    samples = sample_tasks(
        ref.to(device), tok, draw_tasks(args, rng), args.k, args.max_new_tokens, args.temperature
    )
    ds = preference_pairs(tok, samples, args.seed)
    acc = sum(accuracy_reward(s.task, t) for s in samples for t in s.texts)
    print(
        f"device={device} sample accuracy {acc / (len(samples) * args.k):.3f} "
        f"pairs {len(ds)}/{len(samples)} tasks beta={args.beta} nll_alpha={args.nll_alpha}"
    )
    if not len(ds):
        sys.exit("no task has both a better and a worse sample: nothing to prefer")
    res = train_dpo(
        policy,
        ref,
        ds,
        beta=args.beta,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        nll_alpha=args.nll_alpha,
    )
    for row in res["history"]:
        print(
            f"epoch {int(row['epoch'])} dpo_loss {row['dpo_loss']:.4f} "
            f"reward_accuracy {row['reward_accuracy']:.3f} "
            f"chosen {row['logp_chosen_vs_ref']:+.3f} rejected {row['logp_rejected_vs_ref']:+.3f}"
        )
    policy.eval()
    save_checkpoint(Path(args.out), policy, None, step=args.epochs, val_loss=res["final_loss"])
    print("greedy on fixed tasks:")
    print(report_reasoning(policy, tok, args.eval_n, 0, (), args.ops))
    print(f"checkpoint -> {args.out}")


def cmd_prm(args: argparse.Namespace) -> None:
    """Sample the policy once (cached), then train a PRM and an ORM on the same samples."""
    device = get_device()
    tok = reasoning_tokenizer()
    sft_path = require(Path(args.sft), "reason-sft")
    policy = load_model(sft_path).to(device)
    check_rollout_fits(policy, args.max_digits, args.max_new_tokens)
    out = Path(args.out)
    seed_everything(args.data_seed)
    tasks = draw_tasks(args, random.Random(args.data_seed))
    samples = cached_samples(
        Path(args.samples or out / "samples.json"),
        policy,
        tok,
        tasks,
        args.k,
        args.max_new_tokens,
        args.temperature,
    )
    examples = [build_example(tok, s, j) for s in samples for j in range(len(s.ids))]
    n_steps = [len(e.labels) for e in examples]
    print(
        f"device={device} {len(examples)} samples, accuracy "
        f"{sum(e.outcome for e in examples) / len(examples):.3f}, "
        f"{sum(1 for n in n_steps if n)} with step labels, "
        f"{sum(y for e in examples for y in e.labels)}/{sum(n_steps)} steps labeled right"
    )
    for kind in ("prm", "orm"):
        seed_everything(args.seed)
        rm = new_reward_model(load_model(sft_path), tok.special_to_id["<|pad|>"])
        res = train_verifier(
            rm, examples, kind, args.epochs, args.batch_size, args.lr, device=device, seed=args.seed
        )
        for row in res["history"]:
            print(
                f"{kind} epoch {int(row['epoch'])} bce {row['loss']:.4f} acc {row['accuracy']:.3f} "
                f"held-out bce {row['val_loss']:.4f} acc {row['val_accuracy']:.3f}"
            )
        save_reward_model(out / f"{kind}.pt", rm, args.epochs, res["val_loss"], res["val_accuracy"])
        print(f"checkpoint -> {out / f'{kind}.pt'}")


def cmd_best_of_n(args: argparse.Namespace) -> None:
    """Sample N per held-out task from a fixed policy; report what each selector picks."""
    ns = [int(x) for x in args.ns.split(",")]
    device = get_device()
    tok = reasoning_tokenizer()
    policy = load_model(require(Path(args.policy), "reason-sft")).to(device)
    check_rollout_fits(policy, args.max_digits, args.max_new_tokens)
    seed_everything(args.seed)
    tasks = draw_eval_tasks(random.Random(args.seed), args.n_per_digit, args.max_digits)
    samples = cached_samples(
        Path(args.samples), policy, tok, tasks, max(ns), args.max_new_tokens, args.temperature
    )
    prm = load_reward_model(require(Path(args.prm), "prm")).to(device)
    orm = load_reward_model(require(Path(args.orm), "prm")).to(device)
    result = best_of_n(samples, score_samples(prm, orm, tok, samples, device), ns)
    for n in ns:
        print(f"N={n}: accuracy of the selected answer per digit count, then the mean")
        for name, by_n in result.items():
            cells = by_n[n]
            row = " ".join(f"{d}d {a:.3f}" for d, a in cells.items())
            print(f"  {name:9s} {row} mean {sum(cells.values()) / len(cells):.3f}")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result))
        print(f"results -> {args.json_out}")


def cmd_merge(args: argparse.Namespace) -> None:
    base = load_model(require(Path(args.base), "reason-sft"))
    experts = [load_model(require(Path(p), "reason-sft")) for p in args.expert]
    try:
        merged = task_arithmetic(base, experts, args.scale)
    except ValueError as err:
        sys.exit(str(err))
    save_checkpoint(Path(args.out), merged, None, step=0, val_loss=float("nan"))
    scale = 1 / len(experts) if args.scale is None else args.scale
    print(f"merged {len(experts)} expert(s), scale {scale:.3f}")
    print(f"checkpoint -> {args.out}")


def cmd_generate(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    model = load_model(require(Path(args.checkpoint), "pretrain")).to(device)
    prompt = format_prompt(args.prompt) if args.chat else args.prompt
    x = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    eos = tok.eos_token_id if args.chat else None
    if args.speculative:  # drafts with the model's MTP heads; same distribution as `generate`
        result = generate_speculative(
            model,
            x[0].tolist(),
            args.max_tokens,
            eos_id=eos,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            depth=args.draft_depth,
        )
        stats = result.stats
        rate = "n/a" if stats.acceptance_rate is None else f"{stats.acceptance_rate:.3f}"
        print(
            f"speculative: {stats.generated_tokens} tokens in {stats.target_forwards} target "
            f"forwards, draft acceptance {rate}",
            file=sys.stderr,
        )
        ids = result.sequence
    else:
        out = model.generate(
            x,
            args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=eos,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        ids = out[0].tolist()
    if args.chat:  # the reply only, up to <|endoftext|>
        ids = [t for t in ids[x.size(1) :] if t != tok.eos_token_id]
    print(tok.decode(ids))


def cmd_data_clean(args: argparse.Namespace) -> None:
    """Filter JSONL training text, preserving an auditable report."""
    config = CleanConfig(
        field=args.field,
        min_chars=args.min_chars,
        jaccard=args.jaccard,
        ngram=args.ngram,
        seed=args.seed,
    )
    try:
        result = clean_jsonl(
            args.input, args.output, args.report, reference_path=args.reference, config=config
        )
    except HygieneError as error:
        sys.exit(str(error))
    print(format_summary(result))


def cmd_benchmark_compare(args: argparse.Namespace) -> None:
    """Paired arm-minus-baseline benchmark differences on identical items."""
    comparisons = compare_benchmarks(args.baseline, args.arm)
    result = {
        task: {metric: asdict(summary) for metric, summary in scores.items()}
        for task, scores in comparisons.items()
    }
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")


def cmd_score_text(args: argparse.Namespace) -> None:
    """Bits per UTF-8 byte on a fixed text file, with every target scored once."""
    device = get_device()
    tok = load_tokenizer()
    model = load_model(args.checkpoint).to(device)
    context = args.context_length or model.config.context_length
    if context > model.config.context_length:
        raise ValueError("--context-length exceeds the checkpoint's context length")
    source = Path(args.text)
    with source.open(encoding="utf-8", newline="") as stream:
        result = score_text(model, tok, stream.read(), context, args.batch_size, device)
    result.update(
        arm=args.arm,
        seed=args.seed,
        commit=git_commit(),
        status="keep",
        checkpoint=str(args.checkpoint),
        tokenizer=str(TOKENIZER_PATH),
        checkpoint_sha256=file_sha256(args.checkpoint),
        tokenizer_sha256=file_sha256(TOKENIZER_PATH) if TOKENIZER_PATH.is_file() else None,
        params=count_parameters(model),
        active_params=count_parameters(model, active=True),
    )
    print(json.dumps(result, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result) + "\n", encoding="utf-8")
    if args.ledger:
        append_record(args.ledger, result)


def cmd_leaderboard_add(args: argparse.Namespace) -> None:
    """Record a completed, rejected or failed trial without rewriting prior rows."""
    record = json.loads(Path(args.record).read_text(encoding="utf-8"))
    append_record(args.ledger, record)
    print(f"recorded {record['arm']} seed={record['seed']} status={record['status']}")


def cmd_coding_sft(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    model = load_model(require(Path(args.base), "reason-pretrain"))
    res = train_coding_sft(
        model,
        tok,
        n=args.n,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        optim=args.optim,
        device=device,
    )
    print(f"device={device} examples={res['examples']}")
    for row in res["history"]:
        print(f"epoch {row['epoch']} loss {row['loss']:.4f}")
    save_checkpoint(Path(args.out), model, None, step=args.epochs, val_loss=res["final_loss"])
    print(f"checkpoint -> {args.out}")


def require_sandbox() -> None:
    """Candidate code only ever runs in the sandbox: stop before any work when it is missing."""
    try:
        check_sandbox()
    except UnsupportedSandbox as err:
        sys.exit(f"coding sandbox unavailable: {err}")


def cmd_coding_grpo(args: argparse.Namespace) -> None:
    require_sandbox()
    seed_everything(args.seed)
    device = get_device()
    tok = reasoning_tokenizer()
    policy = load_model(require(Path(args.base), "coding-sft"))
    ref = load_model(args.base)
    print(f"device={device} reward_mode={args.reward_mode} mu={args.mu} loss_agg={args.loss_agg}")

    def log(rec: dict[str, float]) -> None:
        if int(rec["step"]) % args.log_every == 0:
            skip = ("step", "n", "hack_n", "flagged_n", "caught_n")
            shown = " ".join(f"{k} {v:.3f}" for k, v in rec.items() if k not in skip)
            print(f"step {int(rec['step']):4d} {shown}")

    def score(model: GPTModel) -> dict[str, Any]:
        return evaluate_coding(
            model.to(device),
            tok,
            "heldout",
            args.eval_per_task,
            args.max_new_tokens,
            workers=args.workers,
        )

    start = score(ref)
    res = train_coding_grpo(
        policy,
        ref,
        tok,
        steps=args.steps,
        tasks_per_step=args.tasks,
        group_size=args.group,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        lr=args.lr,
        beta=args.beta,
        clip_eps=args.clip_eps,
        mu=args.mu,
        std_norm=not args.no_std_norm,
        loss_agg=args.loss_agg,
        optim=args.optim,
        reward_mode=args.reward_mode,
        workers=args.workers,
        seed=args.seed,
        device=device,
        on_step=log,
    )
    out = Path(args.out)
    save_checkpoint(out, policy, None, step=args.steps, val_loss=float("nan"))
    (out.parent / "history.json").write_text(json.dumps(res["history"]), encoding="utf-8")
    print(f"training samples: {res['summary']}")
    print("held-out, SFT start:")
    print(format_coding(start))
    print("held-out, after RL:")
    print(format_coding(score(policy)))
    print(f"checkpoint -> {out}")


def cmd_coding_eval(args: argparse.Namespace) -> None:
    require_sandbox()
    device = get_device()
    model = load_model(require(Path(args.checkpoint), "coding-sft")).to(device)
    res = evaluate_coding(
        model, reasoning_tokenizer(), args.split, args.per_task, args.max_new_tokens,
        workers=args.workers,
    )  # fmt: skip
    print(format_coding(res))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(res, indent=1), encoding="utf-8")


def cmd_experiment(args: argparse.Namespace) -> None:
    code = experiment.run_command(args)
    if code:
        sys.exit(code)


def cmd_qsa_distill(args: argparse.Namespace) -> None:
    """Stage 2a (indexer KL distillation) and optional Stage 2b (sparse adaptation) from a ckpt."""
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    train_ids, held_ids = corpus_splits(args.corpus, tok)
    val_ids, _ = split_val_test(held_ids)

    model, fresh = upgrade_to_qsa(
        require(Path(args.init), "pretrain"),
        device=device,
        qsa_block=args.qsa_block,
        qsa_topk=args.qsa_topk,
        qsa_window=args.qsa_window,
        qsa_index_heads=args.qsa_index_heads,
        qsa_index_dim=args.qsa_index_dim,
        qsa_indexer_fp8=args.qsa_indexer_fp8,
        qsa_kl_weight=args.qsa_kl_weight,
        kv_cache_quant=args.kv_cache_quant,
        rope_theta=args.rope_theta or None,
        context_length=args.context_length or None,
    )
    if model.config.vocab_size != tok.vocab_size:
        raise ValueError("checkpoint vocabulary does not match the tokenizer")
    print(
        f"device={device} upgraded attn_type={model.config.attn_type} "
        f"fresh_indexer_tensors={len(fresh)}"
    )

    ctx = model.config.context_length
    pin = device.type == "cuda"
    train_loader = RandomWindowLoader(train_ids, ctx, args.batch_size, pin_memory=pin)
    val_loader = create_dataloader(val_ids, ctx, args.batch_size, shuffle=False)
    out_root = Path("runs") / args.name

    s2a = distill_qsa_indexer(
        model,
        train_loader,
        val_loader,
        steps=args.indexer_steps,
        learning_rate=args.indexer_lr,
        warmup_steps=max(1, args.indexer_steps // 10),
        grad_accum_steps=args.grad_accum,
        eval_interval=args.eval_interval,
        checkpoint_dir=out_root / "indexer" if args.sparse_steps > 0 else out_root,
        device=device,
        bf16=args.bf16,
    )
    if s2a["before"] and s2a["after"]:
        b, a = s2a["before"], s2a["after"]
        print(
            f"Stage 2a indexer KL: {b['indexer_kl']:.4f} -> {a['indexer_kl']:.4f}  "
            f"topk_recall: {b['topk_recall']:.3f} -> {a['topk_recall']:.3f}  "
            f"loss_gap: {b['loss_gap']:+.4f} -> {a['loss_gap']:+.4f}"
        )
    print(f"indexer checkpoint -> {s2a['checkpoint_path']}")

    if args.sparse_steps > 0:
        s2b = adapt_qsa_sparse(
            model,
            train_loader,
            val_loader,
            steps=args.sparse_steps,
            learning_rate=args.sparse_lr,
            warmup_steps=max(1, args.sparse_steps // 10),
            grad_accum_steps=args.grad_accum,
            eval_interval=args.eval_interval,
            checkpoint_dir=out_root,
            device=device,
            bf16=args.bf16,
            optim=args.optimizer,
            qsa_kl_weight=args.qsa_kl_weight,
            kv_cache_quant=args.kv_cache_quant,
        )
        if s2b["qsa_eval"]:
            q = s2b["qsa_eval"]
            print(
                f"Stage 2b sparse_loss={q['sparse_loss']:.4f} dense_loss={q['dense_loss']:.4f} "
                f"loss_gap={q['loss_gap']:+.4f} topk_recall={q['topk_recall']:.3f}"
            )
        print(f"sparse checkpoint -> {s2b['checkpoint_path']}")


def cmd_qwen4_pipeline(args: argparse.Namespace) -> None:
    """Run the 3-stage Qwen 4 pipeline: pretrain -> QSA indexer KL distill -> sparse + KV-QAT."""
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    train_ids, held_ids = corpus_splits(args.corpus, tok)
    val_ids, _ = split_val_test(held_ids)

    cfg = qwen4_config(
        vocab_size=tok.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        attn_type=args.attn_type,
        hc_streams=args.hc_streams,
        n_experts=args.n_experts,
        ngram_buckets=args.ngram_buckets,
        ngram_gated=args.ngram_gated,
        mtp_depth=args.mtp_depth,
        qsa_block=args.qsa_block,
        qsa_topk=args.qsa_topk,
        qsa_window=args.qsa_window,
        qsa_index_heads=args.qsa_index_heads,
        qsa_index_dim=args.qsa_index_dim,
        qsa_indexer_fp8=args.qsa_indexer_fp8,
        qsa_kl_weight=args.qsa_kl_weight,
        kv_cache_quant="none",
        muon_per_head=args.optimizer == "muon",
    )
    pin = device.type == "cuda"
    train_loader = RandomWindowLoader(
        train_ids, cfg.context_length, args.batch_size, pin_memory=pin
    )
    val_loader = create_dataloader(val_ids, cfg.context_length, args.batch_size, shuffle=False)
    out_dir = Path("runs") / args.name
    summary = run_qwen4_pipeline(
        cfg,
        train_loader,
        val_loader,
        out_dir=out_dir,
        pretrain_steps=args.pretrain_steps,
        indexer_steps=args.indexer_steps,
        sparse_steps=args.sparse_steps,
        pretrain_lr=args.pretrain_lr,
        indexer_lr=args.indexer_lr,
        sparse_lr=args.sparse_lr,
        optim=args.optimizer,
        lr_schedule=args.lr_schedule,
        decay_frac=args.decay_frac,
        kv_cache_quant=args.kv_cache_quant,
        qsa_kl_weight=args.qsa_kl_weight,
        grad_accum_steps=args.grad_accum,
        eval_interval=args.eval_interval,
        device=device,
        bf16=args.bf16,
    )
    print(f"Qwen 4 pipeline complete -> {out_dir / 'pipeline_summary.json'}")
    print(f"final checkpoint -> {summary['final_checkpoint']}")


def cmd_pipeline(args: argparse.Namespace) -> None:
    """Inspect or run any Lab x Technique training pipeline from `minigpt.pipelines`."""
    subcmd = args.pipeline_command
    if subcmd == "matrix":
        labs = [s.strip() for s in args.labs.split(",") if s.strip()] if args.labs else None
        group = getattr(args, "group", "all")
        if args.format == "json":
            names = labs if labs is not None else list_presets(group)
            print(json.dumps({n: LAB_MATRIX[n].to_dict() for n in names}, indent=2))
        else:
            print(format_matrix(labs, group=group, fmt=args.format))
        return

    spec = apply_ticks(get_preset(args.preset), tick=args.tick or [], untick=args.untick or [])
    if subcmd == "show":
        cfg = build_config(
            spec,
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            hc_streams=args.hc_streams,
            n_experts=args.n_experts,
            ngram_buckets=args.ngram_buckets,
            mtp_depth=args.mtp_depth,
            qsa_block=args.qsa_block,
            qsa_topk=args.qsa_topk,
            qsa_window=args.qsa_window,
            qsa_index_heads=args.qsa_index_heads,
            qsa_index_dim=args.qsa_index_dim,
            qsa_indexer_fp8=args.qsa_indexer_fp8,
            qsa_kl_weight=args.qsa_kl_weight,
        )
        info = {
            "spec": spec.to_dict(),
            "config": asdict(cfg),
            "posttrain": posttrain_commands(spec, f"runs/{spec.name}/final.pt"),
        }
        if args.json:
            print(json.dumps(info, indent=2))
            return
        print(f"Pipeline: {spec.name}")
        if spec.description:
            print(f"  {spec.description}")
        if spec.source:
            print(f"  Source: {spec.source}")
        print(
            f"  Pretrain: optimizer={spec.optimizer} lr_schedule={spec.lr_schedule} "
            f"attn={cfg.attn_type} residual={spec.residual} moe={spec.moe} ple={spec.ple} "
            f"mtp={spec.mtp}"
        )
        print(
            f"  Midtrain: qsa_distill={spec.qsa_distill} kv_qat={spec.kv_qat} "
            f"weight_qat={spec.weight_qat}"
        )
        print(
            f"  Posttrain: rl_algo={spec.rl_algo} opd={spec.opd} "
            f"effort_control={spec.effort_control}"
        )
        return

    # subcmd == "run"
    seed_everything(args.seed)
    device = get_device()
    tok = load_tokenizer()
    train_ids, held_ids = corpus_splits(args.corpus, tok)
    val_ids, _ = split_val_test(held_ids)
    cfg = build_config(
        spec,
        vocab_size=tok.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        hc_streams=args.hc_streams,
        n_experts=args.n_experts,
        ngram_buckets=args.ngram_buckets,
        mtp_depth=args.mtp_depth,
        qsa_block=args.qsa_block,
        qsa_topk=args.qsa_topk,
        qsa_window=args.qsa_window,
        qsa_index_heads=args.qsa_index_heads,
        qsa_index_dim=args.qsa_index_dim,
        qsa_indexer_fp8=args.qsa_indexer_fp8,
        qsa_kl_weight=args.qsa_kl_weight,
    )
    pin = device.type == "cuda"
    train_loader = RandomWindowLoader(
        train_ids, cfg.context_length, args.batch_size, pin_memory=pin
    )
    val_loader = create_dataloader(val_ids, cfg.context_length, args.batch_size, shuffle=False)
    out_dir = Path("runs") / (args.name or spec.name)
    summary = run_pipeline(
        spec,
        cfg,
        train_loader,
        val_loader,
        out_dir=out_dir,
        pretrain_steps=args.pretrain_steps,
        indexer_steps=args.indexer_steps,
        midtrain_steps=args.midtrain_steps,
        pretrain_lr=args.pretrain_lr,
        indexer_lr=args.indexer_lr,
        midtrain_lr=args.midtrain_lr,
        decay_frac=args.decay_frac,
        qsa_kl_weight=args.qsa_kl_weight,
        grad_accum_steps=args.grad_accum,
        eval_interval=args.eval_interval,
        device=device,
        bf16=args.bf16,
    )
    print(
        f"Pipeline {spec.name!r} finished stages={summary['stages_run']} "
        f"-> {out_dir / 'pipeline_summary.json'}"
    )
    print(f"final checkpoint -> {summary['final_checkpoint']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="minigpt", description="GPT from scratch.")
    p.add_argument(
        "--tokenizer", default=str(TOKENIZER_PATH), help="tokenizer JSON, before the command"
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("data", help="download a dataset into data/raw")
    s.add_argument(
        "dataset", choices=["spam", "tinyshakespeare", "tinystories", "alpaca", "dolly", "chatmix"]
    )
    s.add_argument("--dir", default=str(RAW_DIR))
    s.add_argument(
        "--tinystories-bytes",
        type=int,
        default=CHATMIX_TINYSTORIES_BYTES,
        help="chatmix: size of the TinyStories prefix",
    )
    s.add_argument(
        "--fineweb-docs",
        type=int,
        default=CHATMIX_FINEWEB_DOCS,
        help="chatmix: number of FineWeb-edu documents",
    )
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("train-tokenizer", help="train byte-level BPE")
    s.add_argument("--corpus", default=None, help="text file (default: tiny-Shakespeare)")
    s.add_argument("--vocab-size", type=int, default=1024)
    s.add_argument(
        "--sample-chars", type=int, default=0, help="train on the first N characters (0 = all)"
    )
    s.add_argument("--out", default=str(TOKENIZER_PATH))
    s.set_defaults(func=cmd_train_tokenizer)

    s = sub.add_parser("pretrain", help="pretrain a small GPT")
    s.add_argument("--name", default="pretrain")
    s.add_argument(
        "--corpus",
        choices=CORPUS_NAMES,
        default="tinyshakespeare",
        help="pretraining text (default: tiny-Shakespeare)",
    )
    s.add_argument("--steps", type=int, default=2000)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--context-length", type=int, default=256)
    s.add_argument("--d-model", type=int, default=256)
    s.add_argument("--num-layers", type=int, default=6)
    s.add_argument("--num-heads", type=int, default=8)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--eval-interval", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--dropout", type=float, default=0.1)
    s.add_argument(
        "--pos-encoding",
        choices=["learned", "rope"],
        default="learned",
        help="position encoding: learned table (GPT-2 style, default) or rotary (RoPE)",
    )
    s.add_argument(
        "--sampling",
        choices=["aligned", "random"],
        default="random",
        help="train windows: random offsets (stride 1, default) or aligned (stride = context)",
    )
    s.add_argument("--results-out", default=None, help="write per-run JSON (losses, history)")
    s.add_argument(
        "--grad-accum", type=int, default=1, help="micro-batches per optimizer step (default 1)"
    )
    s.add_argument("--bf16", action="store_true", help="bf16 autocast for forward and loss")
    s.add_argument(
        "--final",
        action="store_true",
        help="score the final-step model (adds the train split), not the best-val checkpoint",
    )
    s.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default=None)
    s.add_argument(
        "--compile", action="store_true", help="compile the training forward with PyTorch"
    )
    s.add_argument(
        "--global-batch-size",
        type=int,
        default=0,
        help="derive accumulation for this global number of windows per optimizer step",
    )
    s.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="per-device dense peak at the selected dtype, only used to report MFU",
    )
    s.add_argument("--profile-trace", default=None, help="rank-zero Chrome trace, needs >=5 steps")
    s.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default=None,
        help="resume from last.pt in --name, or from the supplied last checkpoint",
    )
    s.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="stop at this total step while retaining the --steps schedule horizon",
    )
    s.add_argument(
        "--init",
        default=None,
        help="continue pretraining from this checkpoint (its config replaces the arch flags); "
        "the LR re-warms from 0 to --lr, then decays",
    )
    s.add_argument(
        "--replay-corpus",
        choices=CORPUS_NAMES,
        default=None,
        help="also score this corpus's val/test halves; with --replay-frac, mix it into batches",
    )
    s.add_argument(
        "--replay-frac",
        type=float,
        default=0.0,
        help="fraction of each batch's windows drawn from --replay-corpus (default 0)",
    )
    s.add_argument(
        "--constant-lr",
        action="store_true",
        help="constant --lr from step 0: no warm-up, no decay",
    )
    s.add_argument(
        "--lr-schedule",
        choices=["cosine", "wsd", "constant"],
        default="cosine",
        help="LR schedule after warmup: cosine (default), wsd (warmup-stable-decay), or constant",
    )
    s.add_argument("--decay-frac", type=float, default=0.2, help="WSD final decay fraction")
    s.add_argument("--min-lr-ratio", type=float, default=0.1, help="minimum LR / peak LR")
    s.add_argument(
        "--warmup-steps", type=int, default=-1, help="warmup steps (-1 = max(1, steps // 20))"
    )
    s.add_argument("--weight-decay", type=float, default=0.1)
    s.add_argument("--grad-clip", type=float, default=1.0)
    s.add_argument("--z-loss", type=float, default=0.0, help="auxiliary logit z-loss weight")
    s.add_argument(
        "--max-train-eval-batches",
        type=int,
        default=0,
        help="cap train-split eval batches under --final (0 = all)",
    )
    s.add_argument(
        "--preset",
        choices=["none", *list_presets()],
        default="none",
        help="lab pipeline preset from `minigpt pipeline matrix` (e.g. qwen4, kimi_k3, "
        "deepseek_v4, glm5, gemma4, minimax, speedrun)",
    )
    s.add_argument(
        "--tick",
        action="append",
        default=[],
        help="tick on a matrix technique (repeatable: e.g. --tick gdn_qsa --tick nvfp4 --tick moe)",
    )
    s.add_argument(
        "--untick",
        action="append",
        default=[],
        help="untick a matrix technique back to off/default (repeatable: e.g. --untick moe)",
    )
    add_arch_args(s)
    add_optim_arg(s)
    s.set_defaults(func=cmd_pretrain)

    s = sub.add_parser("pretrain-eval", help="val-half and test-half loss of a checkpoint")
    s.add_argument("--checkpoint", default=str(PRETRAIN_CKPT))
    s.add_argument("--batch-size", type=int, default=32)
    s.set_defaults(func=cmd_pretrain_eval)

    s = sub.add_parser("pretrain-compare", help="pre-registered variant comparison on test half")
    s.add_argument("--dir", default="docs/pretrain-regularization")
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=cmd_pretrain_compare)

    s = sub.add_parser("finetune-cls", help="spam classifier via head swap")
    s.add_argument("--base", default=str(PRETRAIN_CKPT))
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--max-length", type=int, default=96)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_finetune_cls)

    s = sub.add_parser("sft", help="instruction-tune on Alpaca 1k or Dolly-15k")
    s.add_argument("--base", default=str(PRETRAIN_CKPT))
    s.add_argument("--dataset", choices=["alpaca", "dolly"], default="alpaca")
    s.add_argument("--out", default=str(SFT_CKPT))
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--grad-accum", type=int, default=1)
    s.add_argument("--weight-decay", type=float, default=0.01)
    s.add_argument("--lr-schedule", choices=["constant", "cosine", "wsd"], default="constant")
    s.add_argument("--bf16", action="store_true")
    s.add_argument("--select-best", action="store_true", help="keep lowest held-out val epoch")
    s.add_argument("--compile", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    add_optim_arg(s)
    s.set_defaults(func=cmd_sft)

    s = sub.add_parser("dpo", help="DPO on SFT-generated preference pairs")
    s.add_argument("--pairs", type=int, default=300)
    s.add_argument("--beta", type=float, default=0.1)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--lr", type=float, default=1e-5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(DPO_CKPT))
    s.add_argument(
        "--nll-alpha",
        type=float,
        default=0.0,
        help="weight of the length-normalised NLL on chosen responses (Llama 3 uses 0.2)",
    )
    s.add_argument(
        "--pairs-file",
        default="runs/dpo/pairs.json",
        help="reused if present, so runs differing only in beta train on identical pairs",
    )
    s.set_defaults(func=cmd_dpo)

    s = sub.add_parser("opd", help="distil a teacher into a smaller student, on-policy")
    s.add_argument(
        "--teacher",
        action="append",
        help="OP=PATH (one teacher per op) or PATH (one teacher for every op); repeatable; "
        f"default {GRPO_CKPT}",
    )
    s.add_argument("--student", default=str(REASON_SFT_CKPT), help="student init checkpoint")
    s.add_argument(
        "--student-config",
        default=None,
        help="d_model,num_layers,num_heads: random-init student of this size instead of --student",
    )
    s.add_argument("--steps", type=int, default=100)
    s.add_argument("--batch-size", type=int, default=8, help="tasks per step")
    s.add_argument("--group", type=int, default=1, help="completions per task")
    s.add_argument("--digits", type=int, default=3, help="operands have 1..digits digits")
    s.add_argument("--max-new-tokens", type=int, default=64)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument(
        "--kl",
        choices=["reverse", "forward"],
        default="reverse",
        help="reverse is mode-seeking, forward is mode-covering",
    )
    s.add_argument(
        "--off-policy",
        action="store_true",
        help="baseline: the teacher samples and the student does SFT on those samples",
    )
    s.add_argument("--temperature", type=float, default=1.0, help="sampler's; 0 = greedy")
    s.add_argument("--eval-every", type=int, default=25)
    s.add_argument("--eval-tasks", type=int, default=64)
    s.add_argument("--seed", type=int, default=0)
    add_ops_arg(s)
    s.add_argument(
        "--estimator",
        choices=["full", "token"],
        default="full",
        help="on-policy loss: full-vocabulary KL, or the sampled token's clipped log-ratio as a "
        "policy-gradient reward (Kimi K3 / GLM-5 / Nemotron 3 Ultra); ignores --kl",
    )
    s.add_argument("--r-max", type=float, default=5.0, help="--estimator token: reward clip")
    s.add_argument("--out", default=None, help=f"default {OPD_CKPT} ({OPD_OFF_POLICY_CKPT} off)")
    s.add_argument(
        "--patience",
        type=int,
        default=0,
        help="stop after this many consecutive evals without a new best greedy accuracy (0 = off)",
    )
    add_optim_arg(s)
    s.set_defaults(func=cmd_opd)

    s = sub.add_parser("cai-data", help="Constitutional AI data: SL revisions or RLAIF pairs")
    s.add_argument("--stage", choices=["sl", "rl"], required=True)
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--max-new-tokens", type=int, default=64)
    s.add_argument("--out", default=None, help="default runs/cai/sl.json or runs/cai/pairs.json")
    s.add_argument("--seed", type=int, default=0)
    add_cai_args(s)
    s.set_defaults(func=cmd_cai_data)

    s = sub.add_parser("cai-train", help="SFT on revisions (sl) or DPO on AI pairs (rl)")
    s.add_argument("--stage", choices=["sl", "rl"], required=True)
    s.add_argument("--epochs", type=int, default=None, help="default 3 (sl) or 2 (rl)")
    s.add_argument("--lr", type=float, default=None, help="default 1e-4 (sl) or 1e-5 (rl)")
    s.add_argument("--batch-size", type=int, default=8, help="sl only; rl uses the DPO default")
    s.add_argument("--beta", type=float, default=0.1, help="rl only")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_cai_train)

    s = sub.add_parser("cai-eval", help="judge scores held-out prompts for principle adherence")
    s.add_argument(
        "--checkpoints",
        default=None,
        help="comma-separated name=path list (default: sft, cai_sl, cai_rl)",
    )
    add_cai_args(s)
    s.set_defaults(func=cmd_cai_eval)

    s = sub.add_parser("reward-model", help="train a Bradley-Terry reward model (RLHF step 1)")
    s.add_argument("--sft", default=str(REASON_SFT_CKPT), help="policy that writes the samples")
    s.add_argument("--tasks", type=int, default=800, help="prompts to sample for")
    s.add_argument("--k", type=int, default=4, help="completions per prompt; one pair per prompt")
    s.add_argument("--max-digits", type=int, default=3, help="operands have 1..max-digits digits")
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--epochs", type=int, default=4)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--lr", type=float, default=3e-5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(RM_CKPT))
    s.set_defaults(func=cmd_reward_model)

    s = sub.add_parser("ppo", help="PPO against the reward model (RLHF step 2)")
    s.add_argument("--sft", default=str(REASON_SFT_CKPT), help="initial policy and KL reference")
    s.add_argument("--rm", default=str(RM_CKPT))
    s.add_argument("--steps", type=int, default=150)
    s.add_argument("--tasks-per-step", type=int, default=8)
    s.add_argument("--samples-per-task", type=int, default=8)
    s.add_argument("--max-digits", type=int, default=3, help="operands have 1..max-digits digits")
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--beta", type=float, default=0.02, help="KL penalty to the SFT policy")
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--ppo-epochs", type=int, default=2, help="passes over each rollout batch")
    s.add_argument("--minibatch-size", type=int, default=16)
    s.add_argument("--log-every", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(PPO_CKPT))
    s.set_defaults(func=cmd_ppo)

    s = sub.add_parser("eval", help="perplexity + EM + token F1 + judge (mock or Ollama), weighted")
    s.add_argument(
        "--n",
        type=int,
        default=DEFAULT_EVAL_N,
        help="held-out Alpaca rows for F1 and judge (100 = all held-out rows)",
    )
    s.add_argument("--w-ppl", type=float, default=1.0)
    s.add_argument("--w-em", type=float, default=1.0)
    s.add_argument("--w-f1", type=float, default=1.0)
    s.add_argument(
        "--w-judge",
        type=float,
        default=None,
        help="default 0 for the mock judge (ROUGE-L duplicates token F1), 1 for --judge ollama",
    )
    s.add_argument("--judge", choices=["mock", "ollama"], default="mock")
    s.add_argument("--judge-url", default="http://localhost:11434", help="Ollama server")
    s.add_argument("--judge-model", default="qwen3.6:27b-ctx4k")
    s.add_argument(
        "--checkpoints",
        default=None,
        help="comma-separated name=path list (default: pretrain, sft, dpo)",
    )
    s.add_argument(
        "--paired-vs",
        default=None,
        help="checkpoint name to subtract: paired bootstrap CI of per-row token F1 for the "
        "others, Holm-adjusted across them",
    )
    s.add_argument("--rows-out", default=None, help="write per-row token F1 and responses (JSON)")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("reason-pretrain", help="pretrain a tiny GPT on bare equations a+b=c")
    s.add_argument("--name", default="reason_pretrain", help="checkpoint goes to runs/<name>")
    s.add_argument("--steps", type=int, default=1500)
    s.add_argument("--corpus-size", type=int, default=50000, help="equations (digits 1-4)")
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--context-length", type=int, default=128)
    s.add_argument("--d-model", type=int, default=128)
    s.add_argument("--num-layers", type=int, default=4)
    s.add_argument("--num-heads", type=int, default=4)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--eval-interval", type=int, default=250)
    s.add_argument("--seed", type=int, default=0)
    add_ops_arg(s)
    add_arch_args(s)
    add_optim_arg(s)
    s.set_defaults(func=cmd_reason_pretrain)

    s = sub.add_parser("reason-sft", help="cold-start SFT on reference chain-of-thought traces")
    s.add_argument("--base", default=str(REASON_PRETRAIN_CKPT))
    s.add_argument("--n", type=int, default=20000, help="traces")
    s.add_argument("--max-digits", type=int, default=3)
    s.add_argument("--min-digits", type=int, default=1)
    s.add_argument(
        "--efforts",
        type=parse_efforts,
        default=(),
        help="comma list of effort levels, e.g. 1,9: each trace gets a random `e<b>:` prefix",
    )
    s.add_argument(
        "--nothink-frac",
        type=float,
        default=0.0,
        help="share of traces with an empty think block, independent of the effort level",
    )
    s.add_argument(
        "--chain",
        choices=["think", "tool"],
        default=None,
        help="train on chains a+b-c: `think` = no-tool column traces, `tool` = scripted "
        "calculator calls (observations masked); --ops and --efforts are ignored",
    )
    s.add_argument(
        "--direct-frac",
        type=float,
        default=0.0,
        help="with --chain tool: share of the easy traces answered directly, with no call",
    )
    s.add_argument(
        "--easy-frac",
        type=float,
        default=0.0,
        help="with --chain: share of tasks that are easy 1-digit `a+b` (one call, or none)",
    )
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--seed", type=int, default=0)
    add_ops_arg(s)
    s.add_argument("--out", default=str(REASON_SFT_CKPT))
    add_optim_arg(s)
    add_lora_args(s)
    s.set_defaults(func=cmd_reason_sft)

    s = sub.add_parser("reason-eval", help="greedy accuracy / format / length, 1-5 digits")
    s.add_argument("--checkpoint", default=str(REASON_SFT_CKPT))
    add_ops_arg(s)
    s.add_argument("--n", type=int, default=50, help="tasks per digit count")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--pass-k",
        type=int,
        default=0,
        help="also print pass@k and pass^k (1-3 digits, k samples at T=1)",
    )
    s.add_argument("--efforts", type=parse_efforts, default=(), help="comma list, e.g. 1,9")
    s.add_argument(
        "--chain",
        choices=["think", "tool"],
        default=None,
        help="score chains a+b-c (--n per digit count in --min-digits..--max-digits, at most "
        "200) with the calculator tool (`tool`) or without (`think`)",
    )
    s.add_argument("--min-digits", type=int, default=2, help="with --chain")
    s.add_argument("--easy", action="store_true", help="with --chain: also score --n easy tasks")
    s.add_argument("--max-digits", type=int, default=3, help="with --chain")
    s.set_defaults(func=cmd_reason_eval)

    s = sub.add_parser("grpo", help="GRPO on verifiable addition from the reasoning SFT model")
    add_grpo_args(s, GRPO_CKPT)
    s.add_argument("--prm", default=None, help="add --prm-weight x P(every step right) to reward")
    s.add_argument("--prm-weight", type=float, default=1.0)
    s.add_argument(
        "--chain",
        choices=["think", "tool"],
        default=None,
        help="multi-turn tool-use RL on chains a+b-c (`think`: the no-tool control); reward at "
        "the episode end; use --max-new-tokens 110 and --min-digits/--max-digits; only "
        "--steps/--tasks/--group/--lr/--beta/--clip-eps/--mu/--loss-agg/--no-std-norm/--optimizer "
        "apply",
    )
    s.add_argument("--call-cost", type=float, default=0.02, help="--chain: reward cost per call")
    s.add_argument(
        "--easy-frac",
        type=float,
        default=0.0,
        help="--chain: share of easy 1-digit `a+b` tasks in training; they are also evaluated",
    )
    s.add_argument(
        "--call-bonus", type=float, default=0.0, help="--chain: pay per well-formed call (hackable)"
    )
    s.set_defaults(func=cmd_grpo)

    s = sub.add_parser("hack-demo", help="GRPO against a hackable grader + CoT monitor")
    add_grpo_args(s, HACK_CKPT)
    s.set_defaults(func=cmd_hack_demo)

    s = sub.add_parser("guard", help="constitutional classifiers: input/output/probe/cascade")
    s.add_argument("--policy", default="runs/guard_policy/ckpt.pt", help="trained here if missing")
    s.add_argument("--policy-n", type=int, default=40000, help="policy SFT traces")
    s.add_argument("--policy-epochs", type=int, default=6)
    s.add_argument("--seeds", default="0,1,2,3", help="classifier and probe seeds")
    s.add_argument("--n-train", type=int, default=4000, help="guard training exchanges per seed")
    s.add_argument("--epochs", type=int, default=8, help="classifier epochs")
    s.add_argument("--eval-n", type=int, default=200, help="exchanges per held-out set")
    s.add_argument("--out", default="runs/guard/results.json")
    s.set_defaults(func=cmd_guard)

    s = sub.add_parser("reason-rft", help="rejection-sampling fine-tuning / expert iteration")
    s.add_argument("--base", default=str(REASON_SFT_CKPT), help="the model that is fine-tuned")
    s.add_argument(
        "--sampler",
        action="append",
        help="sample from this model instead (1 round): OP=PATH or PATH, repeatable like "
        "opd --teacher",
    )
    s.add_argument("--select", choices=["verifier", "rm"], default="verifier")
    s.add_argument("--rm", default=None, help="reward model checkpoint for --select rm")
    s.add_argument("--rounds", type=int, default=1, help="the best round seeds the next")
    s.add_argument("--tasks", type=int, default=2000, help="tasks sampled per round")
    s.add_argument("--k", type=int, default=8, help="completions per task")
    s.add_argument("--keep", type=int, default=2, help="distinct completions kept per task")
    s.add_argument("--min-digits", type=int, default=1)
    s.add_argument("--max-digits", type=int, default=3)
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--lr", type=float, default=5e-5)
    s.add_argument("--eval-n", type=int, default=50, help="fixed tasks per digit count")
    s.add_argument("--seed", type=int, default=0)
    add_ops_arg(s)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_reason_rft)

    s = sub.add_parser("reason-dpo", help="DPO on (correct, incorrect) pairs of own samples")
    s.add_argument("--base", default=str(REASON_SFT_CKPT), help="policy and DPO reference")
    s.add_argument("--tasks", type=int, default=2000, help="tasks sampled")
    s.add_argument("--k", type=int, default=8, help="completions per task")
    s.add_argument("--min-digits", type=int, default=1)
    s.add_argument("--max-digits", type=int, default=3)
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--beta", type=float, default=0.1)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--lr", type=float, default=1e-5)
    s.add_argument("--nll-alpha", type=float, default=0.2, help="Llama 3 uses 0.2")
    s.add_argument("--eval-n", type=int, default=50, help="fixed tasks per digit count")
    s.add_argument("--seed", type=int, default=0)
    add_ops_arg(s)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_reason_dpo)

    s = sub.add_parser("prm", help="train a process and an outcome reward model on own samples")
    s.add_argument("--sft", default=str(REASON_SFT_CKPT), help="policy that writes the samples")
    s.add_argument("--tasks", type=int, default=3000, help="tasks sampled")
    s.add_argument("--k", type=int, default=4, help="completions per task")
    s.add_argument("--min-digits", type=int, default=1)
    s.add_argument("--max-digits", type=int, default=3)
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--seed", type=int, default=0, help="head init and batch order")
    s.add_argument("--data-seed", type=int, default=1234, help="task draw and sampling")
    s.add_argument("--samples", default=None, help="sample cache; default <out>/samples.json")
    add_ops_arg(s)
    s.add_argument("--out", default="runs/prm", help="directory for prm.pt and orm.pt")
    s.set_defaults(func=cmd_prm)

    s = sub.add_parser("best-of-n", help="select among N samples: random, vote, ORM, PRM")
    s.add_argument("--policy", default=str(REASON_SFT_CKPT))
    s.add_argument("--prm", default="runs/prm/prm.pt")
    s.add_argument("--orm", default="runs/prm/orm.pt")
    s.add_argument("--ns", default="1,4,16", help="comma list; samples max(ns) per task")
    s.add_argument("--n-per-digit", type=int, default=200, help="held-out tasks per digit count")
    s.add_argument("--max-digits", type=int, default=3)
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=7, help="held-out tasks and their samples")
    s.add_argument("--samples", default="runs/prm/eval_samples.json", help="sample cache")
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=cmd_best_of_n)

    s = sub.add_parser("merge", help="task arithmetic: base + L * sum(expert - base)")
    s.add_argument("--base", required=True, help="checkpoint the experts were fine-tuned from")
    s.add_argument("--expert", action="append", required=True, help="repeatable")
    s.add_argument("--scale", type=float, default=None, help="L; default 1/n (average the deltas)")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_merge)

    s = sub.add_parser("generate", help="sample text")
    s.add_argument("--prompt", default="ROMEO:")
    s.add_argument("--checkpoint", default=str(PRETRAIN_CKPT))
    s.add_argument("--max-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=40)
    s.add_argument("--top-p", type=float, default=None, help="nucleus sampling probability")
    s.add_argument(
        "--repetition-penalty", type=float, default=1.0, help="CTRL repetition penalty (> 1.0)"
    )
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--chat",
        action="store_true",
        help="wrap --prompt in the instruction template, stop at <|endoftext|>, print the reply",
    )
    s.add_argument(
        "--speculative",
        action="store_true",
        help="speculative decoding with the checkpoint's MTP heads (needs mtp_depth > 0)",
    )
    s.add_argument(
        "--draft-depth", type=int, default=None, help="MTP heads to draft with (default: all)"
    )
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("benchmark", help="zero-shot multiple-choice accuracy with standard errors")
    s.add_argument("--checkpoint", default=str(PRETRAIN_CKPT))
    s.add_argument("--tasks", default=",".join(BENCHMARKS), help="comma-separated subset")
    s.add_argument("--limit", type=int, default=0, help="first N rows per task (0 = all)")
    s.add_argument("--json-out", default=None, help="write results and per-row hits as JSON")
    s.set_defaults(func=cmd_benchmark)
    s = sub.add_parser("data-clean", help="dedup/filter JSONL and check benchmark contamination")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--report", required=True)
    s.add_argument("--reference", default=None)
    s.add_argument("--field", default="text")
    s.add_argument("--min-chars", type=int, default=20)
    s.add_argument("--jaccard", type=float, default=0.8)
    s.add_argument("--ngram", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_data_clean)

    s = sub.add_parser("benchmark-compare", help="paired differences of two benchmark JSON files")
    s.add_argument("--baseline", required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=cmd_benchmark_compare)

    s = sub.add_parser(
        "score-text", help="score every token of a fixed UTF-8 text in bits per byte"
    )
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--text", required=True)
    s.add_argument("--context-length", type=int, default=0, help="0 = checkpoint context length")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--arm", default="baseline")
    s.add_argument("--seed", type=int, default=0, help="training seed recorded in the result")
    s.add_argument("--json-out", default=None)
    s.add_argument("--ledger", default=None, help="append the score to this JSONL file")
    s.set_defaults(func=cmd_score_text)

    s = sub.add_parser("leaderboard-add", help="append a keep/discard/crash record to the ledger")
    s.add_argument("--record", required=True, help="JSON result, including status, arm and commit")
    s.add_argument("--ledger", required=True)
    s.set_defaults(func=cmd_leaderboard_add)

    s = sub.add_parser("coding-sft", help="SFT on canonical solutions of coding tasks")
    s.add_argument("--base", default=str(REASON_PRETRAIN_CKPT), help="a reason-pretrain checkpoint")
    s.add_argument("--n", type=int, default=2000, help="training-split tasks")
    s.add_argument("--epochs", type=int, default=4)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--seed", type=int, default=0)
    add_optim_arg(s)
    s.add_argument("--out", default=str(CODING_SFT_CKPT))
    s.set_defaults(func=cmd_coding_sft)

    s = sub.add_parser("coding-grpo", help="GRPO on coding tasks with a sandboxed test reward")
    s.add_argument("--base", default=str(CODING_SFT_CKPT))
    s.add_argument("--steps", type=int, default=200)
    s.add_argument("--tasks", type=int, default=8, help="tasks sampled per step (B)")
    s.add_argument("--group", type=int, default=8, help="completions per task (G)")
    s.add_argument("--max-new-tokens", type=int, default=48)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--beta", type=float, default=0.04, help="weight of the KL to the SFT model")
    s.add_argument("--clip-eps", type=float, default=0.2)
    s.add_argument("--mu", type=int, default=1, help="inner optimizer steps per batch")
    s.add_argument("--no-std-norm", action="store_true", help="no group std division (Dr. GRPO)")
    s.add_argument(
        "--loss-agg",
        choices=["seq-mean", "token-sum", "token-mean", "group-mean"],
        default="seq-mean",
    )
    s.add_argument(
        "--reward-mode",
        choices=REWARD_MODES,
        default="hidden",
        help="hidden: public + hidden tests; proxy: the one public example (hackable); "
        "proxy_guard: the public example and the independent guard set",
    )
    s.add_argument("--workers", type=int, default=4, help="parallel sandbox runs")
    s.add_argument("--eval-per-task", type=int, default=15, help="held-out variants per task")
    s.add_argument("--log-every", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    add_optim_arg(s)
    s.add_argument("--out", default=str(CODING_GRPO_CKPT))
    s.set_defaults(func=cmd_coding_grpo)

    s = sub.add_parser("coding-eval", help="greedy held-out pass rate, graded in the sandbox")
    s.add_argument("--checkpoint", default=str(CODING_SFT_CKPT))
    s.add_argument("--split", choices=["train", "heldout"], default="heldout")
    s.add_argument("--per-task", type=int, default=15, help="variants per (family, parameter)")
    s.add_argument("--max-new-tokens", type=int, default=48)
    s.add_argument("--workers", type=int, default=4, help="parallel sandbox runs")
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=cmd_coding_eval)

    s = sub.add_parser(
        "experiment",
        help="automated experiment loop: init, calibrate, run, report, finalize "
        "(its --tokenizer replaces the one before the command)",
    )
    experiment.add_commands(s.add_subparsers(dest="experiment_command", required=True))
    s.set_defaults(func=cmd_experiment)

    s = sub.add_parser(
        "qsa-distill",
        help="Qwen 4 Stage 2a/2b: upgrade dense/gdn checkpoint to QSA, distill indexer by KL, "
        "and optionally run sparse adaptation + KV-cache QAT",
    )
    s.add_argument("--init", required=True, help="dense/gdn/qsa/gdn_qsa checkpoint to upgrade")
    s.add_argument("--name", default="qsa_distill")
    s.add_argument("--corpus", choices=CORPUS_NAMES, default="tinyshakespeare")
    s.add_argument("--indexer-steps", type=int, default=200)
    s.add_argument("--indexer-lr", type=float, default=1e-3)
    s.add_argument("--sparse-steps", type=int, default=0, help=">0 runs Stage 2b sparse adaptation")
    s.add_argument("--sparse-lr", type=float, default=3e-4)
    s.add_argument("--qsa-block", type=int, default=4)
    s.add_argument("--qsa-topk", type=int, default=16)
    s.add_argument("--qsa-window", type=int, default=8)
    s.add_argument("--qsa-index-heads", type=int, default=4)
    s.add_argument("--qsa-index-dim", type=int, default=32)
    s.add_argument("--qsa-indexer-fp8", action="store_true")
    s.add_argument("--qsa-kl-weight", type=float, default=0.05)
    s.add_argument("--kv-cache-quant", choices=["none", "fp8", "nvfp4"], default="none")
    s.add_argument("--rope-theta", type=float, default=0.0, help="0 = keep checkpoint value")
    s.add_argument("--context-length", type=int, default=0, help="0 = keep checkpoint value")
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--grad-accum", type=int, default=1)
    s.add_argument("--eval-interval", type=int, default=50)
    s.add_argument("--bf16", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    add_optim_arg(s)
    s.set_defaults(func=cmd_qsa_distill)

    s = sub.add_parser(
        "qwen4-pipeline",
        help="run the 3-stage Qwen 4 training pipeline: pretrain -> QSA indexer KL distill -> "
        "sparse adaptation + NVFP4/FP8 KV-cache QAT",
    )
    s.add_argument("--name", default="qwen4")
    s.add_argument("--corpus", choices=CORPUS_NAMES, default="tinyshakespeare")
    s.add_argument("--d-model", type=int, default=256)
    s.add_argument("--num-layers", type=int, default=4)
    s.add_argument("--num-heads", type=int, default=4)
    s.add_argument("--context-length", type=int, default=256)
    s.add_argument("--attn-type", choices=["gdn_qsa", "qsa"], default="gdn_qsa")
    s.add_argument("--hc-streams", type=int, default=4)
    s.add_argument("--n-experts", type=int, default=8)
    s.add_argument("--ngram-buckets", type=int, default=2048)
    s.add_argument("--ngram-gated", action=argparse.BooleanOptionalAction, default=True)
    s.add_argument("--mtp-depth", type=int, default=1)
    s.add_argument("--qsa-block", type=int, default=4)
    s.add_argument("--qsa-topk", type=int, default=16)
    s.add_argument("--qsa-window", type=int, default=8)
    s.add_argument("--qsa-index-heads", type=int, default=4)
    s.add_argument("--qsa-index-dim", type=int, default=32)
    s.add_argument("--qsa-indexer-fp8", action="store_true")
    s.add_argument("--qsa-kl-weight", type=float, default=0.05)
    s.add_argument("--kv-cache-quant", choices=["none", "fp8", "nvfp4"], default="nvfp4")
    s.add_argument("--pretrain-steps", type=int, default=200)
    s.add_argument("--indexer-steps", type=int, default=50)
    s.add_argument("--sparse-steps", type=int, default=100)
    s.add_argument("--pretrain-lr", type=float, default=1e-3)
    s.add_argument("--indexer-lr", type=float, default=1e-3)
    s.add_argument("--sparse-lr", type=float, default=3e-4)
    s.add_argument("--lr-schedule", choices=["wsd", "cosine", "constant"], default="wsd")
    s.add_argument("--decay-frac", type=float, default=0.2)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--grad-accum", type=int, default=1)
    s.add_argument("--eval-interval", type=int, default=50)
    s.add_argument("--bf16", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--optimizer", choices=["adamw", "muon"], default="muon")
    s.set_defaults(func=cmd_qwen4_pipeline)

    p_pipe = sub.add_parser(
        "pipeline",
        help="Lab x Technique training pipeline matrix: inspect (matrix, show) or execute (run)",
    )
    pipe_sub = p_pipe.add_subparsers(dest="pipeline_command", required=True)

    pm = pipe_sub.add_parser("matrix", help="print the Lab x Technique tick matrix")
    pm.add_argument(
        "--labs",
        default=None,
        help="comma-separated lab presets to display (overrides --group)",
    )
    pm.add_argument(
        "--group",
        choices=["all", *LAB_GROUPS],
        default="frontier",
        help="preset group when --labs is omitted (default: frontier; use 'all' for all 25 models)",
    )
    pm.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    pm.set_defaults(func=cmd_pipeline)

    def _add_pipeline_spec_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--preset",
            choices=list_presets(),
            default="qwen4",
            help="starting lab preset from the matrix",
        )
        parser.add_argument(
            "--tick",
            action="append",
            default=[],
            help="tick a technique on (e.g. --tick gdn_qsa --tick attnres --tick nvfp4)",
        )
        parser.add_argument(
            "--untick",
            action="append",
            default=[],
            help="untick a technique off (e.g. --untick moe --untick weight_qat)",
        )
        parser.add_argument("--d-model", type=int, default=256)
        parser.add_argument("--num-layers", type=int, default=4)
        parser.add_argument("--num-heads", type=int, default=4)
        parser.add_argument("--context-length", type=int, default=256)
        parser.add_argument("--hc-streams", type=int, default=4)
        parser.add_argument("--n-experts", type=int, default=8)
        parser.add_argument("--ngram-buckets", type=int, default=2048)
        parser.add_argument("--mtp-depth", type=int, default=1)
        parser.add_argument("--qsa-block", type=int, default=4)
        parser.add_argument("--qsa-topk", type=int, default=16)
        parser.add_argument("--qsa-window", type=int, default=8)
        parser.add_argument("--qsa-index-heads", type=int, default=4)
        parser.add_argument("--qsa-index-dim", type=int, default=32)
        parser.add_argument("--qsa-indexer-fp8", action="store_true")
        parser.add_argument("--qsa-kl-weight", type=float, default=0.05)

    ps = pipe_sub.add_parser("show", help="show resolved techniques, GPTConfig, and stage plan")
    _add_pipeline_spec_args(ps)
    ps.add_argument("--vocab-size", type=int, default=1024)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_pipeline)

    pr = pipe_sub.add_parser("run", help="run all ticked stages of the selected lab pipeline")
    _add_pipeline_spec_args(pr)
    pr.add_argument("--name", default=None, help="run directory under runs/ (default: preset name)")
    pr.add_argument("--corpus", choices=CORPUS_NAMES, default="tinyshakespeare")
    pr.add_argument("--pretrain-steps", type=int, default=200)
    pr.add_argument("--indexer-steps", type=int, default=50)
    pr.add_argument("--midtrain-steps", type=int, default=100)
    pr.add_argument("--pretrain-lr", type=float, default=1e-3)
    pr.add_argument("--indexer-lr", type=float, default=1e-3)
    pr.add_argument("--midtrain-lr", type=float, default=3e-4)
    pr.add_argument("--decay-frac", type=float, default=0.2)
    pr.add_argument("--batch-size", type=int, default=16)
    pr.add_argument("--grad-accum", type=int, default=1)
    pr.add_argument("--eval-interval", type=int, default=50)
    pr.add_argument("--bf16", action="store_true")
    pr.add_argument("--seed", type=int, default=0)
    pr.set_defaults(func=cmd_pipeline)

    return p


def main(argv: list[str] | None = None) -> None:
    global TOKENIZER_PATH
    args = build_parser().parse_args(argv)
    apply_depth(args)
    TOKENIZER_PATH = Path(args.tokenizer)
    if args.command == "pretrain":
        distributed.init_distributed()
        try:
            args.func(args)
        finally:
            distributed.destroy_distributed()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
