"""Lightweight CLI argument parser for miniLLM (zero PyTorch import at parse time).

Subcommand handlers live in `minillm.cli.app` and are imported lazily on dispatch so
`minillm --help` starts instantly.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from minillm.eval import experiment
from minillm.models.config import LLMConfig

# Static choices kept here so argument parsing stays lightweight.
BENCHMARKS = ("arc_easy", "piqa", "openbookqa", "hellaswag")
REWARD_MODES = ("hidden", "proxy", "proxy_guard")
OPS = ("+", "-")
DEFAULT_EVAL_N = 50
PRESET_NAMES = (
    "baseline",
    "qwen3",
    "qwen35",
    "qwen4",
    "deepseek_v3",
    "deepseek_v4",
    "kimi_k2",
    "kimi_k3",
    "glm5",
    "glm54_loop",
    "minimax",
    "seed_dapo",
    "step35",
    "hunyuan4",
    "ernie5",
    "gemma4",
    "llama4",
    "gpt_oss",
    "claude_cai",
    "olmo_hybrid",
    "mistral_magistral",
    "nemotron3",
    "bitnet",
    "diff_transformer",
    "speedrun",
)
LAB_GROUP_NAMES = ("chinese", "frontier", "research", "western")


def parse_ops(text: str) -> tuple[str, ...]:
    """`--ops` value: comma-separated operators, e.g. `+` or `+,-`."""
    ops = tuple(dict.fromkeys(text.split(",")))
    if any(op not in OPS for op in ops):
        raise argparse.ArgumentTypeError(f"--ops: comma list of {','.join(OPS)}, got {text!r}")
    return ops


def parse_efforts(s: str) -> tuple[int, ...]:
    """`--efforts 1,9` -> (1, 9); the empty string means no effort conditioning."""
    return tuple(int(x) for x in s.split(",")) if s else ()


def parse_floats(s: str) -> tuple[float, ...]:
    """`--budget-tau 1.5,1.0` -> (1.5, 1.0); the empty string means off."""
    return tuple(float(x) for x in s.split(",")) if s else ()


def _lazy(cmd_name: str) -> Callable[[argparse.Namespace], None]:
    """Return a lazy dispatcher that imports `minillm.cli.app.<cmd_name>` only when run."""

    def _dispatch(args: argparse.Namespace) -> None:
        from minillm.cli import app

        getattr(app, cmd_name)(args)

    _dispatch.__name__ = cmd_name
    return _dispatch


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


CORPUS_NAMES = ("tinyshakespeare", "tinystories", "chatmix")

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
        default = getattr(LLMConfig, name)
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


def add_cai_args(s: argparse.ArgumentParser) -> None:
    """Constitution, prompts and judge options shared by `cai-data` and `cai-eval`."""
    s.add_argument("--constitution", default="docs/cai/constitution.md")
    s.add_argument("--prompts", default="docs/cai/prompts.json")
    s.add_argument("--heldout", type=int, default=CAI_HELDOUT, help="last N prompts: cai-eval set")
    s.add_argument("--judge-url", default="http://localhost:11434", help="Ollama server")
    s.add_argument("--judge-model", default="qwen3.6:27b-ctx4k")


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="minillm",
        description="miniLLM: modular LLM training & RL lab from scratch.",
    )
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
    s.set_defaults(func=_lazy("cmd_data"))

    s = sub.add_parser("train-tokenizer", help="train byte-level BPE")
    s.add_argument("--corpus", default=None, help="text file (default: tiny-Shakespeare)")
    s.add_argument("--vocab-size", type=int, default=1024)
    s.add_argument(
        "--sample-chars", type=int, default=0, help="train on the first N characters (0 = all)"
    )
    s.add_argument("--out", default=str(TOKENIZER_PATH))
    s.set_defaults(func=_lazy("cmd_train_tokenizer"))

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
        choices=["none", *PRESET_NAMES],
        default="none",
        help="lab pipeline preset from `minillm pipeline matrix` (e.g. qwen4, kimi_k3, "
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
    s.set_defaults(func=_lazy("cmd_pretrain"))

    s = sub.add_parser("pretrain-eval", help="val-half and test-half loss of a checkpoint")
    s.add_argument("--checkpoint", default=str(PRETRAIN_CKPT))
    s.add_argument("--batch-size", type=int, default=32)
    s.set_defaults(func=_lazy("cmd_pretrain_eval"))

    s = sub.add_parser("pretrain-compare", help="pre-registered variant comparison on test half")
    s.add_argument("--dir", default="docs/pretrain-regularization")
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=_lazy("cmd_pretrain_compare"))

    s = sub.add_parser("finetune-cls", help="spam classifier via head swap")
    s.add_argument("--base", default=str(PRETRAIN_CKPT))
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--max-length", type=int, default=96)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_lazy("cmd_finetune_cls"))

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
    s.set_defaults(func=_lazy("cmd_sft"))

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
    s.set_defaults(func=_lazy("cmd_dpo"))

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
    s.set_defaults(func=_lazy("cmd_opd"))

    s = sub.add_parser("cai-data", help="Constitutional AI data: SL revisions or RLAIF pairs")
    s.add_argument("--stage", choices=["sl", "rl"], required=True)
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--max-new-tokens", type=int, default=64)
    s.add_argument("--out", default=None, help="default runs/cai/sl.json or runs/cai/pairs.json")
    s.add_argument("--seed", type=int, default=0)
    add_cai_args(s)
    s.set_defaults(func=_lazy("cmd_cai_data"))

    s = sub.add_parser("cai-train", help="SFT on revisions (sl) or DPO on AI pairs (rl)")
    s.add_argument("--stage", choices=["sl", "rl"], required=True)
    s.add_argument("--epochs", type=int, default=None, help="default 3 (sl) or 2 (rl)")
    s.add_argument("--lr", type=float, default=None, help="default 1e-4 (sl) or 1e-5 (rl)")
    s.add_argument("--batch-size", type=int, default=8, help="sl only; rl uses the DPO default")
    s.add_argument("--beta", type=float, default=0.1, help="rl only")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_lazy("cmd_cai_train"))

    s = sub.add_parser("cai-eval", help="judge scores held-out prompts for principle adherence")
    s.add_argument(
        "--checkpoints",
        default=None,
        help="comma-separated name=path list (default: sft, cai_sl, cai_rl)",
    )
    add_cai_args(s)
    s.set_defaults(func=_lazy("cmd_cai_eval"))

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
    s.set_defaults(func=_lazy("cmd_reward_model"))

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
    s.set_defaults(func=_lazy("cmd_ppo"))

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
    s.set_defaults(func=_lazy("cmd_eval"))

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
    s.set_defaults(func=_lazy("cmd_reason_pretrain"))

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
    s.set_defaults(func=_lazy("cmd_reason_sft"))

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
    s.set_defaults(func=_lazy("cmd_reason_eval"))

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
    s.set_defaults(func=_lazy("cmd_grpo"))

    s = sub.add_parser("hack-demo", help="GRPO against a hackable grader + CoT monitor")
    add_grpo_args(s, HACK_CKPT)
    s.set_defaults(func=_lazy("cmd_hack_demo"))

    s = sub.add_parser("guard", help="constitutional classifiers: input/output/probe/cascade")
    s.add_argument("--policy", default="runs/guard_policy/ckpt.pt", help="trained here if missing")
    s.add_argument("--policy-n", type=int, default=40000, help="policy SFT traces")
    s.add_argument("--policy-epochs", type=int, default=6)
    s.add_argument("--seeds", default="0,1,2,3", help="classifier and probe seeds")
    s.add_argument("--n-train", type=int, default=4000, help="guard training exchanges per seed")
    s.add_argument("--epochs", type=int, default=8, help="classifier epochs")
    s.add_argument("--eval-n", type=int, default=200, help="exchanges per held-out set")
    s.add_argument("--out", default="runs/guard/results.json")
    s.set_defaults(func=_lazy("cmd_guard"))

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
    s.set_defaults(func=_lazy("cmd_reason_rft"))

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
    s.set_defaults(func=_lazy("cmd_reason_dpo"))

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
    s.set_defaults(func=_lazy("cmd_prm"))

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
    s.set_defaults(func=_lazy("cmd_best_of_n"))

    s = sub.add_parser("merge", help="task arithmetic: base + L * sum(expert - base)")
    s.add_argument("--base", required=True, help="checkpoint the experts were fine-tuned from")
    s.add_argument("--expert", action="append", required=True, help="repeatable")
    s.add_argument("--scale", type=float, default=None, help="L; default 1/n (average the deltas)")
    s.add_argument("--out", required=True)
    s.set_defaults(func=_lazy("cmd_merge"))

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
    s.set_defaults(func=_lazy("cmd_generate"))

    s = sub.add_parser("benchmark", help="zero-shot multiple-choice accuracy with standard errors")
    s.add_argument("--checkpoint", default=str(PRETRAIN_CKPT))
    s.add_argument("--tasks", default=",".join(BENCHMARKS), help="comma-separated subset")
    s.add_argument("--limit", type=int, default=0, help="first N rows per task (0 = all)")
    s.add_argument("--json-out", default=None, help="write results and per-row hits as JSON")
    s.set_defaults(func=_lazy("cmd_benchmark"))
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
    s.set_defaults(func=_lazy("cmd_data_clean"))

    s = sub.add_parser("benchmark-compare", help="paired differences of two benchmark JSON files")
    s.add_argument("--baseline", required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=_lazy("cmd_benchmark_compare"))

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
    s.set_defaults(func=_lazy("cmd_score_text"))

    s = sub.add_parser("leaderboard-add", help="append a keep/discard/crash record to the ledger")
    s.add_argument("--record", required=True, help="JSON result, including status, arm and commit")
    s.add_argument("--ledger", required=True)
    s.set_defaults(func=_lazy("cmd_leaderboard_add"))

    s = sub.add_parser("coding-sft", help="SFT on canonical solutions of coding tasks")
    s.add_argument("--base", default=str(REASON_PRETRAIN_CKPT), help="a reason-pretrain checkpoint")
    s.add_argument("--n", type=int, default=2000, help="training-split tasks")
    s.add_argument("--epochs", type=int, default=4)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--seed", type=int, default=0)
    add_optim_arg(s)
    s.add_argument("--out", default=str(CODING_SFT_CKPT))
    s.set_defaults(func=_lazy("cmd_coding_sft"))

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
    s.set_defaults(func=_lazy("cmd_coding_grpo"))

    s = sub.add_parser("coding-eval", help="greedy held-out pass rate, graded in the sandbox")
    s.add_argument("--checkpoint", default=str(CODING_SFT_CKPT))
    s.add_argument("--split", choices=["train", "heldout"], default="heldout")
    s.add_argument("--per-task", type=int, default=15, help="variants per (family, parameter)")
    s.add_argument("--max-new-tokens", type=int, default=48)
    s.add_argument("--workers", type=int, default=4, help="parallel sandbox runs")
    s.add_argument("--json-out", default=None)
    s.set_defaults(func=_lazy("cmd_coding_eval"))

    s = sub.add_parser(
        "experiment",
        help="automated experiment loop: init, calibrate, run, report, finalize "
        "(its --tokenizer replaces the one before the command)",
    )
    experiment.add_commands(s.add_subparsers(dest="experiment_command", required=True))
    s.set_defaults(func=_lazy("cmd_experiment"))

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
    s.set_defaults(func=_lazy("cmd_qsa_distill"))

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
    s.set_defaults(func=_lazy("cmd_qwen4_pipeline"))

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
        choices=["all", *LAB_GROUP_NAMES],
        default="frontier",
        help="preset group when --labs is omitted (default: frontier; use 'all' for all 25 models)",
    )
    pm.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    pm.set_defaults(func=_lazy("cmd_pipeline"))

    def _add_pipeline_spec_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--preset",
            choices=PRESET_NAMES,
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

    ps = pipe_sub.add_parser("show", help="show resolved techniques, LLMConfig, and stage plan")
    _add_pipeline_spec_args(ps)
    ps.add_argument("--vocab-size", type=int, default=1024)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=_lazy("cmd_pipeline"))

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
    pr.set_defaults(func=_lazy("cmd_pipeline"))

    return p
