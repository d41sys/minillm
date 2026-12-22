"""miniLLM command-line interface.

`build_parser` and `main` live in `parser.py` / here so `--help` runs without importing PyTorch.
All subcommand implementations are loaded lazily from `minillm.cli.app`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from minillm.cli.parser import apply_depth, build_parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    apply_depth(args)
    app: Any = importlib.import_module("minillm.cli.app")

    app.TOKENIZER_PATH = Path(args.tokenizer)
    if args.command == "pretrain":
        from minillm.train import distributed

        distributed.init_distributed()
        try:
            args.func(args)
        finally:
            distributed.destroy_distributed()
    else:
        args.func(args)


def __getattr__(name: str) -> Any:
    app = importlib.import_module("minillm.cli.app")
    if name == "app":
        return app
    return getattr(app, name)


__all__ = ["apply_depth", "build_parser", "main"]
