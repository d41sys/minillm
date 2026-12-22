"""miniLLM: modular toy-scale LLM training, architectures, post-training, and evaluation.

Top-level exports are loaded lazily so CLI startup (`minillm --help`) stays instant.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BPETokenizer",
    "LLMConfig",
    "LLMModel",
    "SlidingWindowDataset",
    "create_dataloader",
]


def __getattr__(name: str) -> Any:
    if name == "BPETokenizer":
        from minillm.data.bpe import BPETokenizer

        return BPETokenizer
    if name in ("SlidingWindowDataset", "create_dataloader"):
        from minillm.data import dataset

        return getattr(dataset, name)
    if name in ("LLMConfig", "LLMModel"):
        from minillm.models import model

        return getattr(model, name)
    raise AttributeError(f"module 'minillm' has no attribute {name!r}")
