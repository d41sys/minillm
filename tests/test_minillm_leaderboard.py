import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minillm.data.bpe import BPETokenizer
from minillm.eval.leaderboard import append_record, score_text


class Uniform(nn.Module):
    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.vocab = vocab

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.zeros(*x.shape, self.vocab, device=x.device), None


@pytest.mark.parametrize("text", ["abcdefghijk", "世界你好🙂"])
def test_bpb_scores_all_bytes_including_partial_last_window(text: str) -> None:
    tok = BPETokenizer()
    tok.initialize()
    model = Uniform(tok.vocab_size).train()
    r = score_text(model, tok, text, 4, 2, torch.device("cpu"))
    assert r["tokens"] == r["bytes"] == len(text.encode("utf-8"))
    assert r["bpb"] == pytest.approx(math.log2(tok.vocab_size), abs=1e-6)
    assert model.training
    model.eval()
    again = score_text(model, tok, text, 4, 1, torch.device("cpu"))
    assert again["nll"] == pytest.approx(r["nll"], abs=1e-5)
    assert not model.training


def test_ledger_keeps_failures_without_fabricated_scores(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    common = {"arm": "baseline", "seed": 0, "commit": "abc"}
    append_record(path, common | {"status": "crash", "bpb": None, "error": "OOM"})
    good = common | {
        "status": "keep",
        "bpb": 1.25,
        "text_sha256": "text",
        "boundary": "v1",
    }
    append_record(path, good)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["bpb"] is None and rows[1]["bpb"] == 1.25
    with pytest.raises(ValueError, match="finite"):
        append_record(path, good | {"bpb": float("nan")})
    assert len(path.read_text().splitlines()) == 2
