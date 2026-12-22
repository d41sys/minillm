"""Hashed n-gram embedding: determinism, no future leakage, chunk/prefix equality, gradients."""

import pytest
import torch

from minillm.models.ngram import MULTIPLIERS, PRIME, SALTS, NgramEmbedding, hash_rows

VOCAB, D, BUCKETS = 97, 8, 31


def make(buckets: int = BUCKETS) -> NgramEmbedding:
    torch.manual_seed(0)
    return NgramEmbedding(VOCAB, D, buckets)


def py_rows(ids: list[int], multiplier: int, salt: int, buckets: int) -> int:
    h = ids[0] + 1
    for t in ids[1:]:
        h = (h * multiplier + t + 1) % PRIME
    return (h * salt) % buckets


def test_hash_matches_unbounded_integer_arithmetic_even_for_huge_ids() -> None:
    top = 2**31 - 2
    cases = [[0, 0], [1, 2], [top, top], [top, 0, top], [5, top, 7]]
    for ids in cases:
        for buckets in (1, 7, 2**31 - 1):
            order = len(ids) - 2
            cols = [torch.tensor([i], dtype=torch.long) for i in ids]
            got = hash_rows(cols, MULTIPLIERS[order], SALTS[order], buckets)
            assert got.item() == py_rows(ids, MULTIPLIERS[order], SALTS[order], buckets)


def test_forward_is_deterministic_and_collisions_are_shared() -> None:
    ids = torch.randint(0, VOCAB, (2, 12))
    ng = make(buckets=1)  # everything collides into row 0
    out = ng(ids)
    torch.testing.assert_close(out, ng(ids))
    full = ng.bigram.weight[0] + ng.trigram.weight[0]
    torch.testing.assert_close(out[:, 2:], full.expand(2, 10, D))
    ng = make()
    same = torch.tensor([[3, 4, 5, 9, 3, 4, 5]])  # repeated trigram (3,4,5) at t=2 and t=6
    out = ng(same)
    torch.testing.assert_close(out[0, 2], out[0, 6])


def test_early_positions_contribute_zero() -> None:
    ng = make()
    ids = torch.randint(0, VOCAB, (2, 6))
    with torch.no_grad():
        ng.trigram.weight.zero_()
    assert (ng(ids)[:, 0] == 0).all() and (ng(ids)[:, 1:] != 0).any()
    ng = make()
    with torch.no_grad():
        ng.bigram.weight.zero_()
    out = ng(ids)
    assert (out[:, :2] == 0).all() and (out[:, 2:] != 0).any()
    assert (ng(ids[:, :1]) == 0).all() and ng(ids[:, :1]).shape == (2, 1, D)


def test_future_tokens_do_not_change_earlier_outputs() -> None:
    ng = make()
    ids = torch.randint(0, VOCAB, (3, 10))
    other = ids.clone()
    other[:, 6:] = (other[:, 6:] + 1) % VOCAB
    torch.testing.assert_close(ng(ids)[:, :6], ng(other)[:, :6])
    assert not torch.equal(ng(ids)[:, 6:], ng(other)[:, 6:])


@pytest.mark.parametrize("chunks", [[10], [1] * 10, [3, 4, 3], [1, 1, 8], [2, 5, 1, 2]])
def test_chunked_with_prefix_equals_full(chunks: list[int]) -> None:
    ng = make()
    torch.manual_seed(1)
    ids = torch.randint(0, VOCAB, (2, 10))
    parts, start = [], 0
    for n in chunks:
        prefix = ids[:, max(0, start - 2) : start]  # empty at the start, then the last <= 2 ids
        parts.append(ng(ids[:, start : start + n], prefix))
        start += n
    torch.testing.assert_close(torch.cat(parts, dim=1), ng(ids))
    torch.testing.assert_close(ng(ids, ids[:, :0]), ng(ids))  # empty prefix == none


def test_both_tables_receive_gradients() -> None:
    ng = make()
    ids = torch.randint(0, VOCAB, (2, 9))
    ng(ids).square().sum().backward()
    for table in (ng.bigram, ng.trigram):
        grad = table.weight.grad
        assert grad is not None and grad.abs().max() > 0


def test_validation() -> None:
    ng = make()
    ids = torch.zeros(2, 4, dtype=torch.long)
    for args in ((0, D, 4), (VOCAB, 0, 4), (VOCAB, D, 0), (2**31, D, 4)):
        with pytest.raises(ValueError):
            NgramEmbedding(*args)
    with pytest.raises(ValueError, match="integer"):
        ng(ids.float())
    with pytest.raises(ValueError, match="integer"):
        ng(ids.bool())
    with pytest.raises(ValueError, match="integer"):
        ng(ids[0])
    with pytest.raises(ValueError, match="prefix"):
        ng(ids, torch.zeros(2, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="prefix"):
        ng(ids, torch.zeros(3, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="prefix"):
        ng(ids, torch.zeros(2, 2))
    with pytest.raises(ValueError, match="prefix"):
        ng(ids, torch.zeros(2, dtype=torch.long))
    assert ng(ids.int()).shape == (2, 4, D)
