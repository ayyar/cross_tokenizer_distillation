import numpy as np

from ctd.data import (
    corpus_sha256,
    document_split,
    pack_token_stream,
    take_byte_budget,
    utf8_len,
)

DOCS = [f"document {i} " + "x" * (10 * i) for i in range(20)]


def test_split_deterministic_and_disjoint_and_complete():
    t1, h1 = document_split(DOCS, heldout_bytes=200, seed=7)
    t2, h2 = document_split(DOCS, heldout_bytes=200, seed=7)
    assert t1 == t2 and h1 == h2
    assert sorted(t1 + h1) == sorted(DOCS)  # nothing lost, nothing duplicated
    assert not (set(t1) & set(h1))


def test_split_seed_changes_assignment():
    _, h1 = document_split(DOCS, heldout_bytes=200, seed=1)
    _, h2 = document_split(DOCS, heldout_bytes=200, seed=2)
    assert h1 != h2


def test_split_heldout_meets_budget():
    _, h = document_split(DOCS, heldout_bytes=200, seed=0)
    total = sum(utf8_len(d) for d in h)
    assert total >= 200
    # removing the last-added doc would drop below budget
    assert total - utf8_len(h[-1]) < 200


def test_take_byte_budget_prefix_property():
    taken = take_byte_budget(DOCS, budget_bytes=300)
    assert taken == DOCS[: len(taken)]  # strict prefix
    assert sum(utf8_len(d) for d in taken) <= 300
    nxt = DOCS[len(taken)]
    assert sum(utf8_len(d) for d in taken) + utf8_len(nxt) > 300


def test_take_byte_budget_always_takes_one_doc():
    assert take_byte_budget(["oversized doc"], budget_bytes=1) == ["oversized doc"]


def test_pack_preserves_stream_order_exactly():
    lists = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    eos = 0
    packed = pack_token_stream(lists, seq_len=4, eos_id=eos)
    stream = [1, 2, 3, eos, 4, 5, eos, 6, 7, 8, 9, eos]
    expect = np.asarray(stream[:8]).reshape(2, 4)  # 12 tokens -> 2 full rows of 4
    assert packed.shape == (3, 4) or packed.shape == (2, 4)
    np.testing.assert_array_equal(packed, np.asarray(stream[: packed.size]).reshape(packed.shape))


def test_pack_empty_and_short():
    assert pack_token_stream([], seq_len=8, eos_id=0).shape == (0, 8)
    assert pack_token_stream([[1, 2]], seq_len=8, eos_id=0).shape == (0, 8)


def test_corpus_sha256_order_sensitive():
    assert corpus_sha256(["a", "b"]) != corpus_sha256(["b", "a"])
    assert corpus_sha256(["ab"]) != corpus_sha256(["a", "b"])
    assert corpus_sha256(["a", "b"]) == corpus_sha256(["a", "b"])
