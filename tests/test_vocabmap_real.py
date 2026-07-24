"""Integration tests: exact byte-string vocab map between the real tokenizers."""

import numpy as np
import pytest

from ctd.tokenspans import token_bytes
from ctd.vocabmap import build_id_map, bytes_to_id

pytestmark = pytest.mark.integration

QWEN_HEAD = 151_936


@pytest.fixture(scope="module")
def toks():
    from transformers import AutoTokenizer

    return (
        AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base"),  # same tokenizer as 4B
        AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M"),
    )


def test_map_roundtrips_byte_strings(toks):
    qwen, smol = toks
    table = build_id_map(qwen, smol, QWEN_HEAD)
    smol_vocab = {v: k for k, v in smol.get_vocab().items()}
    qwen_vocab = {v: k for k, v in qwen.get_vocab().items()}
    mapped = np.nonzero(table >= 0)[0]
    assert len(mapped) > 20_000  # substantial shared support
    rng = np.random.default_rng(0)
    for t_id in rng.choice(mapped, 500, replace=False):
        assert token_bytes(qwen_vocab[int(t_id)]) == token_bytes(smol_vocab[int(table[t_id])])


def test_common_words_and_digits_map(toks):
    qwen, smol = toks
    table = build_id_map(qwen, smol, QWEN_HEAD)
    for s in [b"the", b" the", b"a", b" and", b"1", b"2", b" in"]:
        q_id = bytes_to_id(qwen).get(s)
        s_id = bytes_to_id(smol).get(s)
        assert q_id is not None and s_id is not None, s
        assert table[q_id] == s_id, s


def test_padded_head_rows_unmapped(toks):
    qwen, smol = toks
    table = build_id_map(qwen, smol, QWEN_HEAD)
    assert table.shape == (QWEN_HEAD,)
    assert (table[len(qwen.get_vocab()) :] == -1).all()
