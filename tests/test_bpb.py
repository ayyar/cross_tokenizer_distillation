import math

import pytest

from ctd.bpb import corpus_bpb, score_document
from tests.conftest import ByteTokenizer, NoBosByteTokenizer, OracleLM, UniformLM


def test_uniform_model_bpb_is_log2_vocab(byte_tokenizer):
    """With BOS, every byte-token is scored: BPB == log2(257) exactly."""
    text = "hello world, this is a test document."
    s = score_document(UniformLM(), byte_tokenizer, text, max_length=16, stride=8)
    assert s.n_bytes == len(text.encode())
    assert s.n_tokens == s.n_bytes
    assert s.n_tokens_scored == s.n_tokens  # BOS lets token 0 be scored
    assert s.bpb == pytest.approx(math.log2(257), rel=1e-6)


def test_no_bos_skips_first_token_but_counts_its_bytes(nobos_tokenizer):
    text = "abcdef"
    s = score_document(UniformLM(), nobos_tokenizer, text, max_length=16, stride=8)
    assert s.n_tokens_scored == s.n_tokens - 1
    expected_bits = (len(text) - 1) * math.log2(257)
    assert s.bpb == pytest.approx(expected_bits / len(text), rel=1e-6)


@pytest.mark.parametrize(
    "max_length,stride",
    [(4, 1), (4, 4), (8, 3), (16, 16), (1024, 512), (5, 2)],
)
def test_striding_never_changes_total_nll(byte_tokenizer, max_length, stride):
    """Context-free model ⇒ any window/stride combo must give identical NLL."""
    text = "The quick brown fox jumps over the lazy dog. éèê!"
    ref = score_document(UniformLM(), byte_tokenizer, text, max_length=4096, stride=4096)
    s = score_document(
        UniformLM(), byte_tokenizer, text, max_length=max_length, stride=stride
    )
    assert s.nll_nats == pytest.approx(ref.nll_nats, rel=1e-6)
    assert s.n_tokens_scored == ref.n_tokens_scored


def test_oracle_model_matches_closed_form():
    """Each scored token's NLL equals the analytic softmax value."""
    tok = ByteTokenizer()
    text = "abcdefghij"  # unique bytes, required by OracleLM
    seq = [tok.bos_token_id] + tok.encode(text)
    model = OracleLM(seq, gap=5.0)
    s = score_document(model, tok, text, max_length=4, stride=2)
    expected = s.n_tokens_scored * model.expected_nll_per_token()
    assert s.nll_nats == pytest.approx(expected, rel=1e-5)


def test_multibyte_utf8_counted_in_bytes_not_chars(byte_tokenizer):
    text = "café ☃ \U0001f600"  # é(2B) ☃(3B) 😀(4B)
    s = score_document(UniformLM(), byte_tokenizer, text, max_length=64, stride=64)
    assert s.n_bytes == len(text.encode("utf-8"))
    assert s.n_bytes > len(text)


def test_empty_and_tiny_documents(byte_tokenizer, nobos_tokenizer):
    s = score_document(UniformLM(), nobos_tokenizer, "a", max_length=8, stride=8)
    assert s.n_tokens_scored == 0 and s.nll_nats == 0.0
    s2 = score_document(UniformLM(), byte_tokenizer, "a", max_length=8, stride=8)
    assert s2.n_tokens_scored == 1  # BOS -> 'a' is scoreable


def test_corpus_bpb_is_byte_weighted(byte_tokenizer):
    long = score_document(UniformLM(), byte_tokenizer, "x" * 100, max_length=64, stride=64)
    short = score_document(UniformLM(), byte_tokenizer, "y" * 10, max_length=64, stride=64)
    total = corpus_bpb([long, short])
    assert total == pytest.approx(
        (long.nll_bits + short.nll_bits) / (long.n_bytes + short.n_bytes)
    )


def test_invalid_stride_raises(byte_tokenizer):
    with pytest.raises(ValueError):
        score_document(UniformLM(), byte_tokenizer, "abc", max_length=4, stride=8)
    with pytest.raises(ValueError):
        score_document(UniformLM(), byte_tokenizer, "abc", max_length=4, stride=0)
