"""Unit tests for byte-span logic against a hand-built byte-level-BPE double.

Real-tokenizer (SmolLM2/Qwen) coverage lives in test_tokenspans_real.py.
"""

import pytest

from ctd.tokenspans import (
    boundaries,
    common_boundaries,
    token_byte_spans,
    token_bytes,
)


class FakeByteBPE:
    """Byte-level-BPE double with a fixed merge table.

    Splits text bytes greedily by `pieces` (longest match first), and returns
    GPT-2-style surface strings for tokens, exercising the real unicode->byte
    inversion path in token_bytes().
    """

    def __init__(self, pieces: list[bytes]):
        self.pieces = sorted(pieces, key=len, reverse=True)
        # Build the GPT-2 byte->unicode map by inverting ctd's unicode->byte map.
        from ctd.tokenspans import _unicode_to_byte

        self._b2u = {b: u for u, b in _unicode_to_byte().items()}

    def _tokenize_bytes(self, data: bytes) -> list[bytes]:
        out, i = [], 0
        while i < len(data):
            for p in self.pieces:
                if data.startswith(p, i):
                    out.append(p)
                    i += len(p)
                    break
            else:
                out.append(data[i : i + 1])
                i += 1
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self._last = self._tokenize_bytes(text.encode("utf-8"))
        return list(range(len(self._last)))

    def convert_ids_to_tokens(self, ids) -> list[str]:
        return ["".join(self._b2u[b] for b in piece) for piece in self._last]


def spans_for(text: str, pieces: list[bytes]):
    return token_byte_spans(FakeByteBPE(pieces), text)


def test_token_bytes_roundtrips_all_256_bytes():
    from ctd.tokenspans import _unicode_to_byte

    b2u = {b: u for u, b in _unicode_to_byte().items()}
    surface = "".join(b2u[b] for b in range(256))
    assert token_bytes(surface) == bytes(range(256))


def test_spans_contiguous_and_reconstruct():
    text = "hello world"
    spans = spans_for(text, [b"hello", b" wor"])
    assert spans[0] == (0, 5)
    assert spans[1] == (5, 9)
    # contiguity + full coverage
    assert spans[0][0] == 0 and spans[-1][1] == len(text.encode())
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_multibyte_char_split_across_tokens_gets_exact_byte_spans():
    """An emoji (4 UTF-8 bytes) split 1+3 across two tokens — the case where
    char-level offset mappings are lossy but byte spans must stay exact."""
    emoji = "\U0001f600"
    raw = emoji.encode("utf-8")
    spans = spans_for(emoji, [raw[:1], raw[1:]])
    assert spans == [(0, 1), (1, 4)]


def test_different_merges_same_bytes_different_boundaries():
    text = "abcdef"
    a = spans_for(text, [b"ab", b"cd", b"ef"])
    b = spans_for(text, [b"abc", b"def"])
    assert boundaries(a) == {2, 4, 6}
    assert boundaries(b) == {3, 6}
    assert common_boundaries(a, b) == [6]


def test_common_boundaries_identical_tokenizations():
    text = "same split"
    a = spans_for(text, [b"same", b" split"])
    b = spans_for(text, [b"same", b" split"])
    assert common_boundaries(a, b) == [4, 10]


def test_reconstruction_failure_raises():
    class LyingTokenizer(FakeByteBPE):
        def convert_ids_to_tokens(self, ids):
            toks = super().convert_ids_to_tokens(ids)
            return toks[:-1] + ["x"]  # wrong surface for last token

    with pytest.raises(ValueError, match="reconstruction"):
        token_byte_spans(LyingTokenizer([b"ab"]), "abab")


def test_non_bpe_surface_char_raises():
    with pytest.raises(ValueError, match="byte-level-BPE"):
        token_bytes("☃")  # ☃ is not in the GPT-2 surface alphabet
