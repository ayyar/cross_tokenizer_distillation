"""Exact byte spans for byte-level-BPE tokenizations, and common byte boundaries.

Both study tokenizers (SmolLM2's GPT-2-style BPE and Qwen's BPE) use the
GPT-2 byte-to-unicode trick: every token string is a sequence of unicode
characters that map 1:1 back to raw bytes. Inverting that map gives *exact*
byte spans per token — unlike fast-tokenizer char-level offset mappings,
which are lossy when a multi-byte character is split across tokens.

Byte spans are the foundation of every alignment-based arm (A3/A4), so
`token_byte_spans` verifies reconstruction on every call and raises on any
mismatch rather than returning plausible-but-wrong offsets.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _unicode_to_byte() -> dict[str, int]:
    """Inverse of the GPT-2 `bytes_to_unicode` map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(token: str) -> bytes:
    """Raw bytes of one byte-level-BPE token string."""
    u2b = _unicode_to_byte()
    try:
        return bytes(u2b[ch] for ch in token)
    except KeyError as e:
        raise ValueError(
            f"token {token!r} contains {e.args[0]!r}, not a byte-level-BPE surface char"
        ) from e


def token_byte_spans(tokenizer, text: str) -> list[tuple[int, int]]:
    """[(byte_start, byte_end), ...] per token of `text`, verified to reconstruct it.

    Encodes without special tokens. Raises ValueError if the concatenated
    token bytes do not exactly equal `text.encode('utf-8')`.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    spans: list[tuple[int, int]] = []
    off = 0
    parts: list[bytes] = []
    for t in tokens:
        b = token_bytes(t)
        spans.append((off, off + len(b)))
        off += len(b)
        parts.append(b)
    reconstructed = b"".join(parts)
    expected = text.encode("utf-8")
    if reconstructed != expected:
        raise ValueError(
            f"byte reconstruction failed: got {len(reconstructed)} bytes, "
            f"expected {len(expected)}; first divergence at byte "
            f"{next((i for i, (a, c) in enumerate(zip(reconstructed, expected)) if a != c), min(len(reconstructed), len(expected)))}"
        )
    return spans


def boundaries(spans: list[tuple[int, int]]) -> set[int]:
    """Byte offsets where a tokenization closes a token (its end positions)."""
    return {e for _, e in spans}


def common_boundaries(
    spans_a: list[tuple[int, int]], spans_b: list[tuple[int, int]]
) -> list[int]:
    """Sorted byte offsets where BOTH tokenizations close a token.

    These are the resync points where A3 losses apply and A4 chunks end.
    """
    return sorted(boundaries(spans_a) & boundaries(spans_b))
