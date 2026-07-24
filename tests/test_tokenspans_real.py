"""Integration tests: byte spans against the real study tokenizers.

Marked `integration` (needs network/HF cache to load tokenizers). Run with:
    uv run pytest -m integration
These are the tests that catch real-world alignment breakage: digits (Qwen
splits them per-digit), CJK, emoji, whitespace runs, mixed scripts.
"""

import pytest

from ctd.tokenspans import common_boundaries, token_byte_spans

pytestmark = pytest.mark.integration

SMOLLM = "HuggingFaceTB/SmolLM2-135M"
QWEN = "Qwen/Qwen3-0.6B-Base"

NASTY_TEXTS = [
    "The year 1234567890 saw 3.14159 percent growth.",
    "def f(x):\n    return x**2  # comment\n",
    "Multilingual: 日本語テキスト, русский текст, العربية.",
    "Emoji soup \U0001f600\U0001f9d1‍\U0001f4bb\U0001f1eb\U0001f1f7 done.",
    "   leading spaces\t\ttabs\n\nnewlines   ",
    "café naïve résumé — em–dash… “quotes”",
    "URL https://example.com/path?q=1&r=2#frag and email a@b.co",
]


@pytest.fixture(scope="module")
def tokenizers():
    from transformers import AutoTokenizer

    return (
        AutoTokenizer.from_pretrained(SMOLLM),
        AutoTokenizer.from_pretrained(QWEN),
    )


@pytest.mark.parametrize("text", NASTY_TEXTS)
def test_byte_reconstruction_both_tokenizers(tokenizers, text):
    smol, qwen = tokenizers
    # token_byte_spans raises internally if reconstruction fails
    spans_s = token_byte_spans(smol, text)
    spans_q = token_byte_spans(qwen, text)
    n = len(text.encode("utf-8"))
    assert spans_s[-1][1] == n
    assert spans_q[-1][1] == n


@pytest.mark.parametrize("text", NASTY_TEXTS)
def test_common_boundaries_subset_and_terminal(tokenizers, text):
    smol, qwen = tokenizers
    spans_s = token_byte_spans(smol, text)
    spans_q = token_byte_spans(qwen, text)
    common = common_boundaries(spans_s, spans_q)
    n = len(text.encode("utf-8"))
    assert common[-1] == n  # end of text is always a shared boundary
    ends_s = {e for _, e in spans_s}
    ends_q = {e for _, e in spans_q}
    assert set(common) <= ends_s and set(common) <= ends_q


def test_digit_splitting_divergence_is_visible(tokenizers):
    """Qwen splits multi-digit numbers per digit; SmolLM2 may not. The
    boundary sets must reflect that (this is the X-Token failure hotspot)."""
    smol, qwen = tokenizers
    text = "9876543210"
    spans_q = token_byte_spans(qwen, text)
    assert len(spans_q) == 10  # per-digit
    spans_s = token_byte_spans(smol, text)
    common = common_boundaries(spans_s, spans_q)
    # every SmolLM2 boundary inside a digit run coincides with a Qwen one
    assert set(e for _, e in spans_s) <= set(e for _, e in spans_q)
    assert common == sorted(e for _, e in spans_s)
