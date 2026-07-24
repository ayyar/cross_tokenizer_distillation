"""Test doubles with analytically known behavior.

The suite's philosophy (proposal section 8): scoring and alignment code is
validated against *enumerable* expectations, not against itself.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch


class ByteTokenizer:
    """Toy tokenizer: one token per UTF-8 byte, ids 0..255, BOS id 256.

    Token count == byte count, which makes BPB expectations exact.
    """

    vocab_size = 257
    bos_token_id = 256
    eos_token_id = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))


class NoBosByteTokenizer(ByteTokenizer):
    bos_token_id = None


class UniformLM(torch.nn.Module):
    """Causal LM double emitting constant (uniform) logits.

    Per-token NLL is exactly ln(vocab) regardless of context, so strided
    scoring must produce identical totals for any (max_length, stride).
    """

    def __init__(self, vocab: int = 257):
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids):
        b, t = input_ids.shape
        return SimpleNamespace(logits=torch.zeros(b, t, self.vocab))


class OracleLM(torch.nn.Module):
    """Predicts the true next token of `sequence` with probability ~p_correct.

    Logit gap g on the correct next token gives per-token NLL
    -log(e^g / (e^g + (V-1))), an exact closed form to test against.
    Positions whose context was truncated off still see the right target
    because the oracle looks up the *global* sequence, keyed by the last
    token's value — so the test sequence must have unique tokens.
    """

    def __init__(self, sequence: list[int], vocab: int = 257, gap: float = 5.0):
        super().__init__()
        if len(set(sequence)) != len(sequence):
            raise ValueError("OracleLM requires unique tokens in the sequence")
        self.next_of = {a: b for a, b in zip(sequence, sequence[1:])}
        self.vocab = vocab
        self.gap = gap

    def forward(self, input_ids):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab)
        for i in range(b):
            for j in range(t):
                nxt = self.next_of.get(int(input_ids[i, j]))
                if nxt is not None:
                    logits[i, j, nxt] = self.gap
        return SimpleNamespace(logits=logits)

    def expected_nll_per_token(self) -> float:
        g, v = self.gap, self.vocab
        return -(g - math.log(math.exp(g) + (v - 1)))


@pytest.fixture
def byte_tokenizer():
    return ByteTokenizer()


@pytest.fixture
def nobos_tokenizer():
    return NoBosByteTokenizer()
