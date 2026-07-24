"""Bits-per-byte (BPB) scoring of causal LMs over documents.

BPB is the study's pre-registered primary metric because it is comparable
across tokenizers: total next-token NLL (converted to bits) divided by the
document's UTF-8 byte count.

Scoring convention (documented caveat): if the tokenizer defines a BOS token,
it is prepended so every real token is scored. If not (e.g. Qwen), the first
token of each document is unscored but its bytes remain in the denominator.
The number of scored tokens is reported so this is auditable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

LN2 = math.log(2.0)


@dataclass(frozen=True)
class DocScore:
    """Scoring result for one document."""

    n_bytes: int
    n_tokens: int  # tokens in the document (excluding any prepended BOS)
    n_tokens_scored: int
    nll_nats: float

    @property
    def nll_bits(self) -> float:
        return self.nll_nats / LN2

    @property
    def bpb(self) -> float:
        return self.nll_bits / self.n_bytes


def encode_with_bos(tokenizer, text: str) -> tuple[list[int], bool]:
    """Encode without special tokens, then prepend BOS if the tokenizer has one.

    Returns (ids, bos_prepended).
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        return [bos] + list(ids), True
    return list(ids), False


@torch.no_grad()
def score_document(
    model,
    tokenizer,
    text: str,
    *,
    device: str | torch.device = "cpu",
    max_length: int = 1024,
    stride: int = 512,
) -> DocScore:
    """Sum next-token NLL over a document with strided windows.

    Every scoreable token is scored exactly once. Windows advance by `stride`
    target tokens; each window carries up to `max_length - stride` tokens of
    preceding context (whose positions are not re-scored).
    """
    if not (0 < stride <= max_length):
        raise ValueError(f"need 0 < stride <= max_length, got {stride=} {max_length=}")
    ids, bos_prepended = encode_with_bos(tokenizer, text)
    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(ids) - (1 if bos_prepended else 0)
    if len(ids) < 2:
        return DocScore(n_bytes=n_bytes, n_tokens=n_tokens, n_tokens_scored=0, nll_nats=0.0)

    total_nll = 0.0
    n_scored = 0
    pos = 1  # first target index in `ids`
    n = len(ids)
    while pos < n:
        end = min(pos + stride, n)
        ctx_start = max(0, end - max_length)
        if ctx_start > pos - 1:
            # window must include >=1 token before the first target; shrink the
            # target count (happens when stride == max_length)
            ctx_start = pos - 1
            end = min(ctx_start + max_length, n)
        window = torch.tensor(ids[ctx_start:end], dtype=torch.long, device=device)
        logits = model(window.unsqueeze(0)).logits.squeeze(0).float()
        logprobs = F.log_softmax(logits[:-1], dim=-1)
        targets = window[1:]
        first_local = pos - ctx_start - 1  # local index of first not-yet-scored target
        token_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[first_local:]
        total_nll += -token_lp.sum().item()
        n_scored += token_lp.numel()
        pos = end

    expected = n - 1
    if n_scored != expected:
        raise RuntimeError(f"scored {n_scored} tokens, expected {expected}")
    return DocScore(
        n_bytes=n_bytes, n_tokens=n_tokens, n_tokens_scored=n_scored, nll_nats=total_nll
    )


def corpus_bpb(scores: list[DocScore]) -> float:
    """Corpus-level BPB: total bits over total bytes (not a mean of per-doc BPB)."""
    total_bits = sum(s.nll_bits for s in scores)
    total_bytes = sum(s.n_bytes for s in scores)
    if total_bytes == 0:
        raise ValueError("no bytes to score")
    return total_bits / total_bytes
