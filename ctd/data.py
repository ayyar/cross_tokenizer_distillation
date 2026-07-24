"""Deterministic document handling: splits, byte budgets, sequence packing.

All budgets in this study are in UTF-8 *bytes*, never tokens, because token
counts are tokenizer-dependent (proposal section 3).
"""

from __future__ import annotations

import hashlib
import random

import numpy as np


def utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def document_split(
    docs: list[str], heldout_bytes: int, seed: int
) -> tuple[list[str], list[str]]:
    """Deterministic document-level split: (train, heldout).

    Shuffles with `seed`, then assigns documents to heldout until its byte
    budget is met; the remainder is train. Disjoint by construction.
    """
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    heldout: list[str] = []
    train: list[str] = []
    acc = 0
    for i in order:
        if acc < heldout_bytes:
            heldout.append(docs[i])
            acc += utf8_len(docs[i])
        else:
            train.append(docs[i])
    return train, heldout


def take_byte_budget(docs: list[str], budget_bytes: int) -> list[str]:
    """Longest prefix of `docs` whose total UTF-8 bytes stays within budget,
    always taking at least one document if any exists."""
    out: list[str] = []
    acc = 0
    for d in docs:
        n = utf8_len(d)
        if out and acc + n > budget_bytes:
            break
        out.append(d)
        acc += n
    return out


def pack_token_stream(
    token_lists: list[list[int]], seq_len: int, eos_id: int
) -> np.ndarray:
    """Concatenate per-document token lists (EOS-separated) and chunk into
    fixed-length rows [N, seq_len]. The trailing partial chunk is dropped.

    Token order is preserved exactly; every kept token appears exactly once.
    """
    stream: list[int] = []
    for ids in token_lists:
        stream.extend(ids)
        stream.append(eos_id)
    n_rows = len(stream) // seq_len
    if n_rows == 0:
        return np.empty((0, seq_len), dtype=np.int64)
    return np.asarray(stream[: n_rows * seq_len], dtype=np.int64).reshape(n_rows, seq_len)


def corpus_sha256(docs: list[str]) -> str:
    """Order-sensitive content hash for data manifests."""
    h = hashlib.sha256()
    for d in docs:
        b = d.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()
