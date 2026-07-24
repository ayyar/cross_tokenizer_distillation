"""Exact byte-string mapping between two byte-level-BPE vocabularies.

A teacher token maps to a student token iff their raw byte strings are equal.
This is the support for the A3 shared-string KL arm: teacher probability mass
on unmapped tokens goes to the OTHER event, never silently dropped.
"""

from __future__ import annotations

import numpy as np

from .tokenspans import token_bytes


def bytes_to_id(tokenizer) -> dict[bytes, int]:
    """Map raw-byte string -> token id, for byte-level-BPE surface tokens.

    Tokens whose surface is not byte-level-BPE (special/added tokens) are
    skipped. If several ids share a byte string (shouldn't happen in a sane
    vocab), the smallest id wins deterministically.
    """
    out: dict[bytes, int] = {}
    for surface, idx in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1]):
        try:
            b = token_bytes(surface)
        except ValueError:
            continue
        out.setdefault(b, idx)
    return out


def build_id_map(teacher_tok, student_tok, teacher_head_dim: int) -> np.ndarray:
    """Lookup table: teacher id -> student id, or -1 where no exact match.

    Sized to `teacher_head_dim` (the LM-head width, >= tokenizer vocab) so
    cached top-k ids can be looked up without bounds checks; padded head rows
    map to -1.
    """
    student_by_bytes = bytes_to_id(student_tok)
    table = np.full(teacher_head_dim, -1, dtype=np.int64)
    n_mapped = 0
    for surface, t_id in teacher_tok.get_vocab().items():
        if t_id >= teacher_head_dim:
            continue
        try:
            b = token_bytes(surface)
        except ValueError:
            continue
        s_id = student_by_bytes.get(b)
        if s_id is not None:
            table[t_id] = s_id
            n_mapped += 1
    if n_mapped == 0:
        raise ValueError("no tokens mapped: are both tokenizers byte-level BPE?")
    return table
