"""Document-level alignment of two tokenizations at common byte boundaries.

At byte offset b where both tokenizations close a token, the teacher's
next-token distribution after its token ending at b and the student's after
its token ending at b condition on the same raw bytes — these are the
positions where cross-tokenizer KD losses apply (A3) and where chunk
boundaries fall (A4).

The terminal boundary (end of document) is excluded: both models would be
predicting past the document.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tokenspans import token_byte_spans


@dataclass(frozen=True)
class AlignedDoc:
    """Alignment of one document under (student, teacher) tokenizations.

    student_idx[k] / teacher_idx[k] are the indices of the tokens that END at
    common boundary k; the models' next-token distributions *after* those
    tokens are the comparable pair.
    """

    student_ids: np.ndarray  # [S] int64
    teacher_ids: np.ndarray  # [T] int64
    boundaries: np.ndarray  # [K] int64, byte offsets, strictly increasing
    student_idx: np.ndarray  # [K] int64
    teacher_idx: np.ndarray  # [K] int64
    n_bytes: int

    @property
    def coverage(self) -> float:
        """Common boundaries per student token (1.0 = every position aligned)."""
        return len(self.boundaries) / max(1, len(self.student_ids))


def align_document(student_tok, teacher_tok, text: str) -> AlignedDoc:
    s_spans = token_byte_spans(student_tok, text)
    t_spans = token_byte_spans(teacher_tok, text)
    s_end_to_idx = {end: i for i, (_, end) in enumerate(s_spans)}
    t_end_to_idx = {end: i for i, (_, end) in enumerate(t_spans)}
    n_bytes = len(text.encode("utf-8"))
    common = sorted(
        b for b in s_end_to_idx.keys() & t_end_to_idx.keys() if b < n_bytes
    )
    return AlignedDoc(
        student_ids=np.asarray(
            student_tok.encode(text, add_special_tokens=False), dtype=np.int64
        ),
        teacher_ids=np.asarray(
            teacher_tok.encode(text, add_special_tokens=False), dtype=np.int64
        ),
        boundaries=np.asarray(common, dtype=np.int64),
        student_idx=np.asarray([s_end_to_idx[b] for b in common], dtype=np.int64),
        teacher_idx=np.asarray([t_end_to_idx[b] for b in common], dtype=np.int64),
        n_bytes=n_bytes,
    )
