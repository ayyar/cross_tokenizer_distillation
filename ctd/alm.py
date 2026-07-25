"""Chunk construction for ALM-style losses (proposal A4/A4b).

A chunk is the byte span between two consecutive common boundaries of the two
tokenizations (ctd.align). Both models assign the chunk a conditional
probability — the product of their own token conditionals inside the span —
and those probabilities are directly comparable because the conditioning
prefix (all bytes up to the opening boundary) is identical.

Indexing (see AlignedDoc): student_idx[k] / teacher_idx[k] are the indices of
the tokens ENDING at common boundary k. Chunk k (k >= 1) spans boundaries
k-1 -> k and contains

    student tokens  student_idx[k-1]+1 .. student_idx[k]
    teacher tokens  teacher_idx[k-1]+1 .. teacher_idx[k]

The initial chunk (document start -> boundary 0) is excluded: a causal LM
without BOS has no conditional for token 0, and the teacher cache's
obs_logprob row j is the logprob of token j+1 — token 0 has no row.

Teacher chunk logprob = sum of obs_logprob rows teacher_idx[k-1]..teacher_idx[k]-1
(row j holds log p(token j+1 | tokens 0..j)). The last cache row of a document
is NaN (its target crosses the document end) but is never touched: align
excludes the terminal boundary, so teacher_idx[k] <= T-1 and the sum stops at
row T-2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DocChunks:
    """Chunks of one document, restricted to the first-chunk training window.

    Per chunk c: student positions s_lo[c]..s_hi[c]-1 are where the student's
    next-token logprobs for the chunk's tokens live (position p predicts token
    p+1), and t_logprob[c] is the teacher's chunk logprob from the cache.
    """

    s_lo: np.ndarray  # [C] int32, first student logit position of the chunk
    s_hi: np.ndarray  # [C] int32, one past the last logit position
    t_logprob: np.ndarray  # [C] float32
    n_student_tokens: np.ndarray  # [C] int32 == s_hi - s_lo


def doc_chunks(
    student_idx: np.ndarray,
    teacher_idx: np.ndarray,
    obs_logprob_doc: np.ndarray,
    student_limit: int,
) -> DocChunks:
    """Build chunks for one document from its alignment and cached teacher
    observed-token logprobs.

    student_idx / teacher_idx: aligned boundary token indices (AlignedDoc).
    obs_logprob_doc: the document's slice of the teacher cache obs_logprob.
    student_limit: only chunks whose last student token index < student_limit
        are kept (the training window; matches the first-chunk loader).
    """
    keep = student_idx < student_limit
    s_idx = student_idx[keep]
    t_idx = teacher_idx[keep]
    if len(s_idx) < 2:
        z = np.zeros(0, dtype=np.int32)
        return DocChunks(z, z, np.zeros(0, dtype=np.float32), z)

    s_lo = s_idx[:-1].astype(np.int32)
    s_hi = s_idx[1:].astype(np.int32)
    obs = np.nan_to_num(obs_logprob_doc.astype(np.float32), nan=0.0)
    cum = np.concatenate([[0.0], np.cumsum(obs)])
    t_lp = (cum[t_idx[1:]] - cum[t_idx[:-1]]).astype(np.float32)
    return DocChunks(s_lo, s_hi, t_lp, (s_hi - s_lo).astype(np.int32))
