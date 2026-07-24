"""Paired per-document BPB comparisons with bootstrap confidence intervals.

The pre-registered headline comparison is the *paired* per-document BPB
difference between two arms evaluated on the identical held-out documents,
with uncertainty from bootstrap resampling over documents (proposal section 4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bpb import DocScore


@dataclass(frozen=True)
class PairedDiff:
    """corpus_bpb(a) - corpus_bpb(b), with a bootstrap-over-documents CI."""

    diff: float
    ci_low: float
    ci_high: float
    n_docs: int
    n_boot: int


def _corpus_bpb_arrays(bits: np.ndarray, nbytes: np.ndarray) -> float:
    return float(bits.sum() / nbytes.sum())


def paired_bpb_diff(
    scores_a: list[DocScore],
    scores_b: list[DocScore],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> PairedDiff:
    """Paired difference in corpus BPB (arm A minus arm B) over identical docs.

    Requires the two score lists to be document-aligned: same order, same
    byte counts (they scored the same held-out documents).
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(f"length mismatch: {len(scores_a)} vs {len(scores_b)}")
    nbytes = np.array([s.n_bytes for s in scores_a], dtype=np.float64)
    nbytes_b = np.array([s.n_bytes for s in scores_b], dtype=np.float64)
    if not np.array_equal(nbytes, nbytes_b):
        raise ValueError("documents not aligned: byte counts differ between arms")
    bits_a = np.array([s.nll_bits for s in scores_a], dtype=np.float64)
    bits_b = np.array([s.nll_bits for s in scores_b], dtype=np.float64)

    diff = _corpus_bpb_arrays(bits_a, nbytes) - _corpus_bpb_arrays(bits_b, nbytes)

    n = len(scores_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = bits_a[idx].sum(axis=1) / nbytes[idx].sum(axis=1)
    boot_b = bits_b[idx].sum(axis=1) / nbytes[idx].sum(axis=1)
    boot = boot_a - boot_b
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return PairedDiff(diff=diff, ci_low=float(lo), ci_high=float(hi), n_docs=n, n_boot=n_boot)
