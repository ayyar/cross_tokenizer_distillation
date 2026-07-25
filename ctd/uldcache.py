"""Sorted-teacher cache for ULD: exact top-K head + log-histogram tail.

This is the cache design the pilot's error gate validated (W1 reconstruction
error mean 0.0089 for K=128, 32 bins; see docs/artifacts/cache_error_report.json).
The head stores the K largest probabilities exactly (descending). The tail is
compressed to counts over 32 log-spaced probability bins on [1e-12, 1]; values
below 1e-12 are dropped and reconstruct as 0. ULD is identity-free, so sorted
values are all it needs — token ids are not stored for the tail.
"""

from __future__ import annotations

import torch

N_BINS = 32
LOG_LO = -12.0  # edges span [1e-12, 1]


def bin_edges(device=None, dtype=torch.float32) -> torch.Tensor:
    """[N_BINS + 1] ascending probability-bin edges, log-spaced on [1e-12, 1]."""
    return torch.logspace(LOG_LO, 0.0, N_BINS + 1, device=device, dtype=dtype)


def bin_centers(device=None, dtype=torch.float32) -> torch.Tensor:
    """[N_BINS] geometric bin centers (the reconstruction value per bin)."""
    e = bin_edges(device=device, dtype=dtype)
    return (e[:-1] * e[1:]).sqrt()


def tail_bin_counts(probs: torch.Tensor, head_probs: torch.Tensor) -> torch.Tensor:
    """Per-row histogram counts of the tail (all probs excluding the head).

    probs:      [N, V] full probability rows.
    head_probs: [N, K] the K largest probabilities of each row (any order).
    Returns int32 [N, N_BINS] counts per ascending bin. Values < 1e-12 are not
    counted (they reconstruct as zero). Computed as full-row counts minus
    head counts — no sort of the full vocabulary is needed.
    """
    edges = bin_edges(device=probs.device, dtype=probs.dtype)

    def counts(x: torch.Tensor) -> torch.Tensor:
        idx = torch.bucketize(x.contiguous(), edges)  # 0 => < 1e-12; 1..N_BINS => bins
        idx = idx.clamp(max=N_BINS)
        out = torch.zeros(x.shape[0], N_BINS + 1, dtype=torch.int32, device=x.device)
        out.scatter_add_(1, idx.long(), torch.ones_like(idx, dtype=torch.int32))
        return out[:, 1:]  # drop the below-range pseudo-bin

    return counts(probs) - counts(head_probs)


def reconstruct_sorted_tail(
    tail_counts: torch.Tensor, length: int, centers: torch.Tensor | None = None
) -> torch.Tensor:
    """Reconstruct the descending sorted tail values from bin counts.

    tail_counts: [N, N_BINS] ascending-bin counts (int).
    length: number of tail ranks to materialize (ranks beyond the total count
            reconstruct as 0 — this covers both dropped sub-1e-12 mass and
            padding past the vocabulary).
    Returns [N, length] float32, descending.
    """
    if centers is None:
        centers = bin_centers(device=tail_counts.device)
    cum_desc = tail_counts.long().flip(-1).cumsum(-1)  # [N, N_BINS], top-most bins first
    ranks = torch.arange(length, device=tail_counts.device).expand(
        tail_counts.shape[0], length
    )
    idx = torch.searchsorted(cum_desc.contiguous(), ranks.contiguous(), right=True)
    centers_desc = torch.cat([centers.flip(0), centers.new_zeros(1)])
    return centers_desc[idx]
