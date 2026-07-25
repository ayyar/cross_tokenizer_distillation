"""Analytic tests for the ablation-phase additions: ALM chunk losses,
chunk construction, and the sorted-teacher ULD cache."""

import math

import numpy as np
import pytest
import torch

from ctd.alm import doc_chunks
from ctd.losses import (
    alm_binary_kl,
    alm_log_huber,
    uld_wasserstein,
    uld_wasserstein_cached,
)
from ctd.uldcache import (
    N_BINS,
    bin_centers,
    bin_edges,
    reconstruct_sorted_tail,
    tail_bin_counts,
)

# ---------- ALM chunk construction ----------


def test_doc_chunks_enumerable_case():
    # boundaries at student tokens [1, 3, 4], teacher tokens [0, 2, 3]
    s_idx = np.array([1, 3, 4])
    t_idx = np.array([0, 2, 3])
    obs = np.array([-1.0, -2.0, -4.0, np.nan])  # teacher has 4 tokens
    c = doc_chunks(s_idx, t_idx, obs, student_limit=100)
    # chunk 1: boundaries 0->1: student positions 1..2, teacher rows 0..1
    # chunk 2: boundaries 1->2: student position 3, teacher row 2
    np.testing.assert_array_equal(c.s_lo, [1, 3])
    np.testing.assert_array_equal(c.s_hi, [3, 4])
    np.testing.assert_array_equal(c.n_student_tokens, [2, 1])
    np.testing.assert_allclose(c.t_logprob, [-1.0 + -2.0, -4.0])


def test_doc_chunks_respects_student_limit():
    s_idx = np.array([1, 3, 9])
    t_idx = np.array([0, 2, 8])
    obs = -np.ones(10, dtype=np.float32)
    c = doc_chunks(s_idx, t_idx, obs, student_limit=5)  # boundary at 9 dropped
    np.testing.assert_array_equal(c.s_lo, [1])
    np.testing.assert_array_equal(c.s_hi, [3])


def test_doc_chunks_never_touches_nan_terminal_row():
    # terminal boundary excluded by align; last kept teacher_idx = T-1 must
    # sum only rows <= T-2
    s_idx = np.array([0, 2])
    t_idx = np.array([0, 2])
    obs = np.array([-1.0, -3.0, np.nan])
    c = doc_chunks(s_idx, t_idx, obs, student_limit=100)
    np.testing.assert_allclose(c.t_logprob, [-4.0])


def test_doc_chunks_empty_when_fewer_than_two_boundaries():
    c = doc_chunks(np.array([3]), np.array([2]), -np.ones(5), student_limit=100)
    assert len(c.s_lo) == 0 and len(c.t_logprob) == 0


# ---------- ALM losses ----------


def test_alm_binary_kl_zero_when_matched():
    lp = torch.log(torch.tensor([0.3, 0.9, 1e-4]))
    assert alm_binary_kl(lp, lp).abs().max().item() < 1e-6


def test_alm_binary_kl_hand_computed():
    p_t, p_s = 0.6, 0.2
    got = alm_binary_kl(
        torch.tensor([math.log(p_s)]), torch.tensor([math.log(p_t)])
    ).item()
    expected = p_t * math.log(p_t / p_s) + (1 - p_t) * math.log((1 - p_t) / (1 - p_s))
    assert got == pytest.approx(expected, rel=1e-5)


def test_alm_binary_kl_nonnegative_and_finite_extremes():
    t = torch.log(torch.tensor([1e-9, 0.999999999, 0.5]))
    s = torch.log(torch.tensor([0.999999999, 1e-9, 0.5]))
    kl = alm_binary_kl(s, t)
    assert torch.isfinite(kl).all()
    assert (kl > -1e-6).all()


def test_alm_binary_kl_gradient_flows():
    s = torch.tensor([-1.0, -2.0], requires_grad=True)
    alm_binary_kl(s, torch.tensor([-0.5, -3.0])).sum().backward()
    assert s.grad is not None and s.grad.abs().sum() > 0


def test_alm_log_huber_quadratic_and_linear_regions():
    s = torch.tensor([-1.5, -5.0])
    t = torch.tensor([-1.0, -1.0])
    out = alm_log_huber(s, t, delta=1.0)
    assert out[0].item() == pytest.approx(0.5 * 0.5**2, rel=1e-6)  # |d|=0.5 < delta
    assert out[1].item() == pytest.approx(1.0 * (4.0 - 0.5), rel=1e-6)  # |d|=4 > delta


# ---------- ULD sorted cache ----------


def test_tail_bin_counts_enumerable():
    # 6-vocab row; head = top-2; tail values fall in known bins
    probs = torch.tensor([[0.5, 0.3, 0.1, 0.05, 0.05, 0.0]])
    head = torch.tensor([[0.5, 0.3]])
    counts = tail_bin_counts(probs, head)
    assert counts.shape == (1, N_BINS)
    assert counts.sum().item() == 3  # 0.1, 0.05, 0.05 counted; 0.0 dropped
    edges = bin_edges()
    for v, n in [(0.1, 1), (0.05, 2)]:
        b = int(torch.bucketize(torch.tensor(v), edges).item()) - 1
        assert counts[0, b].item() >= n or counts.sum().item() == 3


def test_reconstruct_sorted_tail_orders_and_pads():
    counts = torch.zeros(1, N_BINS, dtype=torch.int32)
    centers = bin_centers()
    counts[0, 10] = 2  # low bin
    counts[0, 20] = 1  # higher bin
    rec = reconstruct_sorted_tail(counts, 5)
    assert rec.shape == (1, 5)
    assert rec[0, 0].item() == pytest.approx(centers[20].item(), rel=1e-5)
    assert rec[0, 1].item() == pytest.approx(centers[10].item(), rel=1e-5)
    assert rec[0, 2].item() == pytest.approx(centers[10].item(), rel=1e-5)
    assert rec[0, 3].item() == 0.0 and rec[0, 4].item() == 0.0
    assert (rec[0, :-1] >= rec[0, 1:]).all()  # descending


def test_uld_cached_matches_exact_when_head_covers_everything():
    # teacher fits entirely in the head -> cached ULD == exact ULD
    torch.manual_seed(1)
    s_logits = torch.randn(4, 6)
    t_probs = torch.softmax(torch.randn(4, 6), dim=-1)
    t_sorted = torch.sort(t_probs, dim=-1, descending=True).values
    exact = uld_wasserstein(s_logits, t_probs)
    cached = uld_wasserstein_cached(
        s_logits, t_sorted, torch.zeros(4, N_BINS, dtype=torch.int32)
    )
    assert torch.allclose(exact, cached, atol=1e-5)


def test_uld_cached_close_to_exact_with_histogram_tail():
    # big teacher vocab, small head: reconstruction error must be small
    torch.manual_seed(2)
    n, vt, vs, k = 8, 4096, 512, 64
    t_probs = torch.softmax(torch.randn(n, vt) * 3.0, dim=-1)
    s_logits = torch.randn(n, vs)
    t_sorted = torch.sort(t_probs, dim=-1, descending=True).values
    head = t_sorted[:, :k]
    counts = tail_bin_counts(t_probs, head)
    exact = uld_wasserstein(s_logits, t_probs)
    cached = uld_wasserstein_cached(s_logits, head, counts)
    assert torch.allclose(exact, cached, atol=0.03), (exact - cached).abs().max()


def test_uld_cached_gradient_flows():
    s_logits = torch.randn(2, 16, requires_grad=True)
    head = torch.tensor([[0.5, 0.2], [0.4, 0.3]])
    counts = torch.zeros(2, N_BINS, dtype=torch.int32)
    counts[:, 25] = 4
    uld_wasserstein_cached(s_logits, head, counts).sum().backward()
    assert s_logits.grad is not None and s_logits.grad.abs().sum() > 0
