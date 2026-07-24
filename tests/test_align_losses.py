"""Analytic tests for alignment and pilot KD losses."""

import math

import numpy as np
import pytest
import torch

from ctd.align import align_document
from ctd.losses import topk_other_kl, uld_wasserstein
from tests.test_tokenspans import FakeByteBPE


# ---------- alignment ----------


def test_align_document_enumerable_case():
    text = "abcdef"
    student = FakeByteBPE([b"ab", b"cd", b"ef"])  # ends: 2,4,6
    teacher = FakeByteBPE([b"abcd", b"e", b"f"])  # ends: 4,5,6
    a = align_document(student, teacher, text)
    # common ends: {4, 6}; terminal (6) excluded
    np.testing.assert_array_equal(a.boundaries, [4])
    np.testing.assert_array_equal(a.student_idx, [1])  # 'cd' is student token 1
    np.testing.assert_array_equal(a.teacher_idx, [0])  # 'abcd' is teacher token 0
    assert a.n_bytes == 6
    assert a.coverage == pytest.approx(1 / 3)


def test_align_identical_tokenizers_full_coverage():
    text = "abcdef"
    tok = FakeByteBPE([b"ab", b"cd", b"ef"])
    a = align_document(tok, FakeByteBPE([b"ab", b"cd", b"ef"]), text)
    np.testing.assert_array_equal(a.boundaries, [2, 4])  # terminal excluded
    np.testing.assert_array_equal(a.student_idx, a.teacher_idx)


# ---------- ULD ----------


def test_uld_zero_for_identical_distributions():
    logits = torch.randn(5, 7)
    probs = torch.softmax(logits, dim=-1)
    w1 = uld_wasserstein(logits, probs)
    assert w1.abs().max().item() < 1e-6


def test_uld_permutation_invariant_both_sides():
    logits = torch.randn(3, 8)
    probs = torch.softmax(torch.randn(3, 8), dim=-1)
    base = uld_wasserstein(logits, probs)
    perm_s = torch.randperm(8)
    perm_t = torch.randperm(8)
    permuted = uld_wasserstein(logits[:, perm_s], probs[:, perm_t])
    assert torch.allclose(base, permuted, atol=1e-6)


def test_uld_hand_computed_value():
    # student: [0.5, 0.5, 0], teacher: [1, 0, 0] -> sorted diff |0.5-1|+|0.5-0| = 1.0
    s_logits = torch.log(torch.tensor([[0.5, 0.5, 1e-30]]))
    t_probs = torch.tensor([[1.0, 0.0, 0.0]])
    w1 = uld_wasserstein(s_logits, t_probs)
    assert w1.item() == pytest.approx(1.0, abs=1e-5)


def test_uld_pads_smaller_vocab():
    # teacher vocab 2, student vocab 4; identical sorted heads -> W1 = 0
    s_logits = torch.log(torch.tensor([[0.6, 0.4, 1e-30, 1e-30]]))
    t_probs = torch.tensor([[0.4, 0.6]])
    assert uld_wasserstein(s_logits, t_probs).item() == pytest.approx(0.0, abs=1e-5)


def test_uld_gradient_flows_to_student():
    logits = torch.randn(2, 6, requires_grad=True)
    probs = torch.softmax(torch.randn(2, 6), dim=-1)
    uld_wasserstein(logits, probs).sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


# ---------- shared-string top-k + OTHER KL ----------


def _logprobs(p: list[float]) -> torch.Tensor:
    return torch.log(torch.tensor([p]))


def test_topk_other_kl_zero_when_matched():
    # student vocab 3; teacher top-2 maps to ids 0,1 with probs .5,.3; OTHER .2
    # student places identical mass -> KL 0
    s = _logprobs([0.5, 0.3, 0.2])
    mapped = torch.tensor([[0, 1]])
    t_probs = torch.tensor([[0.5, 0.3]])
    kl, stats = topk_other_kl(s, mapped, t_probs)
    assert kl.item() == pytest.approx(0.0, abs=1e-5)
    assert stats["teacher_mapped_mass"] == pytest.approx(0.8)
    assert stats["teacher_other_mass"] == pytest.approx(0.2)


def test_topk_other_kl_hand_computed():
    # teacher partition: {A: .6, B: .2, OTHER: .2}; student: {A: .3, B: .3, OTHER: .4}
    s = _logprobs([0.3, 0.3, 0.4])
    kl, _ = topk_other_kl(s, torch.tensor([[0, 1]]), torch.tensor([[0.6, 0.2]]))
    expected = (
        0.6 * math.log(0.6 / 0.3) + 0.2 * math.log(0.2 / 0.3) + 0.2 * math.log(0.2 / 0.4)
    )
    assert kl.item() == pytest.approx(expected, rel=1e-5)


def test_topk_other_kl_unmapped_mass_goes_to_other():
    # teacher top-2: first maps to student id 0 (p=.5), second unmapped (p=.3)
    # teacher partition: {A: .5, OTHER: .5}
    s = _logprobs([0.5, 0.25, 0.25])
    kl, stats = topk_other_kl(s, torch.tensor([[0, -1]]), torch.tensor([[0.5, 0.3]]))
    expected = 0.5 * math.log(0.5 / 0.5) + 0.5 * math.log(0.5 / 0.5)
    assert kl.item() == pytest.approx(expected, abs=1e-5)
    assert stats["teacher_mapped_mass"] == pytest.approx(0.5)
    assert stats["mapped_events_per_pos"] == pytest.approx(1.0)


def test_topk_other_kl_nonnegative_random():
    torch.manual_seed(0)
    for _ in range(20):
        s = torch.log_softmax(torch.randn(4, 10), dim=-1)
        mapped = torch.randint(-1, 10, (4, 5))
        t_raw = torch.rand(4, 5) * 0.15
        kl, _ = topk_other_kl(s, mapped, t_raw)
        assert (kl > -1e-5).all(), "forward KL on a valid partition must be >= 0"


def test_topk_other_kl_gradient_flows():
    logits = torch.randn(2, 6, requires_grad=True)
    s = torch.log_softmax(logits, dim=-1)
    kl, _ = topk_other_kl(s, torch.tensor([[0, 2], [1, -1]]), torch.rand(2, 2) * 0.3)
    kl.sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
