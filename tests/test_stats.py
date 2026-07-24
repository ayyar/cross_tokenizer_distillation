import math

import pytest

from ctd.bpb import DocScore, LN2
from ctd.stats import paired_bpb_diff


def make_scores(bpbs_and_bytes):
    return [
        DocScore(n_bytes=nb, n_tokens=nb, n_tokens_scored=nb, nll_nats=bpb * nb * LN2)
        for bpb, nb in bpbs_and_bytes
    ]


def test_identical_arms_give_zero_diff_and_degenerate_ci():
    a = make_scores([(2.0, 100), (3.0, 50), (1.5, 200)])
    d = paired_bpb_diff(a, a, n_boot=500, seed=0)
    assert d.diff == 0.0
    assert d.ci_low == d.ci_high == 0.0


def test_constant_shift_recovered_exactly():
    a = make_scores([(2.0, 100), (3.0, 50), (1.5, 200)])
    b = make_scores([(2.5, 100), (3.5, 50), (2.0, 200)])  # +0.5 BPB everywhere
    d = paired_bpb_diff(a, b, n_boot=500, seed=0)
    assert d.diff == pytest.approx(-0.5, abs=1e-12)
    # a constant per-doc shift survives any resample: CI collapses onto -0.5
    assert d.ci_low == pytest.approx(-0.5, abs=1e-9)
    assert d.ci_high == pytest.approx(-0.5, abs=1e-9)


def test_diff_is_corpus_level_not_mean_of_docs():
    # big doc dominates corpus BPB; a naive mean-of-per-doc-diffs would say 0
    a = make_scores([(1.0, 1000), (3.0, 10)])
    b = make_scores([(2.0, 1000), (2.0, 10)])
    d = paired_bpb_diff(a, b, n_boot=100, seed=0)
    corpus_a = (1.0 * 1000 + 3.0 * 10) / 1010
    corpus_b = (2.0 * 1000 + 2.0 * 10) / 1010
    assert d.diff == pytest.approx(corpus_a - corpus_b)
    assert d.diff < 0


def test_bootstrap_ci_covers_noisy_null():
    import random

    rng = random.Random(0)
    pairs_a, pairs_b = [], []
    for _ in range(200):
        nb = rng.randint(50, 500)
        base = rng.uniform(1.0, 3.0)
        pairs_a.append((base + rng.gauss(0, 0.05), nb))
        pairs_b.append((base + rng.gauss(0, 0.05), nb))
    d = paired_bpb_diff(make_scores(pairs_a), make_scores(pairs_b), n_boot=1000, seed=1)
    assert d.ci_low < 0.0 < d.ci_high  # null effect: CI straddles zero
    assert not math.isclose(d.ci_low, d.ci_high)


def test_misaligned_documents_rejected():
    a = make_scores([(2.0, 100)])
    b = make_scores([(2.0, 101)])
    with pytest.raises(ValueError, match="not aligned"):
        paired_bpb_diff(a, b)
    with pytest.raises(ValueError, match="length"):
        paired_bpb_diff(a, a + a)
