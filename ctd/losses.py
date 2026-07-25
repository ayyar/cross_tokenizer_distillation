"""Cross-tokenizer KD losses for the pilot arms.

Each loss documents its exact objective, reduction, and tail treatment
(proposal section 2.1). No shared alpha: scales differ across losses, so
mixing weights are calibrated per arm (see scripts/train_pilot.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-8
LOG_ONE_MINUS_CLAMP = 1e-6  # keeps log(1 - p) finite for near-certain chunks


def alm_binary_kl(
    s_chunk_logprob: torch.Tensor, t_chunk_logprob: torch.Tensor
) -> torch.Tensor:
    """Binarized chunk-likelihood KL (A4-preliminary, ALM without debiasing).

    Per aligned chunk, KL between the teacher's and student's Bernoulli
    {p(chunk), 1 - p(chunk)}:

        p_T log(p_T/p_S) + (1 - p_T) log((1-p_T)/(1-p_S))

    computed from chunk log-probabilities (sums of token conditionals inside
    the chunk). This is the ALM paper's binarized divergence WITHOUT the
    outcome-debiasing term (which needs endpoint boundary-start mass the
    current cache does not store) — run notes must label it A4-prelim.

    s_chunk_logprob: [C] with grad; t_chunk_logprob: [C] no grad. Returns [C].
    """
    t_lp = t_chunk_logprob.float().clamp(max=-LOG_ONE_MINUS_CLAMP)
    s_lp = s_chunk_logprob.float().clamp(max=-LOG_ONE_MINUS_CLAMP)
    p_t = t_lp.exp()
    log1m_t = torch.log1p(-p_t)
    log1m_s = torch.log1p(-s_lp.exp())
    return p_t * (t_lp - s_lp) + (1.0 - p_t) * (log1m_t - log1m_s)


def alm_log_huber(
    s_chunk_logprob: torch.Tensor,
    t_chunk_logprob: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    """A4b surrogate: Huber on (student - teacher) chunk log-probabilities.

    Not ALM (drops the complement probability; reweights rare vs common
    chunks) — kept as the explicitly named ablation the proposal specifies.
    Returns per-chunk loss [C].
    """
    return F.huber_loss(
        s_chunk_logprob.float(),
        t_chunk_logprob.float(),
        reduction="none",
        delta=delta,
    )


def uld_wasserstein_cached(
    student_logits: torch.Tensor,
    head_probs: torch.Tensor,
    tail_counts: torch.Tensor,
) -> torch.Tensor:
    """ULD W1 against the sorted-cache teacher (head + histogram tail).

    Same objective as uld_wasserstein, but the teacher's sorted probability
    vector is reconstructed from the validated cache (ctd.uldcache): exact
    descending top-K head plus histogram-reconstructed tail. Ranks past the
    student vocabulary contribute |0 - t_rank| = teacher mass beyond rank Vs,
    a constant with no student gradient — added in closed form instead of
    materializing 150k columns.

    student_logits: [N, Vs] raw logits (grad). head_probs: [N, K] descending.
    tail_counts: [N, N_BINS] int. Returns per-position W1, [N].
    """
    from .uldcache import reconstruct_sorted_tail

    s = F.softmax(student_logits.float(), dim=-1)
    s_sorted = torch.sort(s, dim=-1, descending=True).values
    vs = s_sorted.shape[-1]
    k = head_probs.shape[-1]
    t_head = head_probs.float()
    t_tail = reconstruct_sorted_tail(tail_counts, vs - k)
    t_vec = torch.cat([t_head, t_tail], dim=-1)  # [N, Vs]
    beyond_vs = (1.0 - t_vec.sum(dim=-1)).clamp_min(0.0)  # constant, no grad
    return (s_sorted - t_vec).abs().sum(dim=-1) + beyond_vs


def uld_wasserstein(
    student_logits: torch.Tensor, teacher_probs: torch.Tensor
) -> torch.Tensor:
    """ULD (Boizard et al. 2024): Wasserstein-1 between sorted probability
    vectors, padded to the longer vocabulary with zeros.

    student_logits: [N, Vs] raw logits (grad flows through softmax + sort).
    teacher_probs:  [N, Vt] full probabilities (no grad).
    Returns per-position W1, [N]. Token identity is ignored by construction —
    the loss is invariant to any id permutation on either side.
    """
    s = F.softmax(student_logits.float(), dim=-1)
    t = teacher_probs.float()
    vs, vt = s.shape[-1], t.shape[-1]
    v = max(vs, vt)
    if vs < v:
        s = F.pad(s, (0, v - vs))
    if vt < v:
        t = F.pad(t, (0, v - vt))
    s_sorted = torch.sort(s, dim=-1, descending=True).values
    t_sorted = torch.sort(t, dim=-1, descending=True).values
    return (s_sorted - t_sorted).abs().sum(dim=-1)


def topk_other_kl(
    student_logprobs: torch.Tensor,
    mapped_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Shared-string top-k + OTHER forward KL at common byte boundaries (A3).

    Partition at each position: {teacher top-k tokens that exact-byte-map to
    a student token} ∪ {OTHER}. Teacher OTHER = 1 - (mapped top-k mass);
    student OTHER = 1 - (its mass on the mapped ids). Both partitions sum to
    1 by construction, so this is a valid forward KL: sum_i t_i log(t_i/s_i).

    student_logprobs: [N, Vs] log-probabilities (from log_softmax).
    mapped_ids:       [N, K] student ids for the teacher top-k, -1 = unmapped.
    teacher_topk_probs: [N, K] teacher probabilities of its top-k (no grad).

    Returns (per-position KL [N], coverage stats). Unmapped teacher top-k
    entries contribute their mass to teacher OTHER (they are not events the
    student can express as single tokens).
    """
    valid = mapped_ids >= 0
    t_mapped = teacher_topk_probs.float() * valid  # zero out unmapped
    t_other = (1.0 - t_mapped.sum(dim=-1)).clamp_min(0.0)

    gather_ids = mapped_ids.clamp_min(0)
    s_mapped = student_logprobs.float().gather(-1, gather_ids).exp() * valid
    s_other = (1.0 - s_mapped.sum(dim=-1)).clamp_min(EPS)

    # Mapped-event terms; where t_mapped == 0 the term is 0 (t log t/s -> 0).
    ratio = (t_mapped.clamp_min(EPS) / s_mapped.clamp_min(EPS)).log()
    kl = (t_mapped * ratio).sum(dim=-1) + t_other * (
        t_other.clamp_min(EPS) / s_other
    ).log()

    stats = {
        "teacher_mapped_mass": t_mapped.sum(dim=-1).mean().item(),
        "teacher_other_mass": t_other.mean().item(),
        "student_mapped_mass": s_mapped.sum(dim=-1).mean().item(),
        "mapped_events_per_pos": valid.float().sum(dim=-1).mean().item(),
    }
    return kl, stats
