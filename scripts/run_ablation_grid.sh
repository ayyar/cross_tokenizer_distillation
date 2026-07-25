#!/usr/bin/env bash
# Ablation grid (pilot follow-up, proposal section 5): seed 0, pilot-identical
# loader and token budget (2.80M student tokens). Every run carries its
# hypothesis in --note (-> W&B run notes) and tags for filtering.
#
# Ordering: cheap refactor gate first, then the beta sweep the Gate-4 failure
# demanded, then k, then the two new arms. Sequential — one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

CACHE=data/teacher_cache/qwen3-4b-base-k128
T=ablation,pilot-scale

run() { echo "=== RUN: $1 $2 $3 $4 ==="; uv run scripts/train_ablate.py --cache-dir "$CACHE" --seed 0 "$@"; }

# 1. Refactor gate: the new script must reproduce the pilot CE control.
run --arm ce --tags "$T,refactor-gate" --note \
"Refactor gate: train_ablate.py with identical loader/seed must reproduce the pilot CE control (BPB 0.8405) within seed-noise (~0.001). If not, every other grid number is suspect."

# 2-5. sskl beta sweep (Gate-4 candidate cause (a): equal-weight calibration
# overdrives KD).
run --arm sskl --k 32 --beta-scale 1.0 --tags "$T,beta-sweep" --note \
"Replication of pilot sskl (beta=calibrated, ~4.2) under the ablate script: expected to again LOSE to CE (~0.8476), anchoring the beta sweep."
run --arm sskl --k 32 --beta-scale 0.3 --tags "$T,beta-sweep" --note \
"Hypothesis (Gate-4 cause a): equal-weight beta calibration overdrives KD; at 0.3x the KD term should stop hurting and may start helping vs CE 0.8405."
run --arm sskl --k 32 --beta-scale 0.1 --tags "$T,beta-sweep" --note \
"Beta sweep point 0.1x: if the KD-weight hypothesis is right, BPB should be monotically closer to CE as beta shrinks, with any KD benefit appearing as a dip below CE somewhere on this axis."
run --arm sskl --k 32 --beta-scale 0.03 --tags "$T,beta-sweep" --note \
"Beta sweep floor 0.03x: near-CE behavior expected; distinguishes 'KD merely diluted' from 'KD helpful at low weight'. If 0.03x beats CE while 0.1-0.3x do not, the effect is noise-level."

# 6-7. k ablation (Gate-4 candidate cause (b): top-32 truncation puts ~9-13%
# of teacher mass into OTHER).
run --arm sskl --k 128 --beta-scale 1.0 --tags "$T,k-sweep" --note \
"Hypothesis (Gate-4 cause b): at k=128 the OTHER bucket shrinks (measured top-128 coverage 0.98 vs 0.91 at k=32), so the diffuse-mass gradient artifact should weaken. Compared at calibrated beta against sskl k=32 bs1.0."
run --arm sskl --k 128 --beta-scale 0.3 --tags "$T,k-sweep" --note \
"k=128 at the softened weight 0.3x: tests whether truncation (b) and over-weighting (a) interact — the best sskl configuration if both causes are real."

# 8-9. Cached ULD (replaces the 184 tok/s online path; cache design passed
# the W1 error gate at 0.0089).
run --arm uld --beta-scale 1.0 --tags "$T,uld-cached" --note \
"Cached ULD at calibrated beta: must land near the online-teacher pilot uld (0.8500) while running ~25x faster — validates the sorted-cache approximation end to end in training, not just in the offline gate."
run --arm uld --beta-scale 0.3 --tags "$T,uld-cached" --note \
"Cached ULD at 0.3x weight: same over-weighting hypothesis as the sskl sweep, applied to the identity-free loss."

# 10-13. ALM arms (the paper's method, arXiv:2503.20083). alm_bkl is
# A4-preliminary: binarized chunk-likelihood KL WITHOUT outcome debiasing
# (cache lacks endpoint boundary-start mass). alm_huber is A4b exactly.
run --arm alm_bkl --beta-scale 1.0 --tags "$T,alm,a4-prelim" --note \
"A4-prelim (ALM binarized chunk KL, no debiasing) at calibrated beta. Hypothesis: chunk-likelihood matching transfers signal the token-level partitions cannot (teacher mass never leaves its own event space), so it should degrade less than sskl/uld did at bs1.0."
run --arm alm_bkl --beta-scale 0.3 --tags "$T,alm,a4-prelim" --note \
"A4-prelim at 0.3x: the primary candidate for a first KD arm that beats CE, combining the paper's objective with the softened weight."
run --arm alm_huber --beta-scale 1.0 --tags "$T,alm,a4b" --note \
"A4b (Huber on chunk logprob difference) at calibrated beta: the surrogate the proposal demotes to an ablation. Comparison alm_bkl vs alm_huber at equal weight measures what the binarized-KL form is worth."
run --arm alm_huber --beta-scale 0.3 --tags "$T,alm,a4b" --note \
"A4b at 0.3x: completes the 2x2 (objective x weight) for the ALM pair."

echo "grid complete"
