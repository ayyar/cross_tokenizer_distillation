#!/usr/bin/env bash
# Scale-up: grid winner(s) vs CE at 4x data, 3 seeds (proposal's data-scale
# ablation). Grid context (pilot scale, seed 0): ce 0.84053; best KD arm
# alm_huber bs0.3 at 0.84154; alm_bkl bs0.3 at 0.84176. No KD arm beat CE
# in-distribution; ALM-family degraded least per unit teacher weight.
set -euo pipefail
cd "$(dirname "$0")/.."

BIG="--train-file data/train_big.jsonl.gz --align-cache data/align_cache_big.pkl \
     --cache-dir data/teacher_cache/qwen3-4b-base-big-k128 --group scaleup-4x"
T=scaleup,4x-data

for SEED in 0 1 2; do
  uv run scripts/train_ablate.py $BIG --arm ce --seed $SEED \
    --run-name "scale-ce-seed$SEED" --tags "$T,control" --note \
"4x-data CE control (seed $SEED): the bar the ALM arms must clear. Also measures how much fresh same-distribution data alone moves BPB from the pilot-scale ce (0.84053)."
  uv run scripts/train_ablate.py $BIG --arm alm_huber --beta-scale 0.3 --seed $SEED \
    --run-name "scale-almhuber-bs0.3-seed$SEED" --tags "$T,alm,a4b" --note \
"Grid winner A4b (Huber on chunk logprob diff, bs0.3; pilot-scale 0.84154, -0.0010 behind CE) at 4x data (seed $SEED). Question under test: does the CE-ALM gap close, cross, or widen with data? 3 seeds give the error bar the pilot lacked."
  uv run scripts/train_ablate.py $BIG --arm alm_bkl --beta-scale 0.3 --seed $SEED \
    --run-name "scale-almbkl-bs0.3-seed$SEED" --tags "$T,alm,a4-prelim" --note \
"A4-prelim (binarized chunk KL, no debiasing, bs0.3; pilot-scale 0.84176) at 4x data (seed $SEED). Tests whether the objective-form gap vs the Huber surrogate (which the proposal expected to LOSE, not win) persists at scale."
done
echo "scaleup complete"
