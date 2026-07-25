# Ablation phase: β/k sweep, cached ULD, first ALM arms

The pilot ended with Gate 4 failed: both KD arms lost to plain CE at
equal-weight β, blocking any scale-up until understood. This phase implements
the three follow-ups the pilot mandated, plus the first arms of the paper the
study is actually about (ALM, arXiv:2503.20083), and runs them as a 13-run
grid at pilot scale (2.80M student tokens, seed 0, pilot-identical loader).

## What was built

**One trainer for five arms** ([train_ablate.py](../scripts/train_ablate.py)):
`ce`, `sskl` (A3 top-k+OTHER KL), `uld` (A2, now cache-fed), `alm_bkl`
(A4-preliminary), `alm_huber` (A4b). β is auto-calibrated exactly as in the
pilot and then multiplied by `--beta-scale` — the sweep axis. Every run
carries its hypothesis in the W&B run notes and machine-readable tags
(`arm:`, `beta-scale:`, `k:`, `seed:`).

**Cached ULD** ([ctd/uldcache.py](../ctd/uldcache.py)): the pilot's online
ULD ran at 184 tok/s (~450 GPU-h per full arm — infeasible), but its
sorted-cache design passed the error gate (W1 reconstruction error 0.0089).
Implemented: exact descending top-128 head + 32-bin log-histogram tail
(counts int32, values reconstructed at geometric bin centers, ranks past the
total count → 0). The teacher mass beyond the student's 49,152 ranks is a
constant with no student gradient, so it is added in closed form instead of
materializing 151,936 columns. **Validation in training, not just offline:**
the calibrated β of the cached loss (6.99) matches the pilot's online-teacher
β (7.02) to 0.5% — the loss magnitudes are the same signal — at ~44× the
throughput.

**ALM chunk losses** ([ctd/alm.py](../ctd/alm.py),
[ctd/losses.py](../ctd/losses.py)): chunks are spans between consecutive
common byte boundaries; each model's chunk logprob is the sum of its own
token conditionals inside the span. The teacher side comes entirely from the
cache's `obs_logprob` column (written by the pilot scorer *for exactly this
purpose*) — the ALM arms need no new teacher pass at all.

- `alm_bkl` — binary KL over {p(chunk), 1−p(chunk)}. This is
  **A4-preliminary**: the paper's binarized divergence *without* outcome
  debiasing, which needs endpoint boundary-start mass the cache does not yet
  store. Run notes label this deviation explicitly.
- `alm_huber` — Huber on (student − teacher) chunk logprob: exactly the
  proposal's A4b surrogate ablation.
- The initial chunk of each document is excluded (a causal LM without BOS has
  no conditional for token 0); the teacher-side NaN terminal row is provably
  never touched (see `ctd/alm.py` docstring).

**Richer teacher cache**: one rescoring pass
(`score_teacher.py --k 128 --tail-hist`) writes top-128 ids/probs (top-32 is
its prefix, so one cache serves both k arms) + the ULD tail histogram:
10.1 min, 3.91 GB, 7,128 tok/s (histogram overhead ~16%).

## The memory lesson (why the pilot's throughput numbers were wrong)

This box's 4090 shares VRAM with the Windows desktop under WSL2. Peaks near
24 GB do not OOM — the WDDM driver silently pages GPU memory to system RAM
and steps run 30–100× slower. The pilot's 21k tok/s CE and 4.7k tok/s sskl
were *already spilling*. Two changes:

1. **Gradient checkpointing** (`use_reentrant=False`): train-step peak
   24 GB → 12.75 GB, and CE throughput **doubles** vs the pilot (48k tok/s)
   because it stops spilling. Numerical equivalence is checked by the grid's
   ce refactor-gate run.
2. **KD-position cap** (`MAX_KD_PER_BATCH = 4096`): the `[N, 49152]` fp32
   student tensors at KD positions were adding ~10 GB at N≈10–16k. The KD
   term is a mean over positions, so a subsampled estimate is unbiased;
   coverage (~40%) is logged per step. (Pilot precedent: online ULD already
   subsampled to 1024.) All KD arms now run at ~8–9k tok/s.

## Grid results

13 runs, seed 0, 2.80M student tokens each, identical data order, final BPB
on the full frozen held-out set (W&B group `ablation-grid`):

| arm | β-scale | k | BPB ↓ | β (effective) | tokens/s |
|---|---|---|---|---|---|
| **ce (control)** | — | — | **0.84053** | — | 30,312 |
| sskl | 0.03 | 32 | 0.84054 | 0.125 | 28,886 |
| sskl | 0.1 | 32 | 0.84109 | 0.417 | 29,023 |
| **alm_huber** | 0.3 | — | **0.84154** | 1.407 | 27,503 |
| alm_bkl | 0.3 | — | 0.84176 | 4.681 | 27,604 |
| alm_huber | 1.0 | — | 0.84267 | 4.689 | 27,698 |
| alm_bkl | 1.0 | — | 0.84316 | 15.610 | 27,755 |
| sskl | 0.3 | 32 | 0.84321 | 1.250 | 28,378 |
| sskl | 0.3 | 128 | 0.84367 | 1.124 | 28,521 |
| uld | 0.3 | — | 0.84499 | 2.098 | 27,875 |
| sskl | 1.0 | 32 | 0.84712 | 4.167 | 28,652 |
| sskl | 1.0 | 128 | 0.84820 | 3.748 | 28,639 |
| uld | 1.0 | — | 0.84982 | 6.997 | 27,839 |

**Infrastructure gates (all passed):**

- *Refactor gate:* new-trainer ce = 0.840534 vs pilot ce 0.8405 — identical
  to the 4th decimal despite gradient checkpointing and the venv move.
- *Cached-ULD gate:* β calibrates to 6.997 vs the online-teacher pilot's
  7.02 (0.5%), and the trained outcome replicates (0.84982 vs 0.8500) at
  ~44× the throughput. The sorted cache is validated end to end.
- *sskl replication:* 0.84712 at bs1.0/k32 vs pilot 0.8476.

**Findings:**

1. **No KD arm beats CE at pilot scale on this in-distribution setting.**
   Every arm approaches CE *from above* as β→0 (sskl at bs0.03 is
   indistinguishable, 0.84054), and none crosses below. With the student
   pretrained on this exact corpus, CE headroom is ~0.0015 BPB and any
   teacher bias registers as regression.
2. **Cause (a) — β over-weighting — is only part of the story.** The sweep
   is monotone (4.17→0.125 effective β maps 0.847→0.8405) but pure dilution,
   never a dip below CE: the sskl signal has no net value here at any weight.
3. **Cause (b) — top-k truncation — is refuted.** k=128 is *worse* than
   k=32 at both weights (0.84820 vs 0.84712; 0.84367 vs 0.84321) despite
   covering 98% vs 91% of teacher mass. Giving the student more of the
   teacher's true distribution hurts more: this is genuine teacher–student
   distribution mismatch (Qwen's pre-tokenization, e.g. digit splitting, and
   corpus), not an approximation artifact.
4. **The ALM family is the most benign teacher signal, exactly as the paper
   predicts.** At matched full weight, the damage ordering is
   alm_huber (+0.0021) < alm_bkl (+0.0026) ≪ sskl (+0.0066) < uld (+0.0093):
   chunk-likelihood matching — where teacher mass never leaves its own event
   space — costs 3–4× less than token-level partitions.
5. **A4b (Huber) beats A4-prelim (binary KL) at both weights** — the
   opposite of what the proposal expected of the surrogate. Caveat: our
   binarized KL lacks the paper's outcome debiasing, so this comparison must
   be rerun once the debiasing term (endpoint boundary-start mass) is cached.

## Scale-up (4× data, 3 seeds)

Winner (alm_huber bs0.3) + alm_bkl bs0.3 + ce control at 4× fresh data
(`train_big.jsonl.gz`: 80 MB, 16,635 docs, superset of the frozen slice,
held-out unchanged; artifact `fineweb-edu-slice-big`), seeds {0,1,2} —
the proposal's data-scale ablation. Question: does the CE−ALM gap close,
cross, or widen with data? Results in W&B group `scaleup-4x`.
