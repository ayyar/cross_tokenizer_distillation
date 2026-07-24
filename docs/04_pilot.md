# Pilot phase: first cross-tokenizer KD signals + cache gates

![pilot](diagrams/pilot.svg)

*Source: [diagrams/pilot.dot](diagrams/pilot.dot). This implements the
proposal §5 pilot for two of the cheaper arms; faithful ALM, SeqKD, and the
control pairs are deliberately later work.*

## What runs

Three arms on SmolLM2-135M over the frozen train slice, sharing one loader —
the **first ≤1024 student tokens of each document**. First chunks start at
byte 0, so the student's chunk-local context and the teacher cache's
full-prefix context are *identical* — no conditioning mismatch. (Packing, as
used by A0, would break that correspondence; the pilot therefore has its own
CE control rather than reusing A0.)

| arm | loss | teacher path |
|---|---|---|
| `ce` | CE only | none (control) |
| `sskl` | CE + β·KL over {byte-mapped top-32} ∪ {OTHER} at common boundaries | memmapped cache |
| `uld` | CE + β·W1 between sorted distributions at common boundaries (subsampled ≤1024/batch) | online forward (full 151,936-way, no approximation) |

β is auto-calibrated per arm: steps 0–9 train CE-only while KD magnitudes
are measured; β freezes at mean(CE)/mean(KD) — the proposal's per-method
loss-scale calibration, executed rather than hand-waved.

## Teacher cache

`scripts/score_teacher.py` writes contiguous memmapped arrays (top-32
ids/probs, observed-token logprob for future ALM, byte-span ends) with a
manifest of per-doc offsets and measured throughput. Row *i* is the
distribution after consuming tokens 0..*i*; strided windows guarantee ≥1024
context tokens per row. First-chunk training uses only rows with full
untruncated context.

## Gates (measured, committed)

`scripts/measure_cache_error.py` streams full-vocabulary distributions on a
30-doc subsample and writes
[artifacts/cache_error_report.json](artifacts/cache_error_report.json):
top-k coverage, byte-mappable mass (full-vocab and within top-32),
re-temperature TV error at τ=2, sorted-cache reconstruction error for the
future ULD cache, and a cache round-trip check.

Measured on 25,378 positions (30 docs, full context):

| gate | result | verdict |
|---|---|---|
| top-32 coverage | mean 0.909, p10 0.738 | ~9% of mass beyond top-32 on average, >26% at p10 — truncation is material; k must be revisited per-arm |
| byte-mappable mass (full vocab) | mean 0.957 | shared-support KD is viable for this pair |
| mapped mass within top-32 | mean 0.871 | A3 partition names 87% of mass; the rest is a real OTHER event, not noise |
| **re-temperature τ=2, TV vs exact** | **mean 0.635** | **FAIL — cache-only re-temperaturing is unusable.** Empirically confirms the review's claim: the truncated tail's mass explodes under p^(1/τ). Temperature ablations require online teacher or a far richer cache |
| ULD cache (sorted top-128 + 32-bin log-histogram) | W1 error mean 0.0089 | viable — small vs typical W1 magnitudes; the planned A2 cache design passes |
| cache round-trip (recompute vs stored fp16) | max |Δp| 2.4e-4 | consistent with fp16 rounding; cache is faithful |

The τ=2 failure is the pilot's most valuable single number: it converts a
reviewer's theoretical objection into a measured design constraint *before*
any temperature ablation was run on a broken approximation.

## Pilot results

2.80M student tokens per arm (first chunks; 2.67M aligned boundaries = 95.3%
of chunk tokens), seed 0, identical data order:

| arm | final held-out BPB ↓ | β (calibrated) | tokens/s | wall |
|---|---|---|---|---|
| `ce` (control) | **0.8405** | — | 21,114 | 2.2 min |
| `sskl` | 0.8476 | 4.17 | 4,701 | 9.9 min |
| `uld` | 0.8500 | 7.02 | **184** | 4.2 h |

**Gate verdicts (proposal §5):**

- **Gate 4 (each KD arm beats its own CE control): FAILED.** Both KD arms
  end slightly *worse* than CE at this configuration. Per the proposal, this
  blocks the 100M-token scale-up until understood. Candidate causes, in
  rough priority for the follow-up sweep: (a) β calibrated to equal CE/KD
  weight is likely too aggressive — an α/β sweep is the designed next step;
  (b) top-32+OTHER truncation puts ~9–13% of teacher mass into OTHER, whose
  gradient pushes the student toward diffuse mass; (c) the setting has
  almost no CE headroom (in-distribution FineWeb-Edu on a student pretrained
  on it — A0 moved BPB by only −0.0015), so any KD bias shows as regression;
  (d) single seed — though the deltas exceed the observed A0-vs-pilot-ce
  loader difference (0.8403 vs 0.8405) by ~5×.
- **Gate 1 (throughput): ULD online-teacher path is infeasible at scale**
  (184 tok/s ⇒ ~450 GPU-h for one full-study 3-seed arm). The sorted-cache
  ULD design — which passed the W1-error gate (0.0089) — is now *required*,
  not optional. `sskl` at 4,701 tok/s projects to ~6 h per 100M-token run:
  acceptable.
- **Gate 2 (cache error): measured** (table above); τ-ablations need online
  teacher; k=32 truncation is material and becomes a swept parameter.
- **Gate 3 (loss scales): measured** — β_sskl 4.17, β_uld 7.02; the raw
  loss magnitudes differ ~7× between methods, confirming that a shared α
  across arms would have been meaningless.

**Bottom line:** the pilot machinery works end to end (teacher cache, byte
alignment, both losses, calibration, W&B), and it correctly *stopped* the
study from scaling up a configuration where distillation currently loses to
plain CE. The next iteration is a β/k sweep on `sskl` (the cheap arm) and a
cached-ULD implementation — both at pilot scale, both gated the same way.

## Caveats this phase accepts (and records)

- Only document first-chunks are trained (~70% of slice tokens): clean
  context alignment was prioritized over token count. Continuation-chunk
  handling (context-overlap windows) is future loader work.
- ULD is applied at common byte boundaries only, and subsampled within a
  batch for sort memory; coverage is logged per run.
- Single seed. Pilot outcomes are directional gates, not findings.
