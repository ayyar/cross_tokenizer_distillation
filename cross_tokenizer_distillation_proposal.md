# Cross-Tokenizer Logit Distillation: A Rigorous Small-Scale Prototype

**Goal.** Empirically compare methods for distilling dense probabilistic signal (logits) across tokenizer boundaries, using small permissively-licensed models on a single RTX 4090 (24 GB), with an M1 Max (64 GB) fallback path. The deliverable is not a strong model — it is a clean, reproducible ablation study that answers: *how much of the same-tokenizer KD benefit can each cross-tokenizer method recover, and at what implementation cost?*

---

## 1. Model Selection

All models below are Apache 2.0. The teacher/student pair is chosen so the tokenizers are genuinely different families (different vocab size, different merges, different pre-tokenization), which is the regime that matters.

| Role | Model | Params | Tokenizer | Vocab |
|---|---|---|---|---|
| Teacher | Qwen3-4B-Instruct | 4.0 B | Qwen BPE | 151,669 |
| Student (primary) | SmolLM2-360M | 360 M | SmolLM/GPT-2-style BPE | 49,152 |
| Student (fast iteration) | SmolLM2-135M | 135 M | same as above | 49,152 |
| Control student | Qwen3-0.6B | 0.6 B | Qwen BPE (same as teacher) | 151,669 |

Why this setup:

- **The control pair (Qwen3-4B → Qwen3-0.6B) is the key rigor move.** It shares the teacher's tokenizer, so vanilla forward-KL KD runs unmodified. This gives us an *upper-bound reference*: the "cross-tokenizer tax" of each method is measured as the fraction of the (vanilla KD − CE baseline) gap it recovers, rather than an absolute number that would be confounded by model family.
- Qwen vs. SmolLM tokenizers diverge heavily on numbers, code, and non-English text — exactly where alignment-based methods are stressed.
- Teacher inference (4B, bf16, ~8 GB) and student training (360M + optimizer states, ~6–8 GB with bf16 + 8-bit Adam) fit comfortably and even concurrently on 24 GB.
- Verify licenses on the actual model cards at download time; the Qwen3 and SmolLM2 families are Apache 2.0 as of this writing, but individual checkpoints occasionally differ.

## 2. Methods Under Comparison (the arms)

| Arm | Signal | Cross-tokenizer? | Implementation cost |
|---|---|---|---|
| A0. CE on data | none (no teacher) | n/a | trivial |
| A1. SeqKD | teacher-generated text, CE only | yes | trivial |
| A2. ULD | sorted-probability optimal transport | yes | low |
| A3. Aligned-span KL | KL over shared-vocab tokens at aligned positions | yes | medium |
| A4. ALM-style span likelihood matching | span-level log-likelihood matching at resync boundaries | yes | medium-high |
| A5. Vanilla KD (control pair only) | full forward KL, top-k | no | low |
| A6 (stretch). Tokenizer transplant + vanilla KD | FVT-init teacher head on student vocab, LoRA heal, then A5 | converts problem away | high |

Method notes:

- **A2 (ULD, Boizard et al. 2024):** sort teacher and student next-token distributions, minimize a Wasserstein-1 distance between them. Ignores token identity; serves as the "cheapest dense signal" arm.
- **A3 (aligned-span KL, MinED-style):** dynamic-programming alignment of the two token sequences over identical text; at positions where both tokenizations close a common text boundary, apply KL restricted to the exact-string-match vocabulary intersection (empirically a large share of probability mass; we will measure and report the actual mass coverage). CE elsewhere.
- **A4 (ALM, Minixhofer et al. 2025):** find resynchronization points where both tokenizations agree on a byte offset; within each span, each model's span likelihood is the product of its conditional token probabilities; match span log-likelihoods (we will implement the simple L2/Huber variant on span log-probs, not the full paper machinery). This is the most principled arm and the main object of study.
- **A6 (stretch):** Fast Vocabulary Transfer initialization of the teacher's embeddings/LM head onto the SmolLM vocab, heal with LoRA (r=64, all linear layers) + full-rank embedding training on ~0.5–1 B tokens with 8-bit Adam. Feasible on 24 GB for a 4B model but expensive; only run if arms A2–A4 complete on schedule. Falls back to the Qwen3-1.7B teacher if memory is tight.

All logit-based arms use the standard mixed loss `L = α·L_KD(τ) + (1−α)·L_CE`, with temperature τ applied inside the KD term.

## 3. Data

- **Training:** 100 M tokens (student-tokenizer count) from a fixed, shuffled slice of FineWeb-Edu, plus a 10% mix of SmolTalk instruction data run through the teacher's chat template for the SeqKD arm. Identical raw *text* for every arm — tokenization differs by construction, so budgets are matched in bytes, not tokens.
- **Teacher logits, precomputed offline:** top-k logprobs per position with k=32 (int32 ids + fp16 values ≈ 192 B/token ≈ ~19 GB per 100 M tokens) plus a scalar remainder mass. One vLLM scoring pass with `prompt_logprobs`; roughly 2–4 GPU-hours for 100 M tokens on the 4090.
- **Held-out:** 2 M tokens of FineWeb-Edu, disjoint at the document level.

## 4. Evaluation

Because perplexity is not comparable across tokenizers, the primary language-modeling metric is **bits-per-byte (BPB)** on the held-out set. Secondary metrics, via lm-eval-harness (0-shot): HellaSwag, ARC-Easy, ARC-Challenge, PIQA, Winogrande. Tertiary diagnostics: teacher–student next-byte agreement rate on held-out text, and per-arm loss curves at matched byte budgets.

Small models on small budgets produce noisy benchmark deltas, so: the headline comparisons (A0 vs A2 vs A3 vs A4) run with **3 seeds each**; secondary ablations run with 1 seed and are interpreted directionally only. We report mean ± range, and we pre-register the primary metric (BPB) before running to avoid metric shopping.

## 5. Ablation Grid

Primary question — method comparison (3 seeds, 360M student, 100 M tokens):

| Factor | Values |
|---|---|
| Method | A0, A1, A2, A3, A4 (+ A5 on control pair) |

Secondary ablations (1 seed, 135M student, 25 M tokens unless noted):

| Factor | Values | Question |
|---|---|---|
| top-k | 16 / 32 / 128 | how much tail matters through alignment |
| Temperature τ | 1 / 2 | standard KD sensitivity |
| α (KD weight) | 0.3 / 0.5 / 1.0 | does dense cross-tokenizer signal tolerate α=1? |
| Data scale | 25 M / 100 M tokens (360M student, A4 vs A0) | does the KD advantage grow or shrink with data |
| Vocab-overlap restriction (A3) | exact-match ∩ vs. byte-level remap | is the mass lost to non-overlap the binding constraint |

Explicitly out of scope: on-policy/GKD variants (requires online teacher inference; noted as future work), RLHF-style post-training, and any attempt at competitive benchmark numbers.

## 6. Compute & Storage Budget (RTX 4090)

Rough arithmetic at ~6ND training FLOPs and ~50% MFU:

| Item | Estimate |
|---|---|
| One 360M-student run, 100 M tokens | ~1.5–2.5 h |
| One 135M-student run, 25 M tokens | ~15–25 min |
| Teacher scoring pass (100 M tokens, top-32) | ~2–4 h, once, reused by all arms |
| Headline grid: 5 arms × 3 seeds + control | ~35–50 GPU-hours |
| Secondary ablations (~12 runs) | ~6–10 GPU-hours |
| Storage: logits + checkpoints | ~60–80 GB |

Total: on the order of **50–70 GPU-hours** — a week or two of nights-and-weekends on one 4090. The A6 stretch arm adds roughly 30–60 GPU-hours and is the first thing cut.

**M1 Max 64 GB fallback:** the same study runs under MLX (or PyTorch MPS) with the 135M student and 25 M-token budgets throughout; expect ~5–10× wall-clock slowdown. Teacher scoring via MLX or llama.cpp with logprob output. The design is unchanged; only scale shrinks. Recommended only if the 4090 is unavailable.

## 7. Implementation Plan

1. **Week 1 — Infrastructure + baselines.** Data pipeline; teacher scoring pass; top-k logit store (memory-mapped shards); A0 and A1 running end-to-end; eval harness wired to BPB + lm-eval. Unit tests for the byte-offset machinery: for random documents, assert both tokenizations reconstruct identical bytes and that resync points are correctly detected (this is where silent bugs live).
2. **Week 2 — ULD + aligned KL.** Implement A2 and A3; verify A5 on the control pair reproduces the expected vanilla-KD gain (if it doesn't, stop and debug before touching cross-tokenizer arms).
3. **Week 3 — ALM.** Implement A4; run the headline 3-seed grid.
4. **Week 4 — Ablations + write-up.** Secondary grid, analysis, short report with loss curves, BPB table, and recovered-gap fractions. A6 only if ahead of schedule.

## 8. Risks & Mitigations

- **Alignment bugs produce plausible-looking but wrong losses.** Mitigation: byte-reconstruction unit tests, plus a "self-distillation sanity check" — run A3/A4 with teacher = student model; the loss should be ~0 at aligned positions.
- **Chat-template mismatch** between Qwen and SmolLM instruction formats contaminates the instruction mix. Mitigation: strip templates and distill on plain text for logit arms; templates only in the SeqKD arm.
- **ULD training instability** (known sensitivity to the OT loss scale). Mitigation: loss-scale sweep on the 135M student before committing seeds.
- **Noise swamps effect sizes.** Mitigation: BPB (low-variance) as the primary metric; seeds on headline arms; matched byte budgets; fixed data order per seed.
- **The control-pair gap itself is small** (Qwen3-0.6B is already strong for its size), compressing the dynamic range of "recovered fraction." Mitigation: if (A5 − A0) < 2× seed noise on the control pair, shrink the student (Qwen3-0.6B → a truncated/from-scratch variant) or cut the CE data budget so the teacher has something to teach.

## 9. Expected Contributions

A small, reproducible codebase and report establishing, at matched byte budgets on permissive models: (i) the vanilla-KD upper bound on a control pair; (ii) the fraction of that gap recovered by ULD, aligned-span KL, and ALM-style matching; (iii) sensitivity of the best method to top-k, temperature, and loss mixing; and (iv) practical notes on where alignment actually breaks (numbers, code, whitespace) with measured shared-vocab mass coverage.

## 10. Key References

- Boizard et al., 2024 — *Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss* (ULD).
- Wan et al., 2024 — *FuseLLM / knowledge fusion*, MinED-style token alignment.
- Minixhofer et al., 2025 — *Approximate Likelihood Matching for cross-tokenizer distillation* (ALM); also ZeTT (2024) for zero-shot tokenizer transfer.
- Gee et al., 2022 — *Fast Vocabulary Transfer* (FVT) for embedding initialization.
- Agarwal et al., 2024 — *GKD: Generalized Knowledge Distillation* (for the on-policy future-work section).
