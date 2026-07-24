# Cross-Tokenizer Logit Distillation: A Rigorous Small-Scale Prototype (v2)

**Goal.** Empirically compare methods for distilling dense probabilistic signal (logits) across tokenizer boundaries, using small permissively-licensed models on a single RTX 4090 (24 GB), with an M1 Max (64 GB) fallback path. The deliverable is not a strong model — it is a clean, reproducible ablation study that answers: *how much of the same-tokenizer KD benefit can each cross-tokenizer method recover, and at what implementation cost?*

**Changelog v1 → v2 (in response to review).** (1) Replaced the single generic top-32 logit cache with arm-specific caches, since one truncated cache is mathematically insufficient for ULD, restricted KL, temperature ablations, and ALM debiasing. (2) The ALM arm now implements the published binarized-divergence objective with outcome debiasing, cross-checked against the authors' `tokenkit` implementation; the L2/Huber surrogate is demoted to an explicitly named ablation. (3) The Qwen control is no longer described as an upper bound; a second same-family control (SmolLM2-1.7B → SmolLM2-360M) is added and results are reported under several normalizations. (4) All models are now base checkpoints; instruction distillation is deferred to follow-up work. (5) SeqKD is redesigned to use the same raw corpus (teacher continuations of same-document prefixes) instead of a separate instruction mixture. (6) Per-arm loss objectives are specified exactly. (7) Controls get the same 3-seed treatment; compute/storage budgets are re-estimated per method with a mandatory throughput-and-approximation pilot before scale-up. (8) Validation adds a toy finite-state LM with enumerable string probabilities. (9) References updated with 2025–2026 work.

---

## 1. Model Selection

All models below are Apache 2.0 (verify on the actual model cards at download time; individual checkpoints occasionally differ). **All checkpoints are base models**, because the training data is plain web text (FineWeb-Edu); an instruction-tuned teacher would introduce a teacher/data distribution mismatch orthogonal to tokenization. Instruction distillation (instruct teacher, instruct students, consistently templated data) is an explicitly separate follow-up experiment.

| Role | Model | Params | Tokenizer | Tokenizer vocab | LM-head dim |
|---|---|---|---|---|---|
| Teacher | Qwen3-4B-Base | 4.0 B | Qwen BPE | 151,669 | 151,936 |
| Student (primary) | SmolLM2-360M | 360 M | SmolLM/GPT-2-style BPE | 49,152 | 49,152 |
| Student (fast iteration) | SmolLM2-135M | 135 M | same as above | 49,152 | 49,152 |
| Control student (same tokenizer as teacher) | Qwen3-0.6B-Base | 0.6 B | Qwen BPE | 151,669 | 151,936 |
| Same-family control teacher | SmolLM2-1.7B | 1.7 B | SmolLM BPE (same as students) | 49,152 | 49,152 |

Notes:

- The Qwen3 *tokenizer* defines 151,669 tokens; the model config pads the embedding/LM-head to 151,936. The head dimension is what governs KD softmax cost and cache index width; padded rows receive ~0 probability and are masked in all losses.
- Qwen vs. SmolLM tokenizers diverge heavily on numbers, code, and non-English text — exactly where alignment-based methods are stressed.
- Teacher inference (4B, bf16, ~8 GB) and student training (360M + optimizer states, ~6–8 GB with bf16 + 8-bit Adam) fit comfortably and even concurrently on 24 GB.

### 1.1 On the controls (what they can and cannot tell us)

Neither control is a causal estimate of the "tokenizer tax." Qwen3-4B → Qwen3-0.6B and Qwen3-4B → SmolLM2-360M differ not only in tokenization but in student architecture, parameter count, initialization, pretraining corpus, base-model quality, output-head cost, and teacher–student representational compatibility. Any ratio of (cross-tokenizer gain)/(same-tokenizer gain) is therefore a **descriptive normalization, not an upper-bound or causal claim**, and the report will say so explicitly.

To partially deconfound, we run **two** same-tokenizer controls:

- **C-Qwen:** Qwen3-4B-Base → Qwen3-0.6B-Base (shares the *teacher*; different student family).
- **C-Smol:** SmolLM2-1.7B → SmolLM2-360M (shares the *student* and its tokenizer; different, weaker teacher).

For every arm we report: (i) absolute BPB improvement over that student's CE baseline; (ii) improvement normalized by that student's available teacher–student BPB gap; (iii) the C-Smol same-tokenizer KD gain; (iv) the C-Qwen same-tokenizer KD gain. No single number is billed as "the" recovered fraction.

## 2. Methods Under Comparison (the arms)

| Arm | Name | Signal | Cross-tokenizer? | Cost |
|---|---|---|---|---|
| A0 | CE baseline | none (no teacher) | n/a | trivial |
| A1 | SeqKD | teacher-generated continuations, CE only | yes | low |
| A2 | ULD | sorted-probability optimal transport | yes | medium |
| A3 | Shared-string top-k KL | top-k + OTHER KL at common byte boundaries | yes | medium |
| A4 | ALM (faithful) | binarized chunk-likelihood divergence with outcome debiasing | yes | high |
| A4b | ALM-log-Huber (ablation) | Huber on chunk log-prob differences | yes | medium |
| A5q | Truncated forward KD (control C-Qwen) | top-k + OTHER forward KL, same tokenizer | no | low |
| A5s | Truncated forward KD (control C-Smol) | top-k + OTHER forward KL, same tokenizer | no | low |
| A6 (stretch) | Tokenizer transplant + KD | FVT-init teacher head on student vocab, LoRA heal, then A5 | converts problem away | high |

Method notes:

- **A1 (SeqKD, redesigned):** sample document prefixes from the *same* FineWeb-Edu slice used by all arms, generate teacher continuations (temperature/top-p fixed and reported), and train the student with CE on prefix+continuation, matching the other arms' *student training byte budget*. This is reported as a **data-transformation baseline**: it is the one arm whose training text differs from the raw corpus, and that is now by construction rather than by an unacknowledged instruction-data confound. No SmolTalk, no chat templates anywhere in this study.
- **A2 (ULD, Boizard et al. 2024):** Wasserstein-1 between the sorted teacher and student next-token probability vectors over padded vocabularies. The published loss depends on the *shape* of the probability tail, not just its mass, so a top-k + scalar-remainder cache cannot implement it faithfully. See §3.1 for the cache design and §5 for the measured-approximation-error gate.
- **A3 (shared-string top-k KL — renamed from "aligned-span KL / MinED-style"):** at positions where both tokenizations close a common byte boundary, build a position-specific common support S = {teacher top-k tokens that exact-string-match a student token} ∪ {OTHER}, assign each model p(OTHER) = 1 − Σ_{v∈S} p(v), and apply KL on that normalized partition. Without the OTHER event, "KL restricted to the intersection" is not a valid KL (the restricted vectors don't sum to 1). We report teacher mass coverage and the number of mapped singleton events per position. CE elsewhere.
- **A4 (ALM, Minixhofer et al., NeurIPS 2025):** the primary object of study, implemented **faithfully**: chunks are delimited where both tokenizations agree on a byte offset; each model's chunk probability is the product of its conditional token probabilities; the loss is a binarized f-divergence (binary KL, with binary JS as a variant) over {p(chunk), 1 − p(chunk)}, including the paper's outcome-debiasing term for tokenizer-induced conditioning differences at chunk endpoints. Our implementation is cross-checked against the authors' `tokenkit` on shared test inputs before any training run.
- **A4b (ALM-log-Huber):** the v1 surrogate — Huber loss on (teacher − student) chunk log-probabilities — kept as an explicitly named ablation. It drops the complement probability and reweights rare vs. common chunks, so it is *not* ALM; the comparison A4 vs. A4b is itself informative.
- **A5q/A5s (truncated forward KD):** forward KL on teacher top-k + OTHER over the shared vocabulary. This is deliberately **not** called "vanilla full KL": it is truncated KD, and the truncation error is measured on a full-logit pilot subset (§5) before any "reference gain" interpretation. If measured truncation error is non-negligible at k=32, we raise k for the controls or run full KL online for the control pair.
- **A6 (stretch):** Fast Vocabulary Transfer initialization of the teacher's embeddings/LM head onto the SmolLM vocab, heal with LoRA (r=64, all linear layers) + full-rank embedding training on ~0.5–1 B tokens with 8-bit Adam. Only run if A2–A4 complete on schedule. (X-Token's learned sparse projection is noted as the modern alternative; see §10.)

### 2.1 Exact loss specification per arm

There is no universal `L = α·L_KD(τ) + (1−α)·L_CE` in this study; that formula hides differences in reduction, scale, and temperature semantics that would make an α sweep measure arbitrary loss scale. Instead, each arm specifies:

| Arm | Objective | Reduction | Tail treatment | Temperature | τ² factor | Mixing with CE |
|---|---|---|---|---|---|---|
| A0 | CE | per student token | n/a | n/a | n/a | pure CE |
| A1 | CE on teacher continuations | per student token | n/a | generation temp reported | n/a | pure CE |
| A2 | Wasserstein-1 between sorted prob vectors | per student token (teacher probs aligned to nearest common byte boundary; skipped tokens counted and reported) | sorted top-K cache + tail quantiles; error measured | τ applied to *cached logits* before softmax; exact only where cache suffices, else pilot-measured error | no | L = L_CE + β·L_ULD, β from pilot loss-scale calibration |
| A3 | forward KL on {mapped top-k} ∪ {OTHER} | per common byte boundary | explicit OTHER event, both models | τ on the k cached logits + OTHER via renormalization (approximation documented) | yes, τ² on KD term | L = α·τ²·L_KL + (1−α)·L_CE |
| A4 | binary KL over {p(chunk), 1−p(chunk)} + outcome debiasing | per aligned chunk | exact (chunk probs need only observed-token logprobs + endpoint boundary mass) | chunk-probability temperature per the ALM paper (not ordinary softmax τ) | per paper | per paper; pure-distillation variant (α=1) included |
| A4b | Huber(log p_T(chunk) − log p_S(chunk)) | per aligned chunk | exact | none | no | L = α·L_Huber + (1−α)·L_CE |
| A5q/s | forward KL on {top-k} ∪ {OTHER} | per token | explicit OTHER | τ on cached logits + OTHER renormalization | yes | L = α·τ²·L_KL + (1−α)·L_CE |

Before the headline grid, each KD loss's typical scale and gradient-norm contribution is measured on the pilot (§5), and α/β are swept **per method** — a shared α across methods is meaningless when the loss units differ.

## 3. Data

- **Training:** a fixed, shuffled slice of FineWeb-Edu totaling a fixed **byte** budget (the byte count corresponding to ~100 M SmolLM2 tokens; ~85–95 M Qwen teacher tokens over the same bytes — to be measured, not assumed). Identical raw text for every arm, including SeqKD's prefixes. Budgets are matched in bytes because token counts are tokenizer-dependent.
- **Held-out:** the byte equivalent of ~2 M tokens of FineWeb-Edu, disjoint at the document level.

### 3.1 Arm-specific teacher caches (replaces the v1 single top-32 cache)

One generic top-32 + scalar-remainder cache cannot support these losses; each arm caches exactly the sufficient statistics its objective needs:

| Arm | Teacher information cached |
|---|---|
| A1 | Generated continuations + generation metadata (temp, top-p, seed) |
| A2 | Sorted top-K probabilities (K=256 for the primary run) **plus a quantized tail profile** (log-spaced quantiles of the remaining distribution); approximation error vs. full sort measured on the full-logit subset (§5). Fallback if error is material: online teacher forward for A2 only |
| A3 | Top-k token IDs and logprobs, **mapped at cache-build time by exact byte string** to student IDs where a match exists, plus per-position shared-mass and OTHER statistics; cumulative byte offsets |
| A4 | Observed-token logprob per teacher token; cumulative byte offsets; **endpoint boundary-start mass** (total probability of tokens whose first byte is a designated boundary byte, per chunk endpoint) for the debiasing term |
| A4b | Observed-token logprob + byte offsets (subset of A4's cache) |
| A5q/s | Top-k IDs + logprobs + OTHER mass (same tokenizer, no mapping needed) |
| Validation subset | **Full logits** (fp16, all head dims) for a ~50 k-token document sample (~15 GB transient) to measure every cache's approximation error; deleted after measurement |

**Cache engineering.** The scoring pass does **not** route per-token logprobs through vLLM `prompt_logprobs` Python objects — 100 M tokens × 32+ entries is billions of Python records. Instead: a custom batched scoring loop (plain HF/torch forward with packing, or vLLM engine-level hooks) computes top-k/statistics on-GPU and writes contiguous arrays directly into memory-mapped shards (fixed-width records: int32 IDs, fp16 logprobs, fp32 offsets), with per-shard checksums and a manifest. Cache size is budgeted by **teacher** token count (which the byte budget determines per teacher), plus explicit overhead lines for offsets, alignment tables, and manifests.

## 4. Evaluation

Primary metric (pre-registered): **bits-per-byte (BPB)** on the held-out set, computed per document, with **paired per-document BPB differences** between arms and bootstrap-over-documents confidence intervals. Secondary, via lm-eval-harness (0-shot): HellaSwag, ARC-Easy, ARC-Challenge, PIQA, Winogrande — interpreted directionally only at this scale.

Diagnostics (each with a defined estimator, since raw training-loss curves are not comparable across A2/A3/A4 — different units and reductions):

- Held-out BPB vs. training bytes (all arms, the only cross-arm-comparable curve).
- CE component vs. training bytes (arms that have one).
- KD component vs. training bytes, plotted **per method, separately** (no cross-method overlay).
- Alignment/chunk coverage: fraction of bytes inside aligned chunks (A4), fraction of positions with a common boundary (A3).
- Teacher mass captured by each approximation (top-k coverage, shared-support coverage, tail-profile error).
- **Next-byte agreement**, defined precisely: at common raw-byte prefix boundaries, each model's next-byte distribution is p(b|x) = Σ_{t: firstbyte(t)=b} p(t|x); agreement is argmax match rate (with the caveat that this marginalization inherits tokenization bias, which we note rather than claim to fully remove).

Replication: headline arms **and both controls** run with 3 seeds (the control gap is the denominator of the headline normalization; it gets the same rigor as the numerator). Secondary ablations run 1 seed, directional only. We report mean ± sd across seeds plus the paired-bootstrap eval uncertainty, pre-registering BPB before running.

## 5. Pilot and Scale-Up Gate (new, mandatory)

Before the headline grid, a pilot at **5 M student-tokens** on SmolLM2-135M per arm must pass:

1. **Throughput benchmark per loss.** The "~1.5–2.5 h per 360M run" figure applies to CE only until proven otherwise. Measured separately: ULD's ~49 k-element sort per trained token; the Qwen control's 151,936-way head; cache decompression and random-read throughput; teacher scoring speed with top-k extraction (slower than plain scoring). Grid projections use measured tokens/sec per arm.
2. **Approximation error measurement.** On the full-logit 50 k-token subset: ULD loss from cache vs. exact; A3 KL from top-k+OTHER vs. exact shared-support KL; A5 truncated KL vs. full KL; re-temperatured cached distributions vs. exactly re-temperatured full distributions. Each arm reports its cache-induced loss error; any arm above a pre-set tolerance gets its cache upgraded (larger K, more quantiles) or moves to online teacher computation before scale-up.
3. **Loss-scale calibration.** Per-method KD/CE gradient-norm ratios, fixing per-method α/β ranges.
4. **BPB movement.** Each KD arm must beat its own CE-equivalent pilot control directionally, and every implementation sanity check in §8 must pass.

Only then does the 100 M-token grid launch.

## 6. Ablation Grid

Primary — method comparison (3 seeds, 360M student, full byte budget):

| Factor | Values |
|---|---|
| Method | A0, A1, A2, A3, A4 (+ A4b), A5q + CE on Qwen3-0.6B-Base, A5s |

Secondary ablations (1 seed, 135M student, quarter byte budget unless noted):

| Factor | Values | Question |
|---|---|---|
| top-k (A3, A5) | 16 / 32 / 128 | how much tail matters through alignment |
| Temperature | method-specific values per §2.1 | KD sensitivity, with exact-re-temperature caches only |
| α (per method) | method-calibrated range from pilot | does dense cross-tokenizer signal tolerate pure distillation? |
| A4 divergence | binary KL vs. binary JS | paper variant sensitivity |
| A4 vs. A4b | faithful vs. log-Huber surrogate | what the surrogate costs |
| Data scale | 25% / 100% of byte budget (360M, A4 vs A0) | does the KD advantage grow or shrink with data |
| A3 support | exact-string top-k+OTHER vs. byte-level remap | is lost mass the binding constraint |

Explicitly out of scope: on-policy/GKD variants (requires online teacher inference; noted as future work alongside SimCT), RLHF-style post-training, instruction distillation (follow-up study), and any attempt at competitive benchmark numbers.

## 7. Compute & Storage Budget (RTX 4090)

Rough arithmetic at ~6ND training FLOPs and ~50% MFU, **to be replaced by pilot-measured throughput per arm**:

| Item | Estimate |
|---|---|
| One 360M-student CE run, full budget | ~1.5–2.5 h (CE only; KD arms scaled by measured overhead) |
| One Qwen3-0.6B control run | ~2.5–4 h (larger student + 151,936-way head) |
| One 135M pilot run | ~15–30 min |
| Qwen3-4B teacher scoring pass (all caches, one pass) | ~3–6 h once (top-k extraction overhead included) |
| SmolLM2-1.7B teacher scoring pass | ~1.5–3 h once |
| Full-logit validation subset + error measurement | ~1–2 h |
| Headline grid: (5 arms + A4b) × 3 seeds on 360M + (CE + KD) × 3 seeds × 2 controls | ~24 runs ≈ 55–85 GPU-h |
| Pilots (§5) | ~5–8 GPU-h |
| Secondary ablations (~14 runs) | ~8–12 GPU-h |
| **Total** | **~80–120 GPU-h** (2–3 weeks of nights-and-weekends) |

Storage: teacher caches are sized by **teacher** tokens. At k=32, IDs+logprobs ≈ 192 B/teacher-token ≈ ~18 GB per ~90 M Qwen tokens; the A2 sorted-top-256+quantiles cache is the largest at ~4× that; plus SmolLM-1.7B caches, offsets/alignment tables/manifests (~10–15% overhead), the transient 15 GB full-logit subset, and checkpoints. Budget **~150–200 GB** free disk; caches for completed arms can be deleted progressively.

The A6 stretch arm adds roughly 30–60 GPU-hours and is the first thing cut.

**M1 Max 64 GB fallback:** same design with the 135M student and quarter byte budgets throughout (MLX or PyTorch MPS; teacher scoring via MLX/llama.cpp with logprob output); expect ~5–10× wall-clock slowdown. Recommended only if the 4090 is unavailable.

## 8. Validation & Sanity Checks

The v1 self-distillation check (teacher = student ⇒ KD loss ≈ 0) mostly validates the trivial same-tokenizer path. The v2 suite:

1. **Toy finite-state LM with enumerable probabilities.** A small FSM language model whose exact string probabilities are computable analytically, paired with **two toy tokenizers** that split/merge the same byte strings differently. Every chunk probability, shared-support KL, and ALM debiasing term computed by our pipeline is compared against exhaustive enumeration. This catches alignment and normalization errors that self-distillation (subtracting a tensor from itself) cannot.
2. **Byte-reconstruction tests:** both tokenizations of random documents reconstruct identical bytes; resync/boundary points detected correctly, including spaces, Unicode (multi-byte codepoints straddling token boundaries), digits, and tokens crossing document boundaries.
3. **Token-ID permutation tests:** permuting student vocab IDs (with matched remapping) must leave every loss invariant; A2's loss must be invariant to any ID permutation by construction.
4. **`tokenkit` cross-check (A4):** identical inputs through our ALM implementation and the reference implementation; losses must match to numerical tolerance.
5. **Self-distillation check** retained as a smoke test.
6. **Cache round-trip:** decode random cache shards and re-verify against a fresh teacher forward on the same documents.

## 9. Risks & Mitigations

- **Alignment bugs produce plausible-looking but wrong losses.** Mitigation: §8 suite, especially the toy-FSM enumeration.
- **Cache approximations silently bias arms differently.** Mitigation: §5 measured-error gate with pre-set tolerance; upgrade or go online per arm.
- **I/O bottleneck on cache reads during training.** Mitigation: sequential shard layout matched to fixed data order; prefetch thread; pilot measures it.
- **ULD training instability** (known sensitivity to loss scale). Mitigation: β sweep on the 135M pilot before committing seeds.
- **Noise swamps effect sizes.** Mitigation: BPB with paired per-document differences; 3 seeds on headline arms *and controls*; matched byte budgets; fixed data order per seed.
- **Control gaps are small** (both control teachers may have limited headroom over their students). Mitigation: if (KD − CE) < 2× seed noise on a control, shrink that control's CE data budget or student so the teacher has something to teach — and report the normalization's reduced dynamic range honestly.
- **Over-interpretation of the normalization.** Mitigation: §1.1 framing is repeated in the report; no "upper bound" or causal language.

## 10. Expected Contributions

A small, reproducible codebase and report establishing, at matched byte budgets on permissive base models: (i) same-tokenizer KD reference gains on two differently-confounded control pairs; (ii) absolute and normalized BPB gains for SeqKD, ULD, shared-string top-k KL, and faithful ALM, with measured cache-approximation error for each; (iii) the cost of the ALM-log-Huber surrogate relative to faithful ALM; (iv) sensitivity of the best method to top-k, temperature, and loss mixing under method-specific calibration; and (v) practical notes on where alignment actually breaks (numbers, code, whitespace) with measured shared-vocab mass coverage — including whether the uncommon-token suppression failure documented by X-Token appears in the A3 arm (digits are the predicted hot spot for the Qwen→SmolLM pair).

## 11. Key References

- Boizard et al., 2024 — *Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss* (ULD).
- Wan et al., 2024 — *FuseLLM / knowledge fusion*, MinED-style token alignment.
- Minixhofer et al., NeurIPS 2025 — *Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching* (ALM), arXiv:2503.20083; reference implementation: `tokenkit`. Also ZeTT (2024) for zero-shot tokenizer transfer.
- *Cross-Tokenizer Likelihood Scoring Algorithms for Language Model Distillation*, arXiv:2512.14954 — exact and approximate cross-BPE likelihood scoring via BPE's recursive structure; motivates A3's design and offers an exact-scoring alternative worth citing in the failure analysis.
- *X-Token: Projection-Guided Cross-Tokenizer Knowledge Distillation*, arXiv:2605.21699 — documents strict-partitioning failure modes (uncommon-token suppression, e.g. multi-digit numerals) and proposes learned sparse projections; informs A3's motivation and the failure analysis, and the modern alternative to A6's FVT transplant.
- Gee et al., 2022 — *Fast Vocabulary Transfer* (FVT) for embedding initialization.
- Agarwal et al., 2024 — *GKD: Generalized Knowledge Distillation*; and *SimCT* (arXiv:2605.07711) for cross-tokenizer *on-policy* distillation — both future work.
