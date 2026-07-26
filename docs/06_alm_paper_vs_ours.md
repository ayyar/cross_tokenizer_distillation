# The ALM paper vs. this study: a critical read of both

The ALM paper (Minixhofer, Ponti & Vulić, *Cross-Tokenizer Distillation via
Approximate Likelihood Matching*, arXiv:2503.20083v4, NeurIPS 2025) reports
consistent gains from cross-tokenizer distillation. This study's headline is
that **no cross-tokenizer KD loss beat plain CE**. Before concluding either
that the paper oversells or that our machinery is broken, this doc reads both
reports the way a skeptical reviewer would — every paper number below was
extracted directly from the arXiv HTML/LaTeX source (see §6), not from
summaries, after a summarizer twice misread their scaling table.

**TL;DR**

- The paper's gains are real in its own tables, but they are narrower than
  the abstract suggests and depend on a *full recipe* — GradMag loss
  balancing, outcome debiasing, LoRA on an FVT-initialized clone. Their own
  ablations show that removing single pieces erases 1.5–4 points, and that
  **fixed-weight ALM+SFT gains ≈ nothing** (Table 9: 52.0–52.3 vs. SFT 52.0).
- Our study ran approximately the paper's *worst ablation row* (bare
  binarized KL, no debiasing, fixed β, hybrid-only) in a regime with
  ~0.0015 BPB of CE headroom. A null was the predictable outcome. Our result
  neither replicates nor refutes the paper — it tested the loss, not the
  problem.
- The missing step on our side is a **positive control**: replicate one cell
  of the paper with the paper's own notes (their recipe is fully specified,
  and `tokenkit` ships runnable GPU examples), where the expected outcome is
  known. Until that runs, "no KD beats CE" is a fact about our regime, not
  about the methods.

## 1. What the paper actually claims

Four settings, all trained ≈0.6 B tokens per run (batch 64 × seq 512 × 20k
steps; their stated limitation), evaluated on benchmark accuracy
(PiQA, ARC-C, BoolQ, MMLU, AGIEval-EN/ZH, IFEval; zero-shot CoT for math):

| Setting | What it is | SFT (CE) | Best ALM | Gain |
|---|---|---|---|---|
| UC1 Gemma2-2B → Qwen2 tok | **self**-distillation: student = teacher clone, new tokenizer, FVT init, LoRA | 51.6 | 55.1 (pure ALM) | **+3.5** (55% of the 6.4-pt transfer gap) |
| UC1 Gemma2-2B → bytes | same, byte-level | 46.5 | 51.3 (ALM+SFT) | **+4.8** |
| UC1 Llama3.2-3B → Qwen2 tok | same | 55.7 | 58.6 (pure ALM) | +2.9 (97% of the gap) |
| UC1 Llama3.2-3B → bytes | same | 52.6 | 53.5 (ALM+SFT); **pure ALM 52.0 loses** | +0.9 / −0.6 |
| UC2 OpenMath2-Llama-8B → Gemma2-2B | the only **true cross-model** KD | 51.7 | 53.3 (ALM+SFT) | +1.6 (GSM8K +3.0, MATH +0.2) |
| UC4 Gemma3-12B → Qwen2 tok | scaling check | 64.6 | 69.2 | **+4.6** (70% of the gap) |

Three observations that matter for us:

1. **The headline regimes are healing regimes.** In UC1/UC4 the student *is*
   the teacher with a transplanted vocabulary — the teacher's distribution is
   almost exactly reachable, and there is a 6–9 point self-inflicted wound
   for the loss to heal. UC2 starts from Gemma2-2B-IT at 8.7 avg on math and
   SFT alone lifts it to 51.7 — a ~43-point headroom cell.
2. **In the one true cross-model cell, the prior KD baselines *lose* to
   plain SFT** (DSKD 50.3, MinED 49.8 vs. SFT 51.7). That is our finding —
   token-level cross-tokenizer KD losing to CE — in *their* table. Only the
   full ALM recipe crosses above.
3. **Pure-ALM consistently regresses IFEval** while lifting knowledge
   benchmarks (Gemma→bytes 44.3 vs. SFT 51.5; Llama→bytes 49.2 vs. 60.8;
   the bare-ALM ablation row hits **0.2**). The "Avg." column hides a real
   instruction-following tradeoff that ALM+SFT only partly repairs.

## 2. Where the paper's diligence is thin (and where it is solid)

Thin:

- **Apparently single runs.** The word "seed" does not appear in the LaTeX
  source. The only ± values in the paper (math table) are per-benchmark
  eval standard errors (GSM8K ±1.29 ≈ binomial stderr at n=1319), not
  run-to-run spread. The UC2 average gain, +1.6 ±~0.7, is a ~2σ result from
  one training run; the MATH gain is +0.2 ±0.68 — noise.
- **The chosen temperature is admittedly suboptimal.** Verbatim footnote:
  "τ = 5 performs better and might be a better choice for future
  experiments. We chose τ=100 for our main experiments by optimizing for our
  initial method." Honest, but it means headline numbers use a knob tuned
  for a *previous version* of the method.
- **Asymmetric tuning attention.** Learning rate was swept for every method
  (fair), but DSKD/MinED run at their default internals while ALM gets
  τ/γ/divergence/balancing ablations. Notably, MinED *with GradMag* jumps to
  54.0 (+2.0 over its default row) — part of "ALM beats MinED" is really
  "GradMag beats fixed weights," a confound the paper itself half-surfaces.
- **No same-tokenizer ceiling.** No experiment says what vanilla same-vocab
  KD would recover in these settings, so "how much of the KD benefit
  survives crossing tokenizers" — our study's motivating question — is
  unanswered by the paper too.
- **Recipe fragility.** Their own appendix: special-token handling choices
  swing results by up to −8.7 avg; γ, debiasing, and the hidden-state loss
  each move byte-transfer results by 2–4 points. Gains this
  configuration-sensitive transfer poorly to anyone not running the exact
  recipe.
- **Compute asymmetry with replicators.** Experiments ran on TPU v3/v4
  clusters (up to a v4-32 pod, ~24 h for one byte-transfer run). Anyone
  attempting replication on a consumer GPU is 1–2 orders of magnitude of
  token budget away from their operating point.

Solid, and worth saying plainly: they released a working implementation
(`tokenkit`, JAX with GPU example scripts) plus trained checkpoints with the
exact training commands; they report the negative cells (Llama→bytes) rather
than dropping them; the 12B scaling experiment goes the *right* way for
their claim (70% gap recovery vs. 55% at 2B); and byte-level transfer at
tolerable quality is genuinely new.

## 3. Why our null was predictable

Side-by-side of the two experimental regimes:

| Dimension | ALM paper | This study |
|---|---|---|
| Student init | teacher clone (FVT) or strong 2B IT model | independent SmolLM2-135M, ~30× smaller than teacher |
| Student state | freshly damaged (transfer) or task-underfit | **pretrained to saturation on the eval distribution** (~2 T tokens incl. FineWeb-Edu) |
| Recoverable headroom | 6.4–43 points of benchmark accuracy | ~0.0015 BPB (CE moved 0.8417→0.8405 at 2.8 M tokens, then only −0.0003 more at 4× data) |
| Teacher reachability | ≈ reachable (same weights / same task) | unreachable (teacher 0.674 BPB vs. student 0.842 — capacity gap, not knowledge gap) |
| Data | chat-templated instruction data (Tulu3, OpenMathInstruct-2) | raw FineWeb-Edu continuation |
| Metric | benchmark accuracy suites | in-distribution held-out BPB only |
| Tokens/run | ≈0.6 B | 2.8–11.2 M (~50–200× less) |

And of the two *recipes* — with the paper's own measured cost of each piece
we didn't run:

| Recipe piece | Paper default | What we ran | Paper's measured cost of our choice |
|---|---|---|---|
| Loss balancing | GradMag, per-step gradient-magnitude equalization | β frozen once at step 10 (mean-loss ratio), then scaled | **Table 9: fixed β ∈ {⅓,1,3} → 52.0–52.3 vs. GradMag 55.4 — fixed weights erase the entire gain** |
| Outcome debiasing | on (γ=0.1) | absent (cache lacks boundary-mass column; self-labeled "A4-preliminary") | Table 8: 55.6 → 54.1 (subword); 45.3 → 43.2 with IFEval → 0.2 (bytes) |
| Temperature | τ=100 (≈ the τ→∞ regime) | τ=1 binary KL (`alm_bkl`) | Table 7: τ=1 costs ~0.2–0.8 vs. best τ |
| Hidden-state loss | on for byte transfer | absent | Table 8: −1.9 on bytes (n/a for subword) |
| Pure distillation | their best UC1 config | never ran (hybrid only) | pure ALM beats ALM+SFT in 2 of 4 UC1 cells |
| Fine-tuning mode | LoRA r=64 (anchors to init) | full fine-tune of a 135M | not ablated in paper |

Two genuinely curious footnotes to this table. First, the paper proves that
as τ→∞ with f=TVD, the ALM loss reduces *exactly* to mean |Δ chunk
log-prob| — which is, up to the Huber knee, our `alm_huber` surrogate. Their
chosen τ=100 KL operates near that limit. So our "surrogate" A4b was
accidentally closer to the paper's real operating point than our "faithful"
binarized KL at τ=1 — and consistently beat it (0.84154 vs. 0.84181 at 4×
data, beyond seed noise), which quietly *confirms* the paper's τ>1 finding.
Second, our damage ordering — ALM-family losses hurt 3–4× less than
token-level losses, and top-k=128 hurt more than k=32 — is the paper's
central structural claim (chunk likelihoods never force mass out of either
model's event space) showing up in an experiment the paper never ran.

So the honest summary is: **where our arms and their baselines overlap, the
two studies agree** (token-level cross-tokenizer KD ≤ CE; chunk-level least
harmful). The one configuration the paper claims actually *wins* — full-recipe
ALM with balancing and debiasing, in a high-headroom regime — is precisely
the configuration we never ran, in a regime we never tested.

## 4. Due-diligence gaps in our own report

In descending order of how much they undercut the headline:

1. **No positive control.** We never reproduced any known-good ALM result
   before testing ALM somewhere new. The toy-FSM and permutation tests
   (proposal §8) validate that our chunk probabilities are *computed*
   correctly, not that our training recipe can *produce* the paper's effect
   anywhere. When the null arrived, we could not distinguish "ALM doesn't
   help here" from "we ran a variant the paper's own ablations predict is
   inert." The proposal's promised `tokenkit` cross-check (§8.4) never ran.
2. **The A5 same-tokenizer controls never ran.** They were designed
   (proposal §1.1) as the denominator of the whole study. Without them,
   "no *cross-tokenizer* KD beats CE" has no attribution: same-tokenizer KD
   might equally lose to CE on a saturated student at this budget, making
   the null about the regime, not about tokenizers. The k=128-worse-than-k=32
   result gestures at genuine tokenizer mismatch but is confounded with β
   recalibration.
3. **SeqKD is the backbone of the K3→GLM recommendation and was never run.**
   A1 exists in the proposal only. The recommendation may well be right
   (it leans on the literature and API-compatibility), but the report
   presents it as informed by this ablation, and no arm of this ablation
   tested it.
4. **The README headline elides "preliminary."**
   [docs/05_ablations.md](05_ablations.md) (on the ablations branch)
   scrupulously labels `alm_bkl` as A4-preliminary-without-debiasing; the
   README's "no cross-tokenizer distillation loss beat plain CE" does not
   carry that asterisk, and the W&B decision report inherits the stronger
   phrasing.
5. **BPB-only, in-distribution, saturated student.** The proposal
   pre-registered lm-eval 0-shot secondaries; none ran. The study design
   itself (risk register §9!) anticipated the "control gaps are small"
   failure mode — teacher headroom exists (0.168 BPB) but student-reachable
   headroom was ~1% of that, and the study proceeded anyway. In a regime
   where CE is already at the student's ceiling, *any* KD bias registers as
   regression, so the deck was structurally stacked against every KD arm.
6. **Budget.** 2.8–11.2 M student tokens vs. the designed 100 M vs. the
   paper's 0.6 B/run. The 4×-data check shows the gap not closing, which is
   real information, but 11 M tokens on a saturated student is still ~1/50
   of the paper's operating point on a student 1/20 its size.
7. **"Study complete" overstates.** What completed is a pilot plus a 13-run
   pilot-scale grid plus one scale-up — inside a design whose headline arms
   (A1, faithful A4, A5q/s, 360M student) remain unrun. And the decision it
   feeds (K3→GLM: instruction/generation transfer between strong models) is
   shaped like the paper's UC2 — the regime we did *not* test — not like
   FineWeb-Edu continuation on a 135M, which we did.

Credit where due: the pilot gates did their job (they stopped a doomed
scale-up), the β calibration was executed rather than hand-waved, cache
approximation error was measured before use, seeds show the pipeline is
reproducible to ±0.0002 BPB, and the docs record every one of these caveats
individually. The failure is not rigor of execution — it is that the
conclusions outran the regime the evidence was collected in.

## 5. The fix: replicate first, then extrapolate

The obvious question — *why not just replicate ALM from the paper's own
notes?* — is the right one, and it reorders the follow-up list. The recipe
is fully specified (Adam, lr 1e-5, 2k warmup + linear decay, LoRA α=r=64,
GradMag, γ=0.1, τ=100, f=KL; appendix per-use-case details), and `tokenkit`
ships GPU example scripts plus model cards with exact training commands.

1. **Positive control (start here).** Reproduce one paper cell at their 5k-step
   ablation scale: Gemma2-2B-IT → Qwen2 tokenizer, where their own tables
   pin the expected result (SFT ≈ 52.0, ALM+GradMag ≈ 55.4–56.1, ALM+fixed-β
   ≈ 52.1). ~164 M tokens through a 2B LoRA student is roughly a
   one-to-two-day 4090 run (teacher side is a one-pass observed-logprob
   cache, ~3 h; gradient checkpointing keeps peaks under the WSL2 ~20 GB
   paging cliff). Eval needs lm-eval for PiQA/ARC-C/BoolQ/MMLU — accept a
   partial average vs. the paper if AGIEval/IFEval harnessing is too much.
   Path A: run `tokenkit` as-is (JAX; GPU examples exist, consumer-GPU VRAM
   is the risk). Path B: port the recipe into `train_ablate.py` and
   cross-check loss values against `tokenkit` on shared inputs — which is
   exactly the proposal's unfulfilled §8.4. Either way, a reproduced +3
   validates the harness; a failure to reproduce is itself a publishable
   finding about the paper.
2. **A5 same-tokenizer controls** (cheap, pilot-scale): fixes the
   attribution hole in the existing headline regardless of anything else.
3. **Faithful A4 in our harness**: debiasing (needs the endpoint
   boundary-mass cache column the scorer already anticipated), GradMag
   instead of frozen β, τ ∈ {1, 5, 100}, plus a pure-distillation arm.
4. **A regime with headroom**: either an unsaturated/OOD student, or —
   closest to the paper — the shelved A6 arm (FVT-transplant SmolLM2 onto
   the Qwen tokenizer and heal it with ALM), which *is* the paper's UC1
   problem at our scale.
5. **Run SeqKD before recommending it**, and add the pre-registered lm-eval
   secondaries to whatever runs next.

## 6. Sources and method

Paper numbers: tables extracted directly from
`https://arxiv.org/html/2503.20083v4` with an HTML table parser, and
cross-checked against the LaTeX source (`arxiv.org/e-print/2503.20083v4`:
`neurips_2025.tex`, `tables/*.tex`) — including verbatim quotes for the
τ footnote, the 0.6 B-token limitation, LoRA/optimizer settings, and the
`\pm` values (present only in `tables/math_large_to_small.tex`). Worth
recording: two independent LLM-summarizer passes over the HTML both misread
Table 5's first benchmark column (78.2/81.4/78.8) as the average — inverting
the scaling conclusion — before direct extraction produced the real averages
(71.2/64.6/69.2). Trust tables, not summaries of tables.

Our numbers: [README](../README.md) status,
[docs/04_pilot.md](04_pilot.md),
[docs/artifacts/bpb_baselines.json](artifacts/bpb_baselines.json),
[cross_tokenizer_distillation_proposal.md](../cross_tokenizer_distillation_proposal.md)
(§1.1, §2.1, §5, §8, §9), and `docs/05_ablations.md` on the
`claude/4090-model-ablations-8f106d` branch (grid + 4× scale-up tables).
