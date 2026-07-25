# Cross-Tokenizer Distillation: a cheap ablation for the K3 → GLM decision

A ~12-GPU-hour controlled ablation, run end-to-end on one RTX 4090, that
answers a practical question: **when distilling a teacher into a student with
a different tokenizer (the Kimi K3 → GLM 5.2 situation), which distillation
method should we use — and are the fancy cross-tokenizer losses worth it?**

Proxy pair: Qwen3-4B-Base teacher (152k vocab) → SmolLM2-135M student (49k
vocab) — deliberately mismatched in both vocabulary and pre-tokenization
(digit splitting), the same class of gap as K3 vs GLM.

**📊 Headline W&B report (start here):**
[Distilling Kimi K3 → GLM 5.2: what a cheap ablation says about method choice](https://wandb.ai/ayyar/cross-tokenizer-distillation/reports/Distilling-Kimi-K3-→-GLM-5.2:-what-a-cheap-ablation-says-about-method-choice-(draft)--VmlldzoxNzU4MzM2Mw==)
· [technical companion (all 22 runs, gates, hypotheses)](https://wandb.ai/ayyar/cross-tokenizer-distillation/reports/Cross-Tokenizer-Distillation-—-Ablations-&-Scale-up-(draft)--VmlldzoxNzU3OTYxOA==)

## The recommendation

1. **Backbone: standard SFT on teacher-generated text** (sequence-level
   distillation). Every distribution-matching loss we layered on top of SFT
   made the student slightly worse, never better — put teacher knowledge in
   the *data*, not the *loss*. Tokenizer-agnostic; needs only API text.
2. **Only loss worth A/B-ing: ALM chunk-likelihood matching**
   ([arXiv:2503.20083](https://arxiv.org/abs/2503.20083)) at modest weight —
   least damaging by 3–4×, and the only family whose teacher side needs just
   per-token `logprobs` (API-compatible; cacheable at 44× savings if
   self-hosting).
3. **Skip vocabulary-mapping KL and sorted-distribution (ULD) losses** —
   worst performers, and giving them *more* of the teacher's distribution
   (top-128 vs top-32) made students *worse*: the failure is structural
   tokenizer mismatch, not approximation error.
4. **Gate everything**: identical recipe with/without the distillation term,
   ≥3 seeds, before scaling. Seed noise here was ±0.0002 bits/byte — small
   regressions are cheaply detectable.

## Results

Held-out bits-per-byte (lower is better), pilot-scale grid at matched
moderate loss weight, seed 0 (full 13-run grid in
[docs/05_ablations.md](docs/05_ablations.md)):

| method | BPB ↓ | vs plain SFT |
|---|---|---|
| **plain SFT (control)** | **0.84053** | — |
| + ALM chunk-likelihood, Huber | 0.84154 | +0.0010 |
| + ALM chunk-likelihood, binarized KL | 0.84176 | +0.0012 |
| + top-k vocabulary-mapped KL | 0.84321 | +0.0027 |
| + sorted-distribution (ULD) | 0.84499 | +0.0045 |

At 4× data with 3 seeds: SFT 0.84022 ± 0.00006, ALM-Huber 0.84154 ± 0.00005 —
**the gap does not close with more data**. (Caveats: in-distribution setting
with near-zero headroom by design; sequence-level distillation itself was not
run; see limitations in
[docs/05_ablations.md](docs/05_ablations.md).)

## The core concept

![byte-boundary alignment and chunks](docs/diagrams/alignment_chunks.svg)

Two tokenizers put probability on *different event spaces*: comparing their
next-token distributions directly (top-k KL, ULD) asks the student to fit
events it cannot express — measured here, that only ever hurt. Chunk-level
likelihood matching (ALM) compares the probability both models assign to the
*same span of text* between shared byte boundaries, which is why it degrades
least. For a new pair (K3/GLM), measure the shared-boundary rate first — it
is CPU-only and bounds how much signal chunk-level methods can use (~95% of
positions for our pair).

## What's implemented

| method | loss | teacher signal needed |
|---|---|---|
| SFT control (`ce`) | cross-entropy on text | none |
| `sskl` (A3) | top-k + OTHER forward KL over byte-mapped ids ([ctd/losses.py](ctd/losses.py), [ctd/vocabmap.py](ctd/vocabmap.py)) | top-k ids+probs cache |
| `uld` (A2) | W1 between sorted distributions, cache-fed ([ctd/uldcache.py](ctd/uldcache.py)) | sorted top-128 + tail histogram cache |
| `alm_bkl` (A4-prelim) | binarized chunk-likelihood KL, no outcome debiasing ([ctd/alm.py](ctd/alm.py)) | per-token logprobs only |
| `alm_huber` (A4b) | Huber on chunk logprob difference | per-token logprobs only |

One trainer runs all arms with auto-calibrated loss weights, per-run
hypothesis notes and tags to W&B: [scripts/train_ablate.py](scripts/train_ablate.py).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and a ≥24GB CUDA GPU.

```bash
uv sync
cp .env.example .env   # fill in HF_TOKEN, WANDB_API_KEY
uv run scripts/verify_setup.py
uv run pytest -m "not integration"   # fast analytic tests (59)
uv run pytest                        # + real-tokenizer integration tests
```

Reproduce the study (each step is resumable/cached; ~12 GPU-hours total):

```bash
uv run scripts/prepare_data.py                                    # frozen 20MB/2MB split
uv run scripts/score_teacher.py --k 128 --tail-hist \
    --out-dir data/teacher_cache/qwen3-4b-base-k128               # 10 min
bash scripts/run_ablation_grid.sh                                 # 13 runs, ~75 min
uv run scripts/prepare_data_big.py                                # 4x train superset
uv run scripts/score_teacher.py --k 128 --tail-hist \
    --train-file data/train_big.jsonl.gz \
    --out-dir data/teacher_cache/qwen3-4b-base-big-k128           # 38 min
bash scripts/run_scaleup.sh                                       # 9 runs, ~80 min
uv run scripts/make_reco_report.py                                # the headline report
```

`.env` keys: `HF_TOKEN`, `WANDB_API_KEY`, optional `WANDB_PROJECT` /
`WANDB_ENTITY` / `WANDB_MODE`.

## Repository layout

| Path | Contents |
|---|---|
| `ctd/` | Core library: BPB scoring, byte spans, alignment, chunk building, all four KD losses, sorted-cache codec — pytest-guarded with analytic expectations |
| `scripts/` | Data prep → teacher scoring → `train_ablate.py` → grid/scale-up runners → report builders |
| `tests/` | 77 tests; `-m integration` exercises real SmolLM2/Qwen tokenizers on digits, CJK, emoji |
| `docs/` | Narrative + diagrams; the study log is [docs/05_ablations.md](docs/05_ablations.md), earlier phases in `00`–`04` |
| `docs/artifacts/` | Committed small artifacts: data manifest, BPB baselines, cache-error gate report |

## References

- Minixhofer, Vulić, Ponti — *Cross-Tokenizer Distillation via Approximate Likelihood Matching* (ALM): [arXiv:2503.20083](https://arxiv.org/abs/2503.20083), [tokenkit](https://github.com/bminixhofer/tokenkit)
- Boizard et al. — *Universal Logit Distillation Loss* (ULD): [arXiv:2402.12030](https://arxiv.org/abs/2402.12030)
- Kim & Rush — *Sequence-Level Knowledge Distillation*: [arXiv:1606.07947](https://arxiv.org/abs/1606.07947)
- Hinton, Vinyals, Dean — *Distilling the Knowledge in a Neural Network*: [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- Agarwal et al. — *On-Policy Distillation of Language Models* (GKD): [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
- Data: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · Models: [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)

Full study design rationale: [cross_tokenizer_distillation_proposal.md](cross_tokenizer_distillation_proposal.md).
