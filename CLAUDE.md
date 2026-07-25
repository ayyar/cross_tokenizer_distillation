# CLAUDE.md

## What this repo is

A controlled ablation of cross-tokenizer distillation methods (Qwen3-4B →
SmolLM2-135M, mismatched vocabularies + pre-tokenization), built as a cheap
proxy study advising a real decision: how to distill Kimi K3 → GLM 5.2.
Headline finding so far: **no distribution-matching loss beat plain SFT on
in-distribution data** (all approach it from above as their weight → 0);
ALM chunk-likelihood losses are the least damaging by 3–4×; more teacher
distribution access (k=128 vs 32) made things *worse* (structural mismatch);
the gap persists at 4× data with 3 seeds. Recommendation report and
technical report URLs live in `scripts/make_reco_report.py` /
auto-memory `wandb-project.md`.

## Machine constraint (read before any GPU work)

The RTX 4090 runs under WSL2 and **shares its 24GB with the Windows
desktop**. CUDA peaks near 24GB do not OOM — the WDDM driver silently pages
GPU memory to system RAM and steps run 30–100× slower at 100% CPU.
Symptom check: `nvidia-smi --query-gpu=memory.used --format=csv` ≈ 24000 MiB
while steps take minutes. Keep peaks ≲20GB. Existing mitigations in
`scripts/train_ablate.py`: gradient checkpointing
(`use_reentrant=False`) and `MAX_KD_PER_BATCH = 4096` (caps the
`[N, 49152]` fp32 KD tensors). Teacher scoring (4B bf16) fits as-is.

## Non-negotiable conventions

- **Frozen data is byte-pinned.** Never regenerate or edit
  `data/train.jsonl.gz`, `data/heldout.jsonl.gz`, `data/train_big.jsonl.gz`
  (sha256 in manifests; every published number depends on them). The
  held-out set is shared by ALL phases — changing it invalidates everything.
- **Every W&B training run carries a hypothesis** (`--note`, required) and
  tags. Groups: `ablation-grid`, `scaleup-4x`. Results also land in
  `outputs/<run-name>.json`.
- **BPB (bits-per-byte) on the frozen held-out set is the pre-registered
  metric** (`ctd/bpb.py`); corpus-level, comparable across tokenizers.
- Loss weights are auto-calibrated per method (10 CE-only steps measure
  magnitudes), then scaled by `--beta-scale`. Never hand-set a shared weight
  across methods — their raw magnitudes differ ~10×.
- Reader-facing prose (README, recommendation report) says "SFT", not
  "CE/cross-entropy"; technical docs (`docs/*.md`) keep precise terms.

## Commands

```bash
uv run pytest -m "not integration"      # fast analytic tests (~0.2s)
uv run pytest                           # + real-tokenizer integration tests
uv run scripts/train_ablate.py --arm alm_huber --beta-scale 0.3 --seed 0 \
    --note "<hypothesis>" --tags "<tags>"       # see --help for all flags
bash scripts/render_diagrams.sh         # graphviz .dot -> committed .svg
uv run scripts/make_reco_report.py      # headline report (draft)
uv run scripts/make_wandb_report.py     # technical companion report (draft)
```

Report scripts mint a NEW W&B draft per save unless updated in place via
`wr.Report.from_url`. Scripts load `.env` themselves; for ad-hoc python use
`uv run --env-file .env ...`.

## Worktree note

In `.claude/worktrees/*`, the untracked `data`, `outputs`, and `.env` are
**symlinks into the main checkout** (create with `ln -sfn ../../../data data`
etc. if missing). Teacher caches: `data/teacher_cache/qwen3-4b-base-k128`
(pilot slice, k=128 + ULD tail histogram) and `...-big-k128` (4× slice).
Alignment caches: `data/align_cache.pkl`, `data/align_cache_big.pkl`.

## Where things are

- Study log / results tables: `docs/05_ablations.md` (phases 00–04 earlier).
- Losses: `ctd/losses.py` (+ `ctd/alm.py` chunks, `ctd/uldcache.py` codec,
  `ctd/align.py` byte-boundary alignment, `ctd/vocabmap.py` id mapping).
- Design rationale: `cross_tokenizer_distillation_proposal.md` (v2).
- Known gaps (deliberate): faithful ALM outcome debiasing + tokenkit
  cross-check, SeqKD arm, same-tokenizer controls, 360M student.
