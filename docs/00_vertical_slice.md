# Vertical slice: runbook and results

**Purpose.** Prove the full experimental loop — frozen data → tested scoring
library → baseline training → W&B runs/artifacts/report — at 1/20 scale,
*before* implementing any distillation arm. Every number below is
reproducible from the commands shown. Companion explainers:
[01_pipeline](01_pipeline.md) · [02_study_design](02_study_design.md) ·
[03_teacher_caches](03_teacher_caches.md).

## Commands (in order)

```bash
uv sync
uv run scripts/verify_setup.py        # CUDA + HF + W&B auth
uv run pytest -q                      # 33 unit tests (analytic expectations)
uv run pytest -q -m integration       # 15 real-tokenizer byte-span tests
uv run scripts/prepare_data.py        # freeze FineWeb-Edu slice + W&B artifact
uv run scripts/eval_bpb.py            # pretrained BPB for all 4 checkpoints
uv run scripts/train_a0.py --seed 0   # A0 CE baseline, logs to W&B
uv run scripts/make_wandb_report.py   # draft W&B report from the runs
./scripts/render_diagrams.sh          # re-render docs/diagrams/*.svg
```

For ad-hoc python (not via these scripts), use `uv run --env-file .env ...`
so HF/W&B credentials load.

## Frozen data

See [artifacts/data_manifest.json](artifacts/data_manifest.json):
FineWeb-Edu `sample-10BT`, first documents with 1–50 KB of UTF-8;
document-level split, seed 0. Train: 4,087 docs / 20,003,154 bytes.
Held-out: 432 docs / 2,004,844 bytes. Both sha256-pinned and logged as the
W&B dataset artifact `fineweb-edu-slice`.

## Held-out BPB of pretrained checkpoints

Full numbers: [artifacts/bpb_baselines.json](artifacts/bpb_baselines.json).

| model | role | BPB ↓ | tokens/byte | eval wall |
|---|---|---|---|---|
| Qwen3-4B-Base | teacher | **0.6739** | 0.2190 | 59 s |
| SmolLM2-360M | primary student | 0.7704 | 0.2233 | 16 s |
| Qwen3-0.6B-Base | control student | 0.7989 | 0.2190 | 22 s |
| SmolLM2-135M | pilot student | 0.8418 | 0.2233 | 15 s |

Teacher–student BPB gaps: 0.0965 (vs 360M), 0.1250 (vs 0.6B control),
0.1679 (vs 135M pilot). Worth noting: SmolLM2-360M beats the larger
Qwen3-0.6B-Base here — FineWeb-Edu is in SmolLM2's pretraining mix, an
in-distribution advantage that is exactly why gains must be normalized
per-student rather than compared across student families.

Notes:

- Tokens/byte is the measured tokenizer fertility on this corpus; the Qwen
  and SmolLM tokenizers are within a few percent of each other here, which
  calibrates the proposal's teacher-token cache-size estimates.
- The teacher–student BPB gaps are the denominators for the study's
  gap-normalized comparisons; they are healthy (no compressed dynamic range)
  at this scale.

## A0 CE baseline (SmolLM2-135M, ~4.8M tokens, seed 0)

| quantity | value |
|---|---|
| train tokens | 4.42 M (270 steps × 16 × 1024) |
| final held-out BPB | **0.8403** |
| pretrained reference BPB | 0.8418 |
| improvement | −0.0015 BPB |
| wall time | ~22 min (includes periodic subsample BPB evals) |

Full config: [../outputs/a0_seed0.json is gitignored; W&B run `a0-ce-smollm2-135m-seed0` holds it]. Optimizer AdamW (fused, wd 0.1), lr 1e-4 cosine to 0 with 30-step warmup, fp32 params + bf16 autocast.

Expected and observed: SmolLM2 was pretrained on FineWeb-Edu, so further CE
on 4.8M in-distribution tokens moves BPB only marginally. The slice validates
plumbing (packing, training loop, periodic BPB eval, W&B logging), not
headroom. The full study's A0 uses 20× the data on the 360M student.

## What this slice proved

1. Byte-exact token spans for both tokenizer families (48 tests green,
   including digits/CJK/emoji/whitespace) — the substrate for A3/A4.
2. Strided BPB scoring validated against closed-form NLL; a real
   token-dropping bug was caught by the stride tests before any GPU run.
3. Deterministic, hash-pinned data the whole grid can share.
4. Train→eval→W&B loop works end to end on the 4090 (no C compiler on the
   box: torch's triton native-ops are deregistered at startup by
   `ctd.runtime`; see [01_pipeline](01_pipeline.md)).

## What it deliberately did not touch

Teacher scoring pass, arm caches, any distillation loss, multi-seed grids.
Next milestone per proposal §5: the 5M-token pilot with per-arm throughput
and cache-error gates.
