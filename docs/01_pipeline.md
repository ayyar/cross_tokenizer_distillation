# The vertical-slice pipeline

![pipeline](diagrams/pipeline.svg)

*Source: [diagrams/pipeline.dot](diagrams/pipeline.dot); re-render with `scripts/render_diagrams.sh`.*

This is everything that actually runs today, end to end. The goal of the slice
is to prove the plumbing — frozen data → tested scoring code → baseline
training → W&B — **before** any distillation arm is implemented, so that when
a distillation loss misbehaves later, the substrate it sits on is already
trusted.

## Stages

1. **Data (frozen, byte-budgeted).** `scripts/prepare_data.py` streams
   FineWeb-Edu (`sample-10BT`), keeps 1–50 KB documents, splits at the
   *document* level with a fixed seed, and freezes train (20 MB) / held-out
   (2 MB) as gzipped JSONL plus a manifest with byte counts and sha256 hashes.
   Every future arm reads these exact bytes; the manifest is committed at
   [artifacts/data_manifest.json](artifacts/data_manifest.json) and the data
   itself is a W&B dataset artifact (`fineweb-edu-slice`).

2. **Core library (`ctd/`).** Four small modules — strided BPB scoring,
   exact byte spans for byte-level BPE, deterministic splits/packing, paired
   bootstrap stats — each validated by tests with *analytic* expectations
   (uniform-logit and oracle models with closed-form NLL; hand-built BPE
   merge tables with enumerable byte spans). The real-tokenizer integration
   tests (`-m integration`) check byte-exact reconstruction for SmolLM2 and
   Qwen tokenizers on digits, CJK, emoji, and whitespace — the places
   alignment actually breaks. This suite already caught one real bug: a
   window-boundary off-by-one that silently dropped tokens when
   `stride == max_length`.

3. **Pretrained BPB evals.** `scripts/eval_bpb.py` scores the frozen held-out
   set under all four study checkpoints and records corpus BPB, tokens/byte
   (tokenizer fertility — measured, not assumed), and per-document scores
   (needed later for paired comparisons). Results:
   [artifacts/bpb_baselines.json](artifacts/bpb_baselines.json).

4. **A0 baseline training.** `scripts/train_a0.py` fine-tunes SmolLM2-135M
   with plain CE on the train split — the no-teacher arm at 1/20 scale —
   logging loss, throughput, and periodic held-out BPB to W&B.

5. **W&B.** One `data` run (dataset artifact), one `eval` run per model, one
   `train` run per A0 seed, and a draft report tying them together.

## What is deliberately NOT here

No teacher scoring pass, no logit caches, no distillation losses. Those are
the full study (proposal v2 §2–3); the dashed box in the diagram marks the
boundary. The slice exists to make that later work land on tested ground.

## Environment note

torch 2.13 ships triton-JIT "native ops" that require a C compiler at
runtime; this machine has none, so `ctd.runtime.ensure_torch_ops_runnable()`
deregisters the triton overrides and falls back to standard CUDA kernels.
Every GPU script calls it at startup.
