# Cross-Tokenizer Distillation

Small-scale ablation study comparing cross-tokenizer logit distillation methods
(ULD, aligned-span KL, ALM-style span matching) against vanilla same-tokenizer KD
and CE baselines. See [cross_tokenizer_distillation_proposal.md](cross_tokenizer_distillation_proposal.md)
for the full design.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a CUDA-capable GPU (developed against an RTX 4090).

```bash
uv sync
cp .env.example .env   # then fill in HF_TOKEN and WANDB_API_KEY
uv run scripts/verify_setup.py
```

`verify_setup.py` checks CUDA availability, Hugging Face auth, and W&B auth.

## Environment variables (`.env`)

| Var | Purpose |
|---|---|
| `HF_TOKEN` | Download Qwen3 / SmolLM2 checkpoints and gated datasets |
| `WANDB_API_KEY` | W&B authentication |
| `WANDB_PROJECT` | W&B project name (default: `cross-tokenizer-distillation`) |
| `WANDB_ENTITY` | W&B entity/team (leave blank to use your default) |
| `WANDB_MODE` | `online` / `offline` / `disabled` |
| `HF_HOME` | Optional override for the HF cache location |

## Teacher scoring (vLLM)

`vllm` is deliberately **not** in the main `pyproject.toml` dependency set — its
pinned transitive requirements conflict with the torch/transformers versions used
for training here (`uv add vllm` resolves to an ancient `vllm==0.1.3` and fails to
build). Install it in its own isolated environment for the teacher log-prob scoring
pass described in the proposal (section 3):

```bash
uv venv .venv-teacher
uv pip install --python .venv-teacher vllm
```

## Repository layout

| Path | Contents |
|---|---|
| `ctd/` | Core library: BPB scoring, byte spans, data handling, paired stats — all pytest-guarded |
| `tests/` | 48 tests: analytic expectations + real-tokenizer integration (`-m integration`) |
| `scripts/` | `prepare_data` → `eval_bpb` → `train_a0` → `make_wandb_report`, plus diagram rendering |
| `docs/` | Explainers with graphviz diagrams; start at [docs/00_vertical_slice.md](docs/00_vertical_slice.md) |
| `docs/artifacts/` | Committed copies of small result artifacts (data manifest, BPB baselines) |

For ad-hoc python outside these scripts, use `uv run --env-file .env ...` so
HF/W&B credentials are loaded (the scripts call `load_dotenv()` themselves).

## Status

Study complete: vertical slice → §5 pilot → 22-run ablation grid → 4×-data
scale-up (Qwen3-4B-Base teacher → SmolLM2-135M student, one RTX 4090, ~12 h
end-to-end). Headline result: **no cross-tokenizer distillation loss beat
plain CE in-distribution.** At matched moderate loss weight, held-out
bits-per-byte was CE 0.8405 < ALM-Huber +0.0010 < ALM-binarized-KL +0.0012 <
top-k vocabulary-mapped KL +0.0027 < ULD +0.0045; at 4× data with 3 seeds
the CE–ALM gap persists (seed noise ±0.0002 BPB, ~20× smaller than the gap).
Chunk-likelihood (ALM-family) losses degraded 3–4× less than token-level
ones, and giving token-level losses *deeper* teacher access (top-128 vs
top-32) made students worse — a structural tokenizer mismatch, not an
approximation problem.

Resulting recommendation for the motivating Kimi K3 → GLM 5.2 decision:
make teacher-generated data trained with plain CE the backbone
(sequence-level distillation), A/B only ALM chunk-likelihood as an optional
add-on, and skip vocabulary-mapping KL and ULD.

- [Recommendation report (W&B)](https://api.wandb.ai/links/ayyar/exhna0x8) —
  decision summary, evidence table, limitations
- [Ablations & scale-up technical draft (W&B)](https://wandb.ai/ayyar/cross-tokenizer-distillation/reports/Cross-Tokenizer-Distillation-%E2%80%94-Ablations-&-Scale-up-(draft)--VmlldzoxNzU3OTYxOA==)
- [docs/04_pilot.md](docs/04_pilot.md) for the pilot gates,
  [docs/00_vertical_slice.md](docs/00_vertical_slice.md) for the slice.
  Ablation-phase code and `docs/05_ablations.md` are on the
  `claude/4090-model-ablations-8f106d` branch, pending merge.
