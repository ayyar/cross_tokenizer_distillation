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

Vertical slice + §5 pilot complete. The pilot ran the teacher scoring pass
(4.34M tokens, 8.5 min, 0.86 GB memmapped cache), the cache-error gates
(headline: cache-only re-temperaturing measured unusable, TV≈0.64), and
three arms (CE control, shared-string top-k+OTHER KL, online ULD). **Gate
outcome: KD arms do not yet beat CE** (0.8405 vs 0.8476/0.8500 BPB) and
online ULD is throughput-infeasible — scale-up is correctly blocked pending
a β/k sweep and cached ULD. See [docs/04_pilot.md](docs/04_pilot.md) for
gates and results, [docs/00_vertical_slice.md](docs/00_vertical_slice.md)
for the slice.
