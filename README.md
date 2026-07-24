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

## Status

Infra scaffolding only (git, `.env`, dependencies, W&B/HF verification). No
training/distillation code has been implemented yet — see the proposal's
"Implementation Plan" (section 7) for the intended build order.
