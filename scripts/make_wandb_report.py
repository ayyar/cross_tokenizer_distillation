"""Create/update the draft W&B report for the vertical slice.

Pulls the baseline eval + A0 training runs of WANDB_PROJECT into one report:
context, the frozen-data manifest, the BPB baseline table, loss/BPB panels.

Usage: uv run scripts/make_wandb_report.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv


def bpb_table_md() -> str:
    results = json.loads(Path("outputs/bpb_baselines.json").read_text())
    lines = [
        "| model | role | BPB ↓ | tokens/byte |",
        "|---|---|---|---|",
    ]
    roles = {
        "smollm2-135m": "pilot student",
        "smollm2-360m": "primary student",
        "qwen3-0.6b-base": "control student",
        "qwen3-4b-base": "teacher",
    }
    for alias, r in results.items():
        lines.append(
            f"| {r['hf_id']} | {roles.get(alias, '')} | {r['bpb']:.4f} | {r['tokens_per_byte']:.4f} |"
        )
    return "\n".join(lines)


def a0_summary_md() -> str:
    paths = sorted(Path("outputs").glob("a0_seed*.json"))
    if not paths:
        return "_A0 run not yet completed._"
    out = []
    for p in paths:
        r = json.loads(p.read_text())
        out.append(
            f"- seed {r['seed']}: final held-out BPB **{r['heldout_bpb_final']:.4f}** "
            f"after {r['n_train_tokens'] / 1e6:.1f}M tokens "
            f"({r['n_steps']} steps, batch {r['batch_size']}x{r['seq_len']})"
        )
    return "\n".join(out)


def pilot_summary_md() -> str:
    paths = sorted(Path("outputs").glob("pilot_*_seed*.json"))
    if not paths:
        return "_Pilot runs not yet completed._"
    rows = [
        "| arm | final held-out BPB ↓ | β (calibrated) | tokens/s | boundaries |",
        "|---|---|---|---|---|",
    ]
    for p in paths:
        r = json.loads(p.read_text())
        rows.append(
            f"| {r['arm']} | {r['heldout_bpb_final']:.4f} | "
            f"{r['beta']:.3f} | {r['tokens_per_sec']:.0f} | {r['n_boundaries']:,} |"
        )
    gate = Path("docs/artifacts/cache_error_report.json")
    if gate.exists():
        g = json.loads(gate.read_text())
        rows += [
            "",
            f"Cache gates (n={g['n_positions']:,} positions): "
            f"top-32 coverage mean {g['topk_coverage']['k32']['mean']:.4f} "
            f"(p10 {g['topk_coverage']['k32']['p10']:.4f}); "
            f"byte-mappable mass {g['shared_support_mass']['full_vocab_mappable']['mean']:.4f}; "
            f"re-temp τ=2 TV {g['retemp_tau2_tv']['mean']:.4f}; "
            f"cache round-trip max prob diff {g['cache_roundtrip_max_abs_prob_diff']['max']:.2e}.",
        ]
    return "\n".join(rows)


def main() -> None:
    load_dotenv()
    from ctd.runtime import sanitize_env

    sanitize_env()
    import wandb
    import wandb_workspaces.reports.v2 as wr

    api = wandb.Api()
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    project = os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation")
    manifest = json.loads(Path("data/manifest.json").read_text())

    report = wr.Report(
        entity=entity,
        project=project,
        title="Cross-Tokenizer Distillation — Vertical Slice (draft)",
        description=(
            "End-to-end plumbing check before any distillation arm: frozen data, "
            "tested BPB scoring, pretrained baselines, A0 CE training."
        ),
    )

    intro = f"""
**Status: draft — vertical slice only.** No distillation arm has run yet.

This report verifies the full experimental loop of the
cross-tokenizer distillation study (proposal v2): frozen byte-budgeted data →
pytest-guarded scoring library → pretrained BPB baselines → A0 CE training →
this report. Primary metric is **bits-per-byte (BPB)** on a document-disjoint
held-out set (pre-registered; comparable across tokenizers, unlike perplexity).

**Frozen data** (`fineweb-edu-slice` artifact): FineWeb-Edu sample-10BT;
train {manifest["train"]["n_docs"]} docs / {manifest["train"]["n_bytes"]:,} bytes;
held-out {manifest["heldout"]["n_docs"]} docs / {manifest["heldout"]["n_bytes"]:,} bytes;
document-level split, seed {manifest["split_seed"]}; sha256-pinned.
"""

    interpretation = """
**Reading the baselines.** The teacher–student BPB gaps are the denominators for the
study's gap-normalized comparisons. Tokens/byte is measured tokenizer fertility on this
corpus (calibrates teacher-cache sizing). The A0 fine-tune moves BPB only marginally by
design — SmolLM2 was pretrained on FineWeb-Edu; the slice validates plumbing, not headroom.

**Next milestone** (proposal §5): 5M-token pilot with per-arm throughput and
cache-approximation-error gates, then the arm grid.
"""

    eval_runset = wr.Runset(
        entity=entity,
        project=project,
        name="BPB evals (pretrained)",
        filters="JobType == 'eval'",
    )
    train_runset = wr.Runset(
        entity=entity, project=project, name="A0 training", filters="JobType == 'train'"
    )

    report.blocks = [
        wr.MarkdownBlock(text=intro.strip()),
        wr.H1(text="Pretrained held-out BPB baselines"),
        wr.MarkdownBlock(text=bpb_table_md()),
        wr.PanelGrid(
            runsets=[eval_runset],
            panels=[
                wr.BarPlot(
                    title="Held-out BPB by model",
                    metrics=["heldout/bpb"],
                    orientation="h",
                ),
                wr.BarPlot(
                    title="Tokenizer fertility (tokens/byte)",
                    metrics=["heldout/tokens_per_byte"],
                    orientation="h",
                ),
            ],
        ),
        wr.H1(text="A0 CE baseline (SmolLM2-135M)"),
        wr.MarkdownBlock(text=a0_summary_md()),
        wr.PanelGrid(
            runsets=[train_runset],
            panels=[
                wr.LinePlot(title="Train loss", x="tokens_seen", y=["train/loss"]),
                wr.LinePlot(
                    title="Held-out BPB (subsample) during training",
                    x="tokens_seen",
                    y=["eval/bpb_subsample"],
                ),
                wr.LinePlot(title="Throughput (tokens/s)", x="tokens_seen", y=["train/tokens_per_sec"]),
                wr.LinePlot(title="Grad norm", x="tokens_seen", y=["train/grad_norm"]),
            ],
        ),
        wr.H1(text="Pilot arms (CE control vs shared-string KL vs ULD)"),
        wr.MarkdownBlock(text=pilot_summary_md()),
        wr.PanelGrid(
            runsets=[
                wr.Runset(
                    entity=entity,
                    project=project,
                    name="Pilot arms",
                    filters="JobType == 'pilot'",
                )
            ],
            panels=[
                wr.LinePlot(title="CE component", x="tokens_seen", y=["train/ce"]),
                wr.LinePlot(title="KD component (per-method units!)", x="tokens_seen", y=["train/kd"]),
                wr.LinePlot(
                    title="Held-out BPB (subsample)", x="tokens_seen", y=["eval/bpb_subsample"]
                ),
                wr.LinePlot(title="Throughput (tokens/s)", x="tokens_seen", y=["train/tokens_per_sec"]),
            ],
        ),
        wr.H1(text="Interpretation & next steps"),
        wr.MarkdownBlock(text=interpretation.strip()),
    ]

    saved = report.save(draft=True)
    print(f"draft report saved: {getattr(saved, 'url', saved)}")


if __name__ == "__main__":
    main()
