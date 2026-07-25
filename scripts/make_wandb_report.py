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


def ablation_summary_md() -> str:
    paths = sorted(Path("outputs").glob("abl-*.json"))
    if not paths:
        return "_Ablation runs not yet completed._"
    rows = [
        "| arm | β-scale | k | seed | epochs | final held-out BPB ↓ | β (effective) | tokens/s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    results = [json.loads(p.read_text()) for p in paths]
    results.sort(key=lambda r: r["heldout_bpb_final"])
    for r in results:
        rows.append(
            f"| {r['arm']} | {r['beta_scale']:g} | {r['k'] if r['k'] else '—'} "
            f"| {r['seed']} | {r.get('epochs', 1)} | {r['heldout_bpb_final']:.4f} "
            f"| {r['beta']:.3f} | {r['tokens_per_sec']:.0f} |"
        )
    return "\n".join(rows)


def ablation_notes_md() -> str:
    paths = sorted(Path("outputs").glob("abl-*.json"))
    out = []
    for p in paths:
        r = json.loads(p.read_text())
        out.append(f"- **{p.stem}** — {r.get('note', '')}")
    return "\n".join(out) if out else ""


def scaleup_summary_md() -> str:
    paths = sorted(Path("outputs").glob("scale-*.json"))
    if not paths:
        return "_Scale-up runs not yet completed._"
    by_arm: dict[str, list[dict]] = {}
    for p in paths:
        r = json.loads(p.read_text())
        key = r["arm"] + (f" bs{r['beta_scale']:g}" if r["arm"] != "ce" else "")
        by_arm.setdefault(key, []).append(r)
    rows = [
        "| arm | seeds | final held-out BPB (mean ± sd) ↓ | per-seed |",
        "|---|---|---|---|",
    ]
    import statistics

    ordered = sorted(
        by_arm.items(),
        key=lambda kv: statistics.mean(r["heldout_bpb_final"] for r in kv[1]),
    )
    for key, rs in ordered:
        vals = [r["heldout_bpb_final"] for r in rs]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        per = ", ".join(f"{v:.5f}" for v in sorted(vals))
        rows.append(
            f"| {key} | {len(vals)} | {statistics.mean(vals):.5f} ± {sd:.5f} | {per} |"
        )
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
        title="Cross-Tokenizer Distillation — Ablations & Scale-up (draft)",
        description=(
            "β/k sweep, cached ULD, and the first ALM arms (arXiv:2503.20083) "
            "on a single 4090, plus the 4x-data multi-seed scale-up."
        ),
    )

    intro = f"""
**Status: draft — ablation grid + scale-up.** Sections below run
chronologically: pretrained baselines → A0 CE → pilot (gates) → the 13-run
ablation grid → 4×-data scale-up (3 seeds). Primary metric is
**bits-per-byte (BPB)** on a document-disjoint held-out set (pre-registered;
comparable across tokenizers, unlike perplexity). Every run's W&B notes carry
its hypothesis; tags (`arm:`, `beta-scale:`, `k:`, `seed:`) make the grid
filterable.

**Frozen data** (`fineweb-edu-slice` artifact): FineWeb-Edu sample-10BT;
train {manifest["train"]["n_docs"]} docs / {manifest["train"]["n_bytes"]:,} bytes;
held-out {manifest["heldout"]["n_docs"]} docs / {manifest["heldout"]["n_bytes"]:,} bytes;
document-level split, seed {manifest["split_seed"]}; sha256-pinned. Scale-up
adds `fineweb-edu-slice-big` (80 MB train superset; held-out unchanged).
"""

    interpretation = """
**Grid reading.** The ce control (0.84053) is the bar: no KD arm beats it at
pilot scale on in-distribution data (student pretrained on this corpus; CE
headroom ≈ 0.0015 BPB). The β sweep is monotone dilution — never a crossing —
so the pilot's Gate-4 failure was not merely over-weighting. k=128 is *worse*
than k=32, refuting the truncation hypothesis: the regression is genuine
teacher–student distribution mismatch. The ALM family (chunk-likelihood
matching, teacher mass never leaves its own event space) is the most benign
signal at matched weight — alm_huber +0.0021 vs uld +0.0093 — consistent with
the ALM paper's motivation. A4b (Huber) currently beats A4-prelim (binary KL),
but our binary KL lacks the paper's outcome debiasing; that comparison is not
final.

**Scale-up question.** Does the CE−ALM gap close, cross, or widen with 4×
fresh data? Three seeds per arm give the error bar the pilot lacked.

**Not yet run:** faithful A4 (needs endpoint boundary-start mass in the
cache + tokenkit cross-check), SeqKD (A1), same-tokenizer controls (A5q/A5s),
360M student.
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
        wr.H1(text="Ablation grid (β / k / arm sweep, pilot scale)"),
        wr.MarkdownBlock(
            text=(
                "Pilot Gate 4 failed (both KD arms lost to plain CE at "
                "equal-weight β). This grid tests the three designed follow-ups: "
                "β-scale sweep on sskl, k=32 vs 128 truncation, the sorted-cache "
                "ULD replacement for the infeasible online path, and the first "
                "ALM arms (A4-prelim binarized chunk KL, A4b log-Huber) from "
                "arXiv:2503.20083. All runs: pilot-identical loader, 2.80M "
                "student tokens, seed 0. Sorted by final held-out BPB "
                "(CE control is the bar to beat)."
            )
        ),
        wr.MarkdownBlock(text=ablation_summary_md()),
        wr.PanelGrid(
            runsets=[
                wr.Runset(
                    entity=entity,
                    project=project,
                    name="Ablation grid",
                    filters="JobType == 'ablation'",
                )
            ],
            panels=[
                wr.LinePlot(
                    title="Held-out BPB (subsample)",
                    x="tokens_seen",
                    y=["eval/bpb_subsample"],
                ),
                wr.LinePlot(title="CE component", x="tokens_seen", y=["train/ce"]),
                wr.LinePlot(
                    title="KD component (per-method units!)",
                    x="tokens_seen",
                    y=["train/kd"],
                ),
                wr.LinePlot(
                    title="Throughput (tokens/s)",
                    x="tokens_seen",
                    y=["train/tokens_per_sec"],
                ),
            ],
        ),
        wr.H2(text="Run hypotheses"),
        wr.MarkdownBlock(text=ablation_notes_md() or "_pending_"),
        wr.H1(text="Scale-up: 4x data, 3 seeds (alm_huber / alm_bkl vs ce)"),
        wr.MarkdownBlock(text=scaleup_summary_md()),
        wr.PanelGrid(
            runsets=[
                wr.Runset(
                    entity=entity,
                    project=project,
                    name="Scale-up",
                    filters="Group == 'scaleup-4x'",
                )
            ],
            panels=[
                wr.LinePlot(
                    title="Held-out BPB (subsample)",
                    x="tokens_seen",
                    y=["eval/bpb_subsample"],
                ),
                wr.LinePlot(title="CE component", x="tokens_seen", y=["train/ce"]),
                wr.LinePlot(
                    title="KD component (per-method units!)",
                    x="tokens_seen",
                    y=["train/kd"],
                ),
                wr.BarPlot(
                    title="Final held-out BPB",
                    metrics=["heldout/bpb"],
                    orientation="h",
                ),
            ],
        ),
        wr.H1(text="Interpretation & next steps"),
        wr.MarkdownBlock(text=interpretation.strip()),
    ]

    saved = report.save(draft=True)
    print(f"draft report saved: {getattr(saved, 'url', saved)}")


if __name__ == "__main__":
    main()
