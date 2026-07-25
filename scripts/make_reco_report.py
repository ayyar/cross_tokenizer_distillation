"""Publish the K3->GLM distillation-method recommendation report (draft).

Standalone decision-summary report: recommendation first, evidence tables
computed from outputs/*.json (no hand-typed numbers), exactly two full-width
panels in the main read, everything in-the-weeds in the appendix. The
chronological technical report (make_wandb_report.py) stays untouched as the
linked companion.

Usage: uv run scripts/make_reco_report.py
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

from dotenv import load_dotenv

COMPANION_URL = (
    "https://wandb.ai/ayyar/cross-tokenizer-distillation/reports/"
    "Cross-Tokenizer-Distillation-%E2%80%94-Ablations-&-Scale-up-(draft)"
    "--VmlldzoxNzU3OTYxOA=="
)
# Existing published draft; re-running this script updates it IN PLACE
# (same URL). Clear this constant to force-mint a fresh report.
RECO_URL = (
    "https://wandb.ai/ayyar/cross-tokenizer-distillation/reports/"
    "Distilling-Kimi-K3-%E2%86%92-GLM-5.2:-what-a-cheap-ablation-says-about-"
    "method-choice-(draft)--VmlldzoxNzU4MzM2Mw=="
)

PLAIN_NAMES = {
    "alm_huber": "chunk-likelihood matching (ALM), Huber variant",
    "alm_bkl": "chunk-likelihood matching (ALM), binarized-KL variant",
    "sskl": "top-k vocabulary-mapped KL",
    "uld": "sorted-distribution matching (ULD)",
}


def load(glob: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path("outputs").glob(glob))]


def main_evidence_table() -> str:
    """Grid arms at the matched moderate weight (0.3x calibrated) vs the CE
    control — the draft's headline comparison. Weaker weights only converge
    toward CE from above (full grid in the appendix)."""
    grid = load("abl-*.json")
    ce = next(r for r in grid if r["arm"] == "ce")["heldout_bpb_final"]
    rows = [
        "| method (at matched moderate loss weight) | held-out bits/byte ↓ | vs plain SFT |",
        "|---|---|---|",
        f"| **plain SFT (control)** | **{ce:.5f}** | — |",
    ]
    picks = [
        r
        for r in grid
        if r["arm"] != "ce"
        and r["beta_scale"] == 0.3
        and (r["arm"] != "sskl" or r["k"] == 32)
    ]
    for r in sorted(picks, key=lambda r: r["heldout_bpb_final"]):
        rows.append(
            f"| + {PLAIN_NAMES[r['arm']]} | {r['heldout_bpb_final']:.5f} "
            f"| +{r['heldout_bpb_final'] - ce:.4f} |"
        )
    return "\n".join(rows)


def scaleup_stats() -> str:
    by_arm: dict[str, list[float]] = {}
    for r in load("scale-*.json"):
        by_arm.setdefault(r["arm"], []).append(r["heldout_bpb_final"])
    parts = []
    names = {"ce": "plain SFT", **{k: v for k, v in PLAIN_NAMES.items()}}
    for arm, vals in sorted(by_arm.items(), key=lambda kv: statistics.mean(kv[1])):
        parts.append(
            f"{names.get(arm, arm)} **{statistics.mean(vals):.5f} ± "
            f"{statistics.stdev(vals):.5f}**"
        )
    return "; ".join(parts)


def full_grid_table() -> str:
    rows = [
        "| arm | loss-weight scale | top-k | held-out bits/byte ↓ |",
        "|---|---|---|---|",
    ]
    for r in sorted(load("abl-*.json"), key=lambda r: r["heldout_bpb_final"]):
        rows.append(
            f"| {r['arm']} | {r['beta_scale']:g} | {r['k'] if r['k'] else '—'} "
            f"| {r['heldout_bpb_final']:.5f} |"
        )
    return "\n".join(rows)


def hypotheses_md() -> str:
    out = []
    for p in sorted(Path("outputs").glob("abl-*.json")) + sorted(
        Path("outputs").glob("scale-*.json")
    ):
        r = json.loads(p.read_text())
        out.append(f"- **{p.stem}** — {r.get('note', '')}")
    return "\n".join(out)


def main() -> None:
    load_dotenv()
    from ctd.runtime import sanitize_env

    sanitize_env()
    import wandb
    import wandb_workspaces.reports.v2 as wr

    api = wandb.Api()
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    project = os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation")

    full = wr.Layout(x=0, y=0, w=24, h=9)

    recommendation = f"""
**Status: draft recommendation.** Evidence: a 22-run controlled ablation of
cross-tokenizer distillation methods (Qwen3-4B teacher → SmolLM2-135M student
— deliberately mismatched vocabularies *and* pre-tokenization, the same class
of gap as Kimi K3 vs GLM 5.2), run end-to-end on one RTX 4090 in ~12 hours.
This page is the decision summary; the full technical log is in the
[companion report]({COMPANION_URL}).

# Recommendation

**1. Make teacher-generated data the backbone, trained with standard SFT
("sequence-level distillation" — under the hood this is just the ordinary
cross-entropy loss on the text).** In every configuration we tested, plain
SFT on the right data was the strongest recipe; every
distribution-matching loss we layered on top made the student slightly worse,
never better. The cheapest, most robust way to move teacher knowledge across
a tokenizer boundary is to put it in the *data*, not the *loss*. It is also
the only method completely indifferent to vocabulary mismatch, and it needs
nothing but text from the teacher API.

**2. If we add a distillation loss at all, add chunk-likelihood matching
(ALM, arXiv 2503.20083) at modest weight — and nothing else.** It was
consistently the least damaging teacher signal in our grid — roughly 3–4×
less regression than the alternatives at matched strength — and it is the
only loss family that works over an API: its teacher side needs only
per-token log-probabilities of the actual text, which generation endpoints
return (`logprobs`). If we self-host K3 instead, one scoring pass can be
cached and reused forever (caching was 44× cheaper than re-querying the
teacher every step in our study). Treat it strictly as an optional add-on to
(1), kept only if it beats the plain-SFT control in an A/B.

**3. Skip vocabulary-mapping KL and sorted-distribution (ULD) losses for
this pair.** They were the worst performers, they need teacher-distribution
access that APIs don't provide, and — the most diagnostic result of the
study — giving them *more* of the teacher's true distribution made the
student *worse*. The failure is a structural mismatch between what two
tokenizers consider an "event", not an approximation problem that more
engineering can fix.

**4. Whatever we pick, keep the gating discipline that made this study
cheap.** Always train the identical recipe with and without the distillation
term at pilot scale, ≥3 seeds, on data resembling the real workload, before
scaling. Our seed-to-seed noise was ±0.0002 bits/byte, so even small
regressions are cheaply detectable. Cache teacher outputs/log-probs once and
reuse them across every run.

**On "speed or accuracy improvements":** we found **no accuracy win** from
any cross-tokenizer distillation loss in this regime — plain SFT tied or won
every comparison — so the recommendation is about *avoiding* silent
regressions and wasted spend. The large wins we can transfer are on **cost**:
teacher-output caching (score once, reuse across all runs and sweeps) and
memory discipline that kept every experiment on one consumer GPU at full
speed.
"""

    mapping = """
# What we tested and how it maps to K3→GLM

Our proxy pair: Qwen3-4B-Base teacher (152k vocab) → SmolLM2-135M student
(49k vocab), which disagree on vocabulary **and** pre-tokenization (e.g.
digit splitting) — the same class of mismatch as K3 vs GLM. At identical,
frozen data and training budget we compared: plain SFT (control); SFT + top-k
vocabulary-mapped KL; SFT + sorted-distribution matching (ULD); SFT + two
chunk-likelihood (ALM-family) losses. First a 13-run grid over loss weight
and teacher-approximation depth, then the two best arms + control at 4× data
with 3 seeds each.

**Honest scope note:** we did *not* run sequence-level distillation itself
(training on teacher-generated text). Its top ranking rests on the observed
strength of the plain-SFT control, its unique tokenizer-independence, and the
literature — it should be the first A/B in the K3→GLM pilot, not assumed.
"""

    evidence_intro = f"""
# The evidence

{main_evidence_table()}

At 4× data with 3 seeds each: {scaleup_stats()}.
**The gap does not close with more data.**
"""

    signs = """
**What the signs point to:**

- Every added loss converges to the SFT control *from above* as its weight
  shrinks — the teacher-distribution signals carried no net usable
  information for this pair on this data.
- Deeper teacher access (top-128 vs top-32 of the distribution) made
  students *worse* — structural mismatch, not approximation error.
- The chunk-likelihood (ALM) family strictly dominated token-level losses at
  every weight — consistent with its design: it never asks the student to
  fit probability mass on events outside its own tokenization.
- 4× data left the gap intact (seed noise 20× smaller than the gap) — not a
  small-data artifact.
- The simple Huber variant of ALM beat the binarized-KL variant at every
  setting we tried (caveat: we did not implement the paper's
  outcome-debiasing term).
"""

    limitations = """
# Limitations — read before rebasing this on K3/GLM

- **Scale.** 135M student, 4B teacher. K3 and GLM 5.2 are orders of
  magnitude larger, MoE, instruction-tuned. Absolute effect sizes here
  (0.001–0.009 bits/byte) will not transfer; the method *ordering* is the
  transferable claim, and even that should be re-gated.
- **Regime.** Our student was pretrained on the very corpus we distilled on
  (FineWeb-Edu web text) — near-zero headroom *by design*, isolating the
  bias each loss adds. K3→GLM targets capabilities GLM lacks, where teacher
  data has real signal: that strengthens the case for teacher-generated data
  (the data now carries information), but does not obviously rescue
  distribution-matching losses — their measured failure mode is mismatch
  bias, which does not go away with headroom.
- **Metric.** Bits-per-byte language modeling on held-out web text — not
  instruction following, reasoning, or generation quality. The K3→GLM pilot
  must gate on task-relevant evals.
- **Tokenizer coverage.** Chunk-level methods only apply where the two
  tokenizations share byte boundaries (~95% of positions for our pair).
  Measure the K3/GLM boundary-overlap rate first — it is a CPU-only
  afternoon and upper-bounds how much signal chunk-level methods can use.
- **Fidelity.** Our ALM is the preliminary variant (no outcome debiasing, no
  cross-check against the authors' tokenkit); faithful ALM may close part of
  its remaining gap. Not tested at all: sequence-level distillation,
  same-tokenizer control pairs, larger students, on-policy methods.
"""

    references = """
# References

- Minixhofer, Vulić, Ponti — *Cross-Tokenizer Distillation via Approximate
  Likelihood Matching* (ALM). arXiv:2503.20083.
  https://arxiv.org/abs/2503.20083 — reference implementation:
  https://github.com/bminixhofer/tokenkit
- Boizard, Haddad, Hudelot, Colombo — *Towards Cross-Tokenizer Distillation:
  the Universal Logit Distillation Loss for LLMs* (ULD). arXiv:2402.12030.
  https://arxiv.org/abs/2402.12030
- Kim & Rush — *Sequence-Level Knowledge Distillation*. arXiv:1606.07947.
  https://arxiv.org/abs/1606.07947
- Hinton, Vinyals, Dean — *Distilling the Knowledge in a Neural Network*.
  arXiv:1503.02531. https://arxiv.org/abs/1503.02531
- Agarwal et al. — *On-Policy Distillation of Language Models* (GKD).
  arXiv:2306.13649. https://arxiv.org/abs/2306.13649
- FineWeb-Edu dataset:
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- Student: https://huggingface.co/HuggingFaceTB/SmolLM2-135M · Teacher:
  https://huggingface.co/Qwen/Qwen3-4B-Base
"""

    appendix = f"""
# Appendix

**Full 13-run grid** (pilot scale, seed 0, 2.80M student tokens, identical
data order; "loss-weight scale" multiplies the per-method calibrated weight):

{full_grid_table()}

**Per-run hypotheses** (verbatim from the W&B run notes; every run was
registered with a hypothesis before launch):

{hypotheses_md()}

**Infrastructure notes** (kept out of the main read; they support the cost
claims): teacher log-prob caching made the sorted-distribution loss 44×
faster than online teacher scoring with training results replicating to
0.0002 bits/byte; gradient checkpointing halved step memory and doubled
throughput vs the pilot on the shared consumer GPU. Details in the
[companion report]({COMPANION_URL}) and repo docs (`docs/05_ablations.md`).
"""

    grid_runset = wr.Runset(
        entity=entity,
        project=project,
        name="Ablation grid",
        filters="Group == 'ablation-grid'",
    )
    scale_runset = wr.Runset(
        entity=entity,
        project=project,
        name="Scale-up (4x data, 3 seeds)",
        filters="Group == 'scaleup-4x'",
    )

    title = "Distilling Kimi K3 → GLM 5.2: what a cheap ablation says about method choice (draft)"
    description = (
        "Recommendation-first summary: prioritize training on teacher "
        "outputs with plain SFT; ALM chunk-likelihood is the only loss "
        "worth A/B-ing; skip vocabulary-mapping KL and ULD."
    )
    report = None
    if RECO_URL:
        try:
            report = wr.Report.from_url(RECO_URL)
            report.title = title
            report.description = description
            print("updating existing report in place")
        except Exception as e:
            print(f"could not load existing report ({e}); creating a new draft")
    if report is None:
        report = wr.Report(
            entity=entity, project=project, title=title, description=description
        )
    report.blocks = [
        wr.MarkdownBlock(text=recommendation.strip()),
        wr.MarkdownBlock(text=mapping.strip()),
        wr.MarkdownBlock(text=evidence_intro.strip()),
        wr.PanelGrid(
            runsets=[grid_runset],
            panels=[
                wr.LinePlot(
                    title="Held-out bits/byte during training (ablation grid)",
                    x="tokens_seen",
                    y=["eval/bpb_subsample"],
                    layout=full,
                )
            ],
        ),
        wr.PanelGrid(
            runsets=[scale_runset],
            panels=[
                wr.BarPlot(
                    title="Final held-out bits/byte at 4x data (3 seeds per method)",
                    metrics=["heldout/bpb"],
                    orientation="h",
                    layout=full,
                )
            ],
        ),
        wr.MarkdownBlock(text=signs.strip()),
        wr.MarkdownBlock(text=limitations.strip()),
        wr.MarkdownBlock(text=references.strip()),
        wr.MarkdownBlock(text=appendix.strip()),
        wr.PanelGrid(
            runsets=[grid_runset],
            panels=[
                wr.LinePlot(
                    title="Distillation-loss component during training (per-method units)",
                    x="tokens_seen",
                    y=["train/kd"],
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.LinePlot(
                    title="SFT (cross-entropy) component during training (grid)",
                    x="tokens_seen",
                    y=["train/ce"],
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.PanelGrid(
            runsets=[scale_runset],
            panels=[
                wr.LinePlot(
                    title="Held-out bits/byte during training (scale-up)",
                    x="tokens_seen",
                    y=["eval/bpb_subsample"],
                    layout=full,
                ),
            ],
        ),
    ]

    saved = report.save(draft=True)
    print(f"recommendation report saved: {getattr(saved, 'url', saved)}")


if __name__ == "__main__":
    main()
