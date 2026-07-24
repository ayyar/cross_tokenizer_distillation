"""Held-out BPB for the study's pretrained checkpoints (no training).

These are the reference points every later arm is compared against:
student baselines, the same-tokenizer control student, and the teacher
(whose BPB gap over each student is the normalizing denominator).

Per model: corpus BPB, tokens/byte (the tokenizer 'fertility' the proposal
says must be measured, not assumed), and per-document scores saved for
paired comparisons. One W&B run per model (job_type=eval).

Usage:
    uv run scripts/eval_bpb.py                  # all models
    uv run scripts/eval_bpb.py smollm2-135m     # subset by alias
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from dotenv import load_dotenv

from ctd.bpb import corpus_bpb, score_document
from ctd.runtime import ensure_torch_ops_runnable

MODELS: dict[str, str] = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "qwen3-4b-base": "Qwen/Qwen3-4B-Base",
}

MAX_LENGTH = 2048
STRIDE = 1024

OUT_DIR = Path("outputs")
PER_DOC_DIR = OUT_DIR / "per_doc"
DOCS_ARTIFACTS = Path("docs/artifacts")


def load_heldout() -> list[str]:
    with gzip.open("data/heldout.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def eval_model(alias: str, hf_id: str, docs: list[str]) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[{alias}] loading {hf_id} ...")
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).cuda().eval()

    t0 = time.time()
    scores = []
    for i, text in enumerate(docs):
        scores.append(
            score_document(
                model, tok, text, device="cuda", max_length=MAX_LENGTH, stride=STRIDE
            )
        )
        if (i + 1) % 100 == 0:
            print(f"[{alias}] {i + 1}/{len(docs)} docs, {time.time() - t0:.0f}s")
    wall = time.time() - t0

    total_bytes = sum(s.n_bytes for s in scores)
    total_tokens = sum(s.n_tokens for s in scores)
    result = {
        "alias": alias,
        "hf_id": hf_id,
        "n_docs": len(scores),
        "n_bytes": total_bytes,
        "n_tokens": total_tokens,
        "tokens_per_byte": total_tokens / total_bytes,
        "bpb": corpus_bpb(scores),
        "max_length": MAX_LENGTH,
        "stride": STRIDE,
        "wall_seconds": round(wall, 1),
    }

    PER_DOC_DIR.mkdir(parents=True, exist_ok=True)
    per_doc_path = PER_DOC_DIR / f"{alias}.json"
    per_doc_path.write_text(json.dumps([asdict(s) for s in scores]))

    if os.environ.get("WANDB_MODE", "online") != "disabled":
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation"),
            job_type="eval",
            name=f"bpb-{alias}",
            config={k: v for k, v in result.items() if k not in ("bpb",)},
        )
        run.summary["heldout/bpb"] = result["bpb"]
        run.summary["heldout/tokens_per_byte"] = result["tokens_per_byte"]
        run.summary["heldout/n_docs"] = result["n_docs"]
        art = wandb.Artifact(
            f"bpb-per-doc-{alias}",
            type="eval-scores",
            description=f"Per-document BPB scores for {hf_id} on the frozen held-out slice",
        )
        art.add_file(str(per_doc_path))
        run.log_artifact(art)
        run.finish()

    del model
    torch.cuda.empty_cache()
    print(f"[{alias}] BPB={result['bpb']:.4f} tokens/byte={result['tokens_per_byte']:.4f} ({wall:.0f}s)")
    return result


def main() -> None:
    load_dotenv()
    ensure_torch_ops_runnable()
    aliases = sys.argv[1:] or list(MODELS)
    unknown = [a for a in aliases if a not in MODELS]
    if unknown:
        sys.exit(f"unknown aliases {unknown}; choose from {list(MODELS)}")
    docs = load_heldout()
    print(f"held-out: {len(docs)} docs, {sum(len(d.encode()) for d in docs) / 1e6:.2f} MB")

    results_path = OUT_DIR / "bpb_baselines.json"
    results: dict[str, dict] = (
        json.loads(results_path.read_text()) if results_path.exists() else {}
    )
    for alias in aliases:
        results[alias] = eval_model(alias, MODELS[alias], docs)
        OUT_DIR.mkdir(exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2) + "\n")
        DOCS_ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (DOCS_ARTIFACTS / "bpb_baselines.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )

    print(json.dumps({a: round(r["bpb"], 4) for a, r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
