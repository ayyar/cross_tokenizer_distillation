"""Prepare the vertical-slice data: a frozen FineWeb-Edu sample.

Streams the first N qualifying documents of HuggingFaceFW/fineweb-edu
(sample-10BT config) — a deterministic prefix slice — then splits at the
document level into train/held-out by byte budget, and freezes everything
with a manifest (counts, byte totals, sha256) so every arm trains and
evaluates on byte-identical text. The frozen slice is logged to W&B as a
dataset artifact.

Usage: uv run scripts/prepare_data.py
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from ctd.data import corpus_sha256, document_split, utf8_len
from ctd.runtime import sanitize_env

# Vertical-slice budgets (bytes of raw text). Full study uses ~100M tokens;
# this slice is ~1/20 scale to prove the pipeline end to end.
TRAIN_BYTES = 20_000_000
HELDOUT_BYTES = 2_000_000
MIN_DOC_BYTES = 1_000  # skip stubs
MAX_DOC_BYTES = 50_000  # skip giants that would dominate documents-level stats
SPLIT_SEED = 0

DATA_DIR = Path("data")
DOCS_ARTIFACTS = Path("docs/artifacts")


def collect_documents(target_bytes: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    )
    docs: list[str] = []
    acc = 0
    for row in ds:
        text = row["text"]
        n = utf8_len(text)
        if not (MIN_DOC_BYTES <= n <= MAX_DOC_BYTES):
            continue
        docs.append(text)
        acc += n
        if acc >= target_bytes:
            break
    return docs


def write_jsonl_gz(path: Path, docs: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")


def main() -> None:
    load_dotenv()
    sanitize_env()
    DATA_DIR.mkdir(exist_ok=True)
    DOCS_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print(f"collecting ~{(TRAIN_BYTES + HELDOUT_BYTES) / 1e6:.0f} MB from FineWeb-Edu ...")
    docs = collect_documents(TRAIN_BYTES + HELDOUT_BYTES)
    train, heldout = document_split(docs, heldout_bytes=HELDOUT_BYTES, seed=SPLIT_SEED)

    write_jsonl_gz(DATA_DIR / "train.jsonl.gz", train)
    write_jsonl_gz(DATA_DIR / "heldout.jsonl.gz", heldout)

    manifest = {
        "source": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "selection": f"first documents with {MIN_DOC_BYTES} <= utf8_len <= {MAX_DOC_BYTES}",
        "split_seed": SPLIT_SEED,
        "train": {
            "n_docs": len(train),
            "n_bytes": sum(utf8_len(d) for d in train),
            "sha256": corpus_sha256(train),
        },
        "heldout": {
            "n_docs": len(heldout),
            "n_bytes": sum(utf8_len(d) for d in heldout),
            "sha256": corpus_sha256(heldout),
        },
    }
    for path in (DATA_DIR / "manifest.json", DOCS_ARTIFACTS / "data_manifest.json"):
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

    if os.environ.get("WANDB_MODE", "online") != "disabled":
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation"),
            job_type="data",
            name="fineweb-edu-slice-v0",
            config=manifest,
        )
        art = wandb.Artifact(
            "fineweb-edu-slice",
            type="dataset",
            description="Frozen vertical-slice FineWeb-Edu split (document-level, byte-budgeted)",
            metadata=manifest,
        )
        art.add_file(str(DATA_DIR / "train.jsonl.gz"))
        art.add_file(str(DATA_DIR / "heldout.jsonl.gz"))
        art.add_file(str(DATA_DIR / "manifest.json"))
        run.log_artifact(art)
        run.finish()
        print("logged W&B dataset artifact: fineweb-edu-slice")


if __name__ == "__main__":
    main()
