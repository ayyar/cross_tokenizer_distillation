"""Extend the frozen train slice for the scale-up runs (4x byte budget).

The vertical-slice train (20 MB) and held-out (2 MB) sets stay byte-identical
— every existing number remains comparable. This script streams the same
FineWeb-Edu sample-10BT prefix with the same document filters, skips every
document already frozen (matched by sha256 of the text, so prefix-boundary
semantics cannot bite), and appends the next qualifying documents until the
train budget reaches BIG_TRAIN_BYTES total.

Output: data/train_big.jsonl.gz  (frozen train docs, in their frozen order,
followed by the new docs in stream order), data/manifest_big.json, and a
`fineweb-edu-slice-big` W&B dataset artifact.

Usage: uv run scripts/prepare_data_big.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from ctd.data import corpus_sha256, utf8_len
from ctd.runtime import sanitize_env

BIG_TRAIN_BYTES = 80_000_000
MIN_DOC_BYTES = 1_000
MAX_DOC_BYTES = 50_000
DATA_DIR = Path("data")


def load_jsonl_gz(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    load_dotenv()
    sanitize_env()
    train = load_jsonl_gz(DATA_DIR / "train.jsonl.gz")
    heldout = load_jsonl_gz(DATA_DIR / "heldout.jsonl.gz")
    frozen = {doc_hash(d) for d in train} | {doc_hash(d) for d in heldout}
    train_bytes = sum(utf8_len(d) for d in train)
    print(f"frozen: {len(frozen)} docs, train {train_bytes / 1e6:.1f} MB")

    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    )
    extra: list[str] = []
    acc = train_bytes
    seen_frozen: set[str] = set()
    for row in ds:
        text = row["text"]
        n = utf8_len(text)
        if not (MIN_DOC_BYTES <= n <= MAX_DOC_BYTES):
            continue
        h = doc_hash(text)
        if h in frozen:
            seen_frozen.add(h)
            continue
        extra.append(text)
        acc += n
        if acc >= BIG_TRAIN_BYTES:
            break
    print(
        f"collected {len(extra)} new docs ({(acc - train_bytes) / 1e6:.1f} MB); "
        f"passed {len(seen_frozen)}/{len(frozen)} frozen docs in the stream"
    )
    assert len(seen_frozen) == len(frozen), (
        "did not encounter every frozen doc while streaming — the stream prefix "
        "changed upstream; refusing to freeze a big slice that is not a superset"
    )

    big = train + extra
    with gzip.open(DATA_DIR / "train_big.jsonl.gz", "wt", encoding="utf-8") as f:
        for d in big:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

    manifest = {
        "source": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "base_train_sha256": corpus_sha256(train),
        "n_docs": len(big),
        "n_bytes": sum(utf8_len(d) for d in big),
        "n_new_docs": len(extra),
        "sha256": corpus_sha256(big),
        "heldout": "unchanged (data/heldout.jsonl.gz)",
    }
    (DATA_DIR / "manifest_big.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

    if os.environ.get("WANDB_MODE", "online") != "disabled":
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation"),
            job_type="data",
            name="fineweb-edu-slice-big-v0",
            config=manifest,
        )
        art = wandb.Artifact(
            "fineweb-edu-slice-big",
            type="dataset",
            description="4x train slice for scale-up; superset of the frozen slice, held-out unchanged",
            metadata=manifest,
        )
        art.add_file(str(DATA_DIR / "train_big.jsonl.gz"))
        art.add_file(str(DATA_DIR / "manifest_big.json"))
        run.log_artifact(art)
        run.finish()
        print("logged W&B dataset artifact: fineweb-edu-slice-big")


if __name__ == "__main__":
    main()
