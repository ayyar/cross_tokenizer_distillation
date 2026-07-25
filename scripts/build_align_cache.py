"""Prebuild the student/teacher alignment cache for a train file (CPU-only).

The trainer builds this lazily, but for the scale-up slice it is worth doing
on CPU while the GPU is busy with other runs.

Usage: uv run scripts/build_align_cache.py --train-file data/train_big.jsonl.gz \
           --out data/align_cache_big.pkl
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-file", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    load_dotenv()

    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from train_ablate import build_or_load_alignments

    with gzip.open(args.train_file, "rt", encoding="utf-8") as f:
        docs = [json.loads(line)["text"] for line in f]
    build_or_load_alignments(docs, Path(args.out))
    print(f"alignment cache ready: {args.out}")


if __name__ == "__main__":
    main()
