"""Teacher scoring pass: Qwen3-4B-Base over the frozen train slice.

Writes a memory-mapped cache (proposal section 3.1, A3/A5-style statistics):

    data/teacher_cache/qwen3-4b-base/
        topk_ids.npy     int32 [N, 32]   top-32 token ids after each position
        topk_probs.npy   fp16  [N, 32]   their probabilities (softmax, fp32 math)
        obs_logprob.npy  fp16  [N]       logprob of the actually-next token (NaN at doc end)
        span_ends.npy    int32 [N]       byte offset where each teacher token ends
        manifest.json                    per-doc offsets + config + throughput

Row i of a document's slice is the teacher's next-token distribution AFTER
consuming tokens[0..i] of that document. Strided windows guarantee >=1024
tokens of context for every stored row (except early rows of each document,
which have full available context). Arrays are written straight into
preallocated memmaps — no per-token Python objects.

The optional --tail-hist flag additionally writes tail_counts.npy — per-row
32-bin log-histogram counts of the probability tail beyond top-k — the sorted
cache the ULD error gate validated (ctd.uldcache; W1 reconstruction error
0.0089 at k=128).

Usage: uv run scripts/score_teacher.py [--k 128 --tail-hist --out-dir ...]
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from ctd.runtime import ensure_torch_ops_runnable
from ctd.tokenspans import token_byte_spans
from ctd.uldcache import N_BINS, tail_bin_counts

TEACHER = "Qwen/Qwen3-4B-Base"
MAX_LENGTH = 2048
STRIDE = 1024


def load_docs(path: str) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


@torch.no_grad()
def score_doc_into(
    model,
    ids: list[int],
    k: int,
    topk_ids,
    topk_probs,
    obs_logprob,
    tail_counts=None,
    device="cuda",
) -> None:
    """Fill cache rows [0..T) for one document (arrays are per-doc views)."""
    t = len(ids)
    filled = 0
    pending = None  # prob row of the previous window's last position
    while filled < t:
        end = min(filled + STRIDE, t) if filled > 0 else min(MAX_LENGTH, t)
        ctx_start = max(0, end - MAX_LENGTH)
        window = torch.tensor(ids[ctx_start:end], dtype=torch.long, device=device)
        logits = model(window.unsqueeze(0)).logits.squeeze(0).float()
        probs = F.softmax(logits, dim=-1)
        pk = probs.topk(k, dim=-1)
        lo = filled - ctx_start  # first local row not yet stored
        topk_ids[filled:end] = pk.indices[lo:].cpu().numpy().astype(np.int32)
        topk_probs[filled:end] = pk.values[lo:].cpu().numpy().astype(np.float16)
        if tail_counts is not None:
            tail_counts[filled:end] = (
                tail_bin_counts(probs[lo:], pk.values[lo:]).cpu().numpy()
            )
        # row filled-1's next token is window[lo]; its probs live in `pending`
        if pending is not None:
            obs_logprob[filled - 1] = float(pending[ids[filled]].log())
        # observed next token for rows filled..end-2 within this window's span
        nxt = window[lo + 1 :]
        if nxt.numel():
            lp = probs[lo : lo + nxt.numel()].gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
            obs_logprob[filled : filled + nxt.numel()] = (
                lp.log().cpu().numpy().astype(np.float16)
            )
        pending = probs[-1] if end < t else None
        filled = end
    # last row's observed-next crosses the doc end
    obs_logprob[t - 1] = np.nan


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--tail-hist", action="store_true", help="write ULD tail histogram")
    p.add_argument("--train-file", default="data/train.jsonl.gz")
    p.add_argument("--out-dir", default="data/teacher_cache/qwen3-4b-base")
    args = p.parse_args()
    K = args.k
    CACHE_DIR = Path(args.out_dir)

    load_dotenv()
    ensure_torch_ops_runnable()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    docs = load_docs(args.train_file)
    tok = AutoTokenizer.from_pretrained(TEACHER)

    print("tokenizing + spans (pass 1: sizes)...")
    all_ids: list[list[int]] = []
    all_ends: list[np.ndarray] = []
    for d in docs:
        spans = token_byte_spans(tok, d)  # verifies byte reconstruction
        all_ids.append(tok.encode(d, add_special_tokens=False))
        all_ends.append(np.asarray([e for _, e in spans], dtype=np.int32))
        assert len(all_ids[-1]) == len(all_ends[-1])
    counts = np.asarray([len(x) for x in all_ids], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    n_total = int(offsets[-1])
    print(f"{len(docs)} docs, {n_total / 1e6:.2f}M teacher tokens")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    topk_ids = np.lib.format.open_memmap(
        CACHE_DIR / "topk_ids.npy", mode="w+", dtype=np.int32, shape=(n_total, K)
    )
    topk_probs = np.lib.format.open_memmap(
        CACHE_DIR / "topk_probs.npy", mode="w+", dtype=np.float16, shape=(n_total, K)
    )
    obs_logprob = np.lib.format.open_memmap(
        CACHE_DIR / "obs_logprob.npy", mode="w+", dtype=np.float16, shape=(n_total,)
    )
    span_ends = np.lib.format.open_memmap(
        CACHE_DIR / "span_ends.npy", mode="w+", dtype=np.int32, shape=(n_total,)
    )
    tail_counts = None
    if args.tail_hist:
        tail_counts = np.lib.format.open_memmap(
            CACHE_DIR / "tail_counts.npy",
            mode="w+",
            dtype=np.int32,
            shape=(n_total, N_BINS),
        )

    model = (
        AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    )
    t0 = time.time()
    for i, ids in enumerate(all_ids):
        a, b = offsets[i], offsets[i + 1]
        span_ends[a:b] = all_ends[i]
        score_doc_into(
            model,
            ids,
            K,
            topk_ids[a:b],
            topk_probs[a:b],
            obs_logprob[a:b],
            None if tail_counts is None else tail_counts[a:b],
        )
        if (i + 1) % 200 == 0:
            done = int(offsets[i + 1])
            rate = done / (time.time() - t0)
            print(f"{i + 1}/{len(docs)} docs, {done / 1e6:.2f}M tokens, {rate:.0f} tok/s")
    wall = time.time() - t0

    manifest = {
        "teacher": TEACHER,
        "k": K,
        "max_length": MAX_LENGTH,
        "stride": STRIDE,
        "n_docs": len(docs),
        "n_tokens": n_total,
        "doc_offsets": offsets.tolist(),
        "wall_seconds": round(wall, 1),
        "tokens_per_second": round(n_total / wall, 1),
        "tail_hist": bool(args.tail_hist),
        "tail_hist_bins": N_BINS if args.tail_hist else 0,
        "bytes_per_token_cache": int(
            topk_ids.itemsize * K
            + topk_probs.itemsize * K
            + 2
            + 4
            + (4 * N_BINS if args.tail_hist else 0)
        ),
    }
    (CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for arr in (topk_ids, topk_probs, obs_logprob, span_ends):
        arr.flush()
    if tail_counts is not None:
        tail_counts.flush()
    print(
        f"cache complete: {n_total / 1e6:.2f}M tokens in {wall / 60:.1f} min "
        f"({n_total / wall:.0f} tok/s), "
        f"{sum(f.stat().st_size for f in CACHE_DIR.glob('*.npy')) / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
