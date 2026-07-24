"""Cache-approximation-error measurement (pilot gate 2, proposal section 5).

Streams full-vocabulary teacher distributions on a document subsample and
measures, against exact values:

  1. top-k coverage (k=16/32/128): teacher mass inside the cached head
  2. shared-support mass: total mass on byte-mappable tokens (full vocab)
     and on mapped tokens within top-32 (what the A3 partition actually uses)
  3. re-temperature error at tau=2: TV distance between the exact
     re-tempered top-32+OTHER partition and the cache-only approximation
     (renormalize p^(1/tau) within top-32; treat OTHER as one pseudo-event)
  4. future-ULD-cache error: W1 between the true sorted distribution and a
     reconstruction from sorted top-128 + a 32-bin log-prob histogram tail
  5. cache round-trip: recomputed top-32 probs vs the stored fp16 rows

Writes docs/artifacts/cache_error_report.json.

Usage: uv run scripts/measure_cache_error.py   (after score_teacher.py)
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from ctd.runtime import ensure_torch_ops_runnable

TEACHER = "Qwen/Qwen3-4B-Base"
STUDENT_TOK = "HuggingFaceTB/SmolLM2-135M"
CACHE_DIR = Path("data/teacher_cache/qwen3-4b-base")
N_DOCS = 30
SEED = 0
MAX_LENGTH = 2048
TAU = 2.0
ULD_HEAD = 128
ULD_BINS = 32


class Agg:
    def __init__(self):
        self.vals: list[np.ndarray] = []

    def add(self, x: torch.Tensor):
        self.vals.append(x.detach().float().cpu().numpy())

    def summary(self) -> dict:
        v = np.concatenate(self.vals)
        return {
            "mean": float(v.mean()),
            "p10": float(np.quantile(v, 0.10)),
            "p95": float(np.quantile(v, 0.95)),
            "max": float(v.max()),
            "n": int(v.size),
        }


@torch.no_grad()
def main() -> None:
    load_dotenv()
    ensure_torch_ops_runnable()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ctd.vocabmap import build_id_map

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    k_cache = manifest["k"]
    doc_offsets = np.asarray(manifest["doc_offsets"])
    topk_ids = np.load(CACHE_DIR / "topk_ids.npy", mmap_mode="r")
    topk_probs = np.load(CACHE_DIR / "topk_probs.npy", mmap_mode="r")

    with gzip.open("data/train.jsonl.gz", "rt", encoding="utf-8") as f:
        docs = [json.loads(line)["text"] for line in f]
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(len(docs), N_DOCS, replace=False))

    tok = AutoTokenizer.from_pretrained(TEACHER)
    student_tok = AutoTokenizer.from_pretrained(STUDENT_TOK)
    id_map = build_id_map(tok, student_tok, teacher_head_dim=151_936)
    mappable = torch.from_numpy(id_map >= 0).cuda()  # [V] bool

    model = (
        AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    )

    cov16, cov32, cov128 = Agg(), Agg(), Agg()
    mapped_full, mapped_top32 = Agg(), Agg()
    retemp_tv, uld_w1_err, roundtrip = Agg(), Agg(), Agg()
    n_pos = 0
    t0 = time.time()

    for di in sample:
        ids = tok.encode(docs[di], add_special_tokens=False)[:MAX_LENGTH]
        window = torch.tensor(ids, dtype=torch.long, device="cuda")
        logits = model(window.unsqueeze(0)).logits.squeeze(0).float()
        probs = F.softmax(logits, dim=-1)  # [T, V] exact, full context
        t = probs.shape[0]
        n_pos += t

        srt = torch.sort(probs, dim=-1, descending=True).values
        cov16.add(srt[:, :16].sum(-1))
        cov32.add(srt[:, :32].sum(-1))
        cov128.add(srt[:, :128].sum(-1))
        mapped_full.add((probs * mappable).sum(-1))

        pk = probs.topk(k_cache, dim=-1)
        top_mapped = mappable[pk.indices]
        mapped_top32.add((pk.values * top_mapped).sum(-1))

        # --- re-temperature at tau: exact partition vs cache-only approx ---
        pt = probs ** (1.0 / TAU)
        pt = pt / pt.sum(-1, keepdim=True)
        exact_head = pt.gather(-1, pk.indices)
        exact_part = torch.cat(
            [exact_head, (1 - exact_head.sum(-1, keepdim=True)).clamp_min(0)], dim=-1
        )
        approx_raw = pk.values ** (1.0 / TAU)
        other_raw = (1 - pk.values.sum(-1, keepdim=True)).clamp_min(0) ** (1.0 / TAU)
        z = approx_raw.sum(-1, keepdim=True) + other_raw
        approx_part = torch.cat([approx_raw / z, other_raw / z], dim=-1)
        retemp_tv.add(0.5 * (exact_part - approx_part).abs().sum(-1))

        # --- future ULD cache: sorted top-128 + log-histogram tail ---
        head = srt[:, :ULD_HEAD]
        tail = srt[:, ULD_HEAD:]
        edges = torch.logspace(-12, 0, ULD_BINS + 1, device=probs.device)
        centers = (edges[:-1] * edges[1:]).sqrt()
        recon_rows = []
        for r in range(t):  # per-row histogram reconstruction
            counts = torch.histogram(
                tail[r].cpu(), bins=edges.cpu()
            ).hist.long()
            rec = torch.repeat_interleave(centers.cpu(), counts)
            # descending order, padded/truncated to tail length
            rec = torch.flip(rec, dims=[0])
            if rec.numel() < tail.shape[1]:
                rec = F.pad(rec, (0, tail.shape[1] - rec.numel()))
            recon_rows.append(rec[: tail.shape[1]])
        recon_tail = torch.stack(recon_rows).cuda()
        uld_w1_err.add((tail - recon_tail).abs().sum(-1))

        # --- cache round-trip on the strided-context cache rows ---
        a = int(doc_offsets[di])
        cache_p = torch.from_numpy(np.asarray(topk_probs[a : a + t], dtype=np.float32)).cuda()
        cache_i = torch.from_numpy(np.asarray(topk_ids[a : a + t], dtype=np.int64)).cuda()
        # context differs (cache used strided windows, this pass full-window):
        # compare where contexts coincide -> first min(t, MAX_LENGTH) rows of doc
        exact_at_cached = probs.gather(-1, cache_i)
        roundtrip.add((exact_at_cached - cache_p).abs().max(-1).values)

    report = {
        "teacher": TEACHER,
        "n_docs": N_DOCS,
        "n_positions": n_pos,
        "seed": SEED,
        "tau": TAU,
        "topk_coverage": {
            "k16": cov16.summary(),
            "k32": cov32.summary(),
            "k128": cov128.summary(),
        },
        "shared_support_mass": {
            "full_vocab_mappable": mapped_full.summary(),
            "mapped_within_top32": mapped_top32.summary(),
        },
        "retemp_tau2_tv": retemp_tv.summary(),
        "uld_cache_w1_error_top128_hist32": uld_w1_err.summary(),
        "cache_roundtrip_max_abs_prob_diff": roundtrip.summary(),
        "wall_seconds": round(time.time() - t0, 1),
    }
    out = Path("docs/artifacts/cache_error_report.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
