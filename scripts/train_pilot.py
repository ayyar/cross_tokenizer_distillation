"""Pilot arms (proposal section 5): CE control, shared-string KL, ULD.

All arms share one loader so comparisons are internal to the pilot:
the FIRST <=1024 student tokens of each training document (no packing, no
cross-doc contamination — chunk-local context matches the teacher cache's
full-prefix context exactly, because every first chunk starts at byte 0).

Arms:
  ce    L = CE                                   (the pilot's own control)
  sskl  L = CE + beta * mean KL_topk+OTHER       (teacher cache, A3-style)
  uld   L = CE + beta * mean W1(sorted dists)    (online teacher, A2-style)

KD applies at common byte boundaries (ctd.align). beta is auto-calibrated:
steps 0..9 train CE-only while KD magnitudes are measured; beta is then
frozen at mean(CE)/mean(KD) so both terms start with equal weight (the
proposal's per-method loss-scale calibration, gate 3). Throughput per arm is
recorded (gate 1). Final metric: full held-out BPB, identical methodology to
the baselines.

Usage: uv run scripts/train_pilot.py --arm ce|sskl|uld [--seed 0]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from ctd.align import align_document
from ctd.bpb import corpus_bpb, score_document
from ctd.losses import topk_other_kl, uld_wasserstein
from ctd.runtime import ensure_torch_ops_runnable

STUDENT = "HuggingFaceTB/SmolLM2-135M"
TEACHER = "Qwen/Qwen3-4B-Base"
TEACHER_HEAD = 151_936
CACHE_DIR = Path("data/teacher_cache/qwen3-4b-base")
ALIGN_CACHE = Path("data/align_cache.pkl")

CHUNK = 1024
BATCH = 16
LR = 1e-4
WARMUP = 30
CALIB_STEPS = 10
EVAL_EVERY = 100
EVAL_SUBSAMPLE = 64
MAX_ULD_PER_BATCH = 1024
EVAL_MAX_LENGTH = 2048
EVAL_STRIDE = 1024


def load_split(name: str) -> list[str]:
    with gzip.open(f"data/{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def build_or_load_alignments(docs: list[str]):
    if ALIGN_CACHE.exists():
        with open(ALIGN_CACHE, "rb") as f:
            return pickle.load(f)
    from transformers import AutoTokenizer

    s_tok = AutoTokenizer.from_pretrained(STUDENT)
    t_tok = AutoTokenizer.from_pretrained(TEACHER)
    print(f"aligning {len(docs)} documents (once; cached to {ALIGN_CACHE}) ...")
    t0 = time.time()
    out = []
    for i, d in enumerate(docs):
        a = align_document(s_tok, t_tok, d)
        out.append(
            {
                "student_ids": a.student_ids.astype(np.int32),
                "teacher_ids": a.teacher_ids.astype(np.int32),
                "student_idx": a.student_idx.astype(np.int32),
                "teacher_idx": a.teacher_idx.astype(np.int32),
            }
        )
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(docs)} ({time.time() - t0:.0f}s)")
    with open(ALIGN_CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


def heldout_bpb(model, tok, texts):
    model.eval()
    scores = [
        score_document(
            model, tok, t, device="cuda", max_length=EVAL_MAX_LENGTH, stride=EVAL_STRIDE
        )
        for t in texts
    ]
    model.train()
    return corpus_bpb(scores)


def make_batches(aligns, doc_offsets, seed: int):
    """First-chunk batches: (doc_indices, padded ids, lengths, boundaries).

    Boundaries per doc are (student_idx, teacher_idx, cache_row) limited to
    the first chunk. Docs are shuffled, then length-sorted within groups of
    4 batches to bound padding waste without losing the shuffle.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(aligns))
    batches = []
    for g in range(0, len(order), BATCH * 4):
        group = sorted(
            order[g : g + BATCH * 4],
            key=lambda i: min(len(aligns[i]["student_ids"]), CHUNK),
            reverse=True,
        )
        for b in range(0, len(group), BATCH):
            batches.append(group[b : b + BATCH])
    out = []
    for doc_ids in batches:
        lens = [min(len(aligns[i]["student_ids"]), CHUNK) for i in doc_ids]
        L = max(lens)
        ids = np.zeros((len(doc_ids), L), dtype=np.int64)
        mask = np.zeros((len(doc_ids), L), dtype=np.int64)
        bounds = []  # (row_in_batch, student_pos, teacher_idx, cache_row)
        for r, (i, ln) in enumerate(zip(doc_ids, lens)):
            a = aligns[i]
            ids[r, :ln] = a["student_ids"][:ln]
            mask[r, :ln] = 1
            keep = a["student_idx"] < ln
            for s_idx, t_idx in zip(a["student_idx"][keep], a["teacher_idx"][keep]):
                bounds.append((r, int(s_idx), int(t_idx), int(doc_offsets[i] + t_idx)))
        out.append((list(doc_ids), ids, mask, np.asarray(lens), np.asarray(bounds)))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["ce", "sskl", "uld"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    load_dotenv()
    ensure_torch_ops_runnable()
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    docs = load_split("train")
    heldout = load_split("heldout")
    aligns = build_or_load_alignments(docs)

    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    doc_offsets = np.asarray(manifest["doc_offsets"])
    batches = make_batches(aligns, doc_offsets, args.seed)
    n_tokens_total = sum(b[3].sum() for b in batches)
    n_bounds_total = sum(len(b[4]) for b in batches)
    print(
        f"{len(batches)} steps, {n_tokens_total / 1e6:.2f}M student tokens, "
        f"{n_bounds_total / 1e6:.2f}M aligned boundaries "
        f"({n_bounds_total / n_tokens_total:.2%} of tokens)"
    )

    s_tok = AutoTokenizer.from_pretrained(STUDENT)
    model = AutoModelForCausalLM.from_pretrained(STUDENT).cuda()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1, fused=True)
    n_steps = len(batches)

    teacher = None
    id_map_t = None
    topk_ids = topk_probs = None
    if args.arm == "sskl":
        from ctd.vocabmap import build_id_map

        t_tok = AutoTokenizer.from_pretrained(TEACHER)
        id_map = build_id_map(t_tok, s_tok, teacher_head_dim=TEACHER_HEAD)
        id_map_t = torch.from_numpy(id_map).cuda()
        topk_ids = np.load(CACHE_DIR / "topk_ids.npy", mmap_mode="r")
        topk_probs = np.load(CACHE_DIR / "topk_probs.npy", mmap_mode="r")
    elif args.arm == "uld":
        teacher = (
            AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16)
            .cuda()
            .eval()
        )

    import wandb
    import os

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation"),
        job_type="pilot",
        name=f"pilot-{args.arm}-smollm2-135m-seed{args.seed}",
        config={
            "arm": args.arm,
            "student": STUDENT,
            "teacher": TEACHER if args.arm != "ce" else None,
            "seed": args.seed,
            "chunk": CHUNK,
            "batch": BATCH,
            "lr": LR,
            "n_steps": n_steps,
            "n_train_tokens": int(n_tokens_total),
            "n_boundaries": int(n_bounds_total),
            "calib_steps": CALIB_STEPS,
            "loader": "first-chunk-per-doc, length-bucketed",
        },
    )

    eval_docs = heldout[:EVAL_SUBSAMPLE]
    run.log({"eval/bpb_subsample": heldout_bpb(model, s_tok, eval_docs), "tokens_seen": 0})

    beta = 0.0
    calib_ce, calib_kd = [], []
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    tokens_seen = 0

    def lr_at(step):
        if step < WARMUP:
            return LR * (step + 1) / WARMUP
        t = (step - WARMUP) / max(1, n_steps - WARMUP)
        return LR * 0.5 * (1 + math.cos(math.pi * t))

    for step, (doc_ids, ids, mask, lens, bounds) in enumerate(batches):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ids_t = torch.from_numpy(ids).cuda()
        mask_t = torch.from_numpy(mask).cuda()
        labels = ids_t.masked_fill(mask_t == 0, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids_t, attention_mask=mask_t, labels=labels)
        ce = out.loss
        tokens_seen += int(lens.sum())

        kd = None
        kd_stats: dict[str, float] = {}
        if args.arm != "ce" and len(bounds):
            rows = torch.from_numpy(bounds[:, 0]).cuda()
            pos = torch.from_numpy(bounds[:, 1]).cuda()
            s_logits = out.logits.float()[rows, pos]  # [Nb, Vs]
            if args.arm == "sskl":
                cache_rows = bounds[:, 3]
                tk_ids = torch.from_numpy(
                    np.asarray(topk_ids[cache_rows], dtype=np.int64)
                ).cuda()
                tk_probs = torch.from_numpy(
                    np.asarray(topk_probs[cache_rows], dtype=np.float32)
                ).cuda()
                mapped = id_map_t[tk_ids]  # -1 where unmapped
                kd_vec, kd_stats = topk_other_kl(
                    F.log_softmax(s_logits, dim=-1), mapped, tk_probs
                )
                kd = kd_vec.mean()
            else:  # uld
                sel = np.arange(len(bounds))
                if len(sel) > MAX_ULD_PER_BATCH:
                    sel = rng.choice(len(sel), MAX_ULD_PER_BATCH, replace=False)
                sel_t = torch.from_numpy(sel).cuda()
                with torch.no_grad():
                    t_lens = [
                        int(bounds[bounds[:, 0] == r][:, 2].max()) + 1
                        for r in range(ids.shape[0])
                        if (bounds[:, 0] == r).any()
                    ]
                    Lt = max(t_lens)
                    t_ids = np.zeros((ids.shape[0], Lt), dtype=np.int64)
                    for r in range(ids.shape[0]):
                        tid = aligns[doc_ids[r]]["teacher_ids"][:Lt]
                        t_ids[r, : len(tid)] = tid
                    t_ids_t = torch.from_numpy(t_ids).cuda()
                    t_logits = teacher(t_ids_t).logits
                    t_rows = torch.from_numpy(bounds[sel, 0]).cuda()
                    t_pos = torch.from_numpy(bounds[sel, 2]).cuda()
                    t_probs = F.softmax(t_logits[t_rows, t_pos].float(), dim=-1)
                kd = uld_wasserstein(s_logits[sel_t], t_probs).mean()

        if args.arm != "ce" and kd is not None:
            if step < CALIB_STEPS:
                calib_ce.append(ce.item())
                calib_kd.append(kd.item())
                loss = ce  # CE-only while calibrating the KD scale
            else:
                if step == CALIB_STEPS and beta == 0.0:
                    beta = float(np.mean(calib_ce) / np.mean(calib_kd))
                    run.summary["kd/beta"] = beta
                    print(f"calibrated beta = {beta:.4f}")
                loss = ce + beta * kd
        else:
            loss = ce

        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % 10 == 0:
            log = {
                "train/ce": ce.item(),
                "train/grad_norm": gnorm.item(),
                "train/lr": lr_at(step),
                "train/tokens_per_sec": tokens_seen / (time.time() - t0),
                "tokens_seen": tokens_seen,
            }
            if kd is not None:
                log["train/kd"] = kd.item()
                log["train/beta"] = beta
                log.update({f"kd/{k}": v for k, v in kd_stats.items()})
            run.log(log)
        if (step + 1) % EVAL_EVERY == 0 and step + 1 < n_steps:
            bpb = heldout_bpb(model, s_tok, eval_docs)
            run.log({"eval/bpb_subsample": bpb, "tokens_seen": tokens_seen})
            print(f"step {step + 1}/{n_steps}: ce {ce.item():.4f}, subsample BPB {bpb:.4f}")

    print("final full held-out eval ...")
    final_bpb = heldout_bpb(model, s_tok, heldout)
    wall = time.time() - t0
    run.summary["heldout/bpb"] = final_bpb
    run.summary["train/wall_seconds"] = wall
    run.summary["train/tokens_per_sec_final"] = tokens_seen / wall
    result = {
        "arm": args.arm,
        "seed": args.seed,
        "n_train_tokens": int(tokens_seen),
        "n_boundaries": int(n_bounds_total),
        "beta": beta,
        "heldout_bpb_final": final_bpb,
        "wall_seconds": round(wall, 1),
        "tokens_per_sec": round(tokens_seen / wall, 1),
    }
    Path("outputs").mkdir(exist_ok=True)
    Path(f"outputs/pilot_{args.arm}_seed{args.seed}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    run.finish()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
