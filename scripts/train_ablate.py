"""Ablation-phase training: the pilot's follow-up sweep (proposal section 5).

One script, five arms, shared first-chunk loader (identical to the pilot's,
so every run is comparable to the pilot numbers):

  ce         CE only (control / refactor gate)
  sskl       CE + beta * KL over {byte-mapped top-k} + OTHER   (cache, A3)
  uld        CE + beta * W1 vs sorted-cache teacher            (cache, A2)
  alm_bkl    CE + beta * binarized chunk-likelihood KL         (cache, A4-prelim:
             no outcome debiasing — the faithful A4 needs endpoint
             boundary-start mass the cache does not yet store)
  alm_huber  CE + beta * Huber(chunk logprob difference)       (cache, A4b)

beta is auto-calibrated exactly as in the pilot (steps 0..9 CE-only while KD
magnitudes are measured; beta = mean(CE)/mean(KD)), then multiplied by
--beta-scale — the sweep axis Gate 4 demanded. --k slices the cached top-k
head for sskl (cache must be scored with k >= --k).

Every run carries a hypothesis (--note) and tags (--tags) into W&B.

Usage:
  uv run scripts/train_ablate.py --arm sskl --beta-scale 0.3 --k 32 \
      --note "hypothesis text" --tags ablation,beta-sweep
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from ctd.align import align_document
from ctd.alm import doc_chunks
from ctd.bpb import corpus_bpb, score_document
from ctd.losses import (
    alm_binary_kl,
    alm_log_huber,
    topk_other_kl,
    uld_wasserstein_cached,
)
from ctd.runtime import ensure_torch_ops_runnable

STUDENT = "HuggingFaceTB/SmolLM2-135M"
TEACHER = "Qwen/Qwen3-4B-Base"
TEACHER_HEAD = 151_936

CHUNK = 1024
BATCH = 16
WARMUP = 30
CALIB_STEPS = 10
EVAL_EVERY = 100
EVAL_SUBSAMPLE = 64
MAX_ULD_PER_BATCH = 1024
# KD-position cap per batch (sskl boundaries / alm chunks). The [N, 49152]
# fp32 student tensors at KD positions are the memory driver; uncapped
# (~10-16k positions) they push the step peak past the shared-GPU limit and
# WDDM spilling makes steps ~100x slower. The KD term is a mean over
# positions, so a subsample is an unbiased estimate; coverage is logged.
MAX_KD_PER_BATCH = 4096
EVAL_MAX_LENGTH = 2048
EVAL_STRIDE = 1024

ARMS = ["ce", "sskl", "uld", "alm_bkl", "alm_huber"]


def load_split(name: str) -> list[str]:
    with gzip.open(f"data/{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def build_or_load_alignments(docs: list[str], cache_path: Path):
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    from transformers import AutoTokenizer

    s_tok = AutoTokenizer.from_pretrained(STUDENT)
    t_tok = AutoTokenizer.from_pretrained(TEACHER)
    print(f"aligning {len(docs)} documents (once; cached to {cache_path}) ...")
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
    with open(cache_path, "wb") as f:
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


def make_batches(aligns, doc_offsets, seed: int, arm: str, obs_logprob=None):
    """First-chunk batches, identical ordering to the pilot for a given seed.

    Boundary payload (sskl/uld): rows of (batch_row, student_pos, teacher_idx,
    cache_row). Chunk payload (alm_*): flat token entries (chunk, row, pos)
    plus per-chunk teacher logprobs.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(aligns))
    groups = []
    for g in range(0, len(order), BATCH * 4):
        group = sorted(
            order[g : g + BATCH * 4],
            key=lambda i: min(len(aligns[i]["student_ids"]), CHUNK),
            reverse=True,
        )
        for b in range(0, len(group), BATCH):
            groups.append(group[b : b + BATCH])
    out = []
    for doc_ids in groups:
        lens = [min(len(aligns[i]["student_ids"]), CHUNK) for i in doc_ids]
        L = max(lens)
        ids = np.zeros((len(doc_ids), L), dtype=np.int64)
        mask = np.zeros((len(doc_ids), L), dtype=np.int64)
        bounds = []
        entry_chunk, entry_row, entry_pos = [], [], []
        chunk_tlp, chunk_ntok = [], []
        for r, (i, ln) in enumerate(zip(doc_ids, lens)):
            a = aligns[i]
            ids[r, :ln] = a["student_ids"][:ln]
            mask[r, :ln] = 1
            if arm in ("sskl", "uld"):
                keep = a["student_idx"] < ln
                for s_idx, t_idx in zip(a["student_idx"][keep], a["teacher_idx"][keep]):
                    bounds.append(
                        (r, int(s_idx), int(t_idx), int(doc_offsets[i] + t_idx))
                    )
            elif arm in ("alm_bkl", "alm_huber"):
                off = doc_offsets[i]
                obs = np.asarray(
                    obs_logprob[off : off + len(a["teacher_ids"])], dtype=np.float32
                )
                c = doc_chunks(a["student_idx"], a["teacher_idx"], obs, ln)
                for lo, hi, tlp, ntok in zip(
                    c.s_lo, c.s_hi, c.t_logprob, c.n_student_tokens
                ):
                    cid = len(chunk_tlp)
                    chunk_tlp.append(float(tlp))
                    chunk_ntok.append(int(ntok))
                    for p in range(int(lo), int(hi)):
                        entry_chunk.append(cid)
                        entry_row.append(r)
                        entry_pos.append(p)
        out.append(
            {
                "doc_ids": list(doc_ids),
                "ids": ids,
                "mask": mask,
                "lens": np.asarray(lens),
                "bounds": np.asarray(bounds, dtype=np.int64).reshape(-1, 4),
                "entry": (
                    np.asarray(entry_chunk, dtype=np.int64),
                    np.asarray(entry_row, dtype=np.int64),
                    np.asarray(entry_pos, dtype=np.int64),
                ),
                "chunk_tlp": np.asarray(chunk_tlp, dtype=np.float32),
                "chunk_ntok": np.asarray(chunk_ntok, dtype=np.float32),
            }
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--beta-scale", type=float, default=1.0)
    p.add_argument("--k", type=int, default=32, help="top-k head slice for sskl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cache-dir", default="data/teacher_cache/qwen3-4b-base-k128")
    p.add_argument("--train-file", default="data/train.jsonl.gz")
    p.add_argument("--align-cache", default="data/align_cache.pkl")
    p.add_argument("--note", required=True, help="hypothesis for this run")
    p.add_argument("--tags", default="", help="comma-separated W&B tags")
    p.add_argument("--group", default="ablation-grid")
    p.add_argument("--run-name", default=None)
    p.add_argument(
        "--limit-batches",
        type=int,
        default=0,
        help="smoke-test only: truncate each epoch to this many batches",
    )
    args = p.parse_args()
    # The 4090 is shared with the host desktop (WSL2): without headroom the
    # WDDM driver spills GPU memory to system RAM and steps take minutes.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    load_dotenv()
    ensure_torch_ops_runnable()
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    with gzip.open(args.train_file, "rt", encoding="utf-8") as f:
        docs = [json.loads(line)["text"] for line in f]
    heldout = load_split("heldout")
    aligns = build_or_load_alignments(docs, Path(args.align_cache))

    cache_dir = Path(args.cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    doc_offsets = np.asarray(manifest["doc_offsets"])
    obs_logprob = topk_ids = topk_probs = tail_counts = id_map_t = None
    if args.arm == "sskl":
        assert manifest["k"] >= args.k, f"cache k={manifest['k']} < --k {args.k}"
        from ctd.vocabmap import build_id_map

        s_tok_tmp = AutoTokenizer.from_pretrained(STUDENT)
        t_tok_tmp = AutoTokenizer.from_pretrained(TEACHER)
        id_map = build_id_map(t_tok_tmp, s_tok_tmp, teacher_head_dim=TEACHER_HEAD)
        id_map_t = torch.from_numpy(id_map).cuda()
        topk_ids = np.load(cache_dir / "topk_ids.npy", mmap_mode="r")
        topk_probs = np.load(cache_dir / "topk_probs.npy", mmap_mode="r")
    elif args.arm == "uld":
        assert manifest.get("tail_hist"), "uld arm needs a --tail-hist cache"
        topk_probs = np.load(cache_dir / "topk_probs.npy", mmap_mode="r")
        tail_counts = np.load(cache_dir / "tail_counts.npy", mmap_mode="r")
    elif args.arm in ("alm_bkl", "alm_huber"):
        obs_logprob = np.load(cache_dir / "obs_logprob.npy", mmap_mode="r")

    epoch_batches = make_batches(aligns, doc_offsets, args.seed, args.arm, obs_logprob)
    if args.limit_batches:
        epoch_batches = epoch_batches[: args.limit_batches]
    steps_per_epoch = len(epoch_batches)
    n_steps = steps_per_epoch * args.epochs
    n_tokens_epoch = sum(int(b["lens"].sum()) for b in epoch_batches)
    print(
        f"{steps_per_epoch} steps/epoch x {args.epochs}, "
        f"{n_tokens_epoch / 1e6:.2f}M student tokens/epoch"
    )

    s_tok = AutoTokenizer.from_pretrained(STUDENT)
    model = AutoModelForCausalLM.from_pretrained(STUDENT).cuda()
    # Cuts train-step peak from ~24GB (VRAM edge -> WDDM spill, 100x slowdown)
    # to ~13GB, leaving room for the KD tensors. The ce refactor-gate run
    # quantifies any numerical drift vs the non-checkpointed pilot.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, fused=True)

    import wandb

    name = args.run_name or (
        f"abl-{args.arm}"
        + (f"-k{args.k}" if args.arm == "sskl" else "")
        + f"-bs{args.beta_scale:g}"
        + (f"-ep{args.epochs}" if args.epochs > 1 else "")
        + f"-seed{args.seed}"
    )
    auto_tags = [f"arm:{args.arm}", f"beta-scale:{args.beta_scale:g}", f"seed:{args.seed}"]
    if args.arm == "sskl":
        auto_tags.append(f"k:{args.k}")
    tags = auto_tags + [t.strip() for t in args.tags.split(",") if t.strip()]
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation"),
        job_type="ablation",
        group=args.group,
        name=name,
        notes=args.note,
        tags=tags,
        config={
            "arm": args.arm,
            "student": STUDENT,
            "teacher": TEACHER if args.arm != "ce" else None,
            "beta_scale": args.beta_scale,
            "k": args.k if args.arm == "sskl" else None,
            "seed": args.seed,
            "epochs": args.epochs,
            "chunk": CHUNK,
            "batch": BATCH,
            "lr": args.lr,
            "n_steps": n_steps,
            "n_train_tokens_epoch": n_tokens_epoch,
            "calib_steps": CALIB_STEPS,
            "cache_dir": str(cache_dir),
            "cache_k": manifest["k"],
            "train_file": args.train_file,
            "loader": "first-chunk-per-doc, length-bucketed (pilot-identical)",
            "hypothesis": args.note,
        },
    )

    eval_docs = heldout[:EVAL_SUBSAMPLE]
    run.log({"eval/bpb_subsample": heldout_bpb(model, s_tok, eval_docs), "tokens_seen": 0})

    beta = 0.0
    calib_ce, calib_kd = [], []
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    tokens_seen = 0
    step = 0

    def lr_at(s):
        if s < WARMUP:
            return args.lr * (s + 1) / WARMUP
        t = (s - WARMUP) / max(1, n_steps - WARMUP)
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))

    for epoch in range(args.epochs):
        if epoch > 0:
            epoch_batches = make_batches(
                aligns, doc_offsets, args.seed * 100_003 + epoch, args.arm, obs_logprob
            )
            if args.limit_batches:
                epoch_batches = epoch_batches[: args.limit_batches]
        for batch in epoch_batches:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            ids_t = torch.from_numpy(batch["ids"]).cuda()
            mask_t = torch.from_numpy(batch["mask"]).cuda()
            labels = ids_t.masked_fill(mask_t == 0, -100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids_t, attention_mask=mask_t, labels=labels)
            ce = out.loss
            tokens_seen += int(batch["lens"].sum())

            kd = None
            kd_stats: dict[str, float] = {}
            bounds = batch["bounds"]
            if args.arm == "sskl" and len(bounds):
                if len(bounds) > MAX_KD_PER_BATCH:
                    keep = np.sort(
                        rng.choice(len(bounds), MAX_KD_PER_BATCH, replace=False)
                    )
                    bounds = bounds[keep]
                rows = torch.from_numpy(bounds[:, 0]).cuda()
                pos = torch.from_numpy(bounds[:, 1]).cuda()
                s_logits = out.logits[rows, pos].float()
                cache_rows = bounds[:, 3]
                tk_ids = torch.from_numpy(
                    np.asarray(topk_ids[cache_rows][:, : args.k], dtype=np.int64)
                ).cuda()
                tk_probs = torch.from_numpy(
                    np.asarray(topk_probs[cache_rows][:, : args.k], dtype=np.float32)
                ).cuda()
                mapped = id_map_t[tk_ids]
                kd_vec, kd_stats = topk_other_kl(
                    F.log_softmax(s_logits, dim=-1), mapped, tk_probs
                )
                kd = kd_vec.mean()
                kd_stats["boundary_coverage"] = len(bounds) / len(batch["bounds"])
            elif args.arm == "uld" and len(bounds):
                sel = np.arange(len(bounds))
                if len(sel) > MAX_ULD_PER_BATCH:
                    sel = np.sort(rng.choice(len(sel), MAX_ULD_PER_BATCH, replace=False))
                rows = torch.from_numpy(bounds[sel, 0]).cuda()
                pos = torch.from_numpy(bounds[sel, 1]).cuda()
                s_logits = out.logits[rows, pos].float()
                cache_rows = bounds[sel, 3]
                head = torch.from_numpy(
                    np.asarray(topk_probs[cache_rows], dtype=np.float32)
                ).cuda()
                counts = torch.from_numpy(
                    np.asarray(tail_counts[cache_rows], dtype=np.int64)
                ).cuda()
                kd_vec = uld_wasserstein_cached(s_logits, head, counts)
                kd = kd_vec.mean()
                kd_stats = {"uld_positions": float(len(sel))}
            elif args.arm in ("alm_bkl", "alm_huber") and len(batch["chunk_tlp"]):
                ecn, ern, epn = batch["entry"]
                tlp = batch["chunk_tlp"]
                ntok = batch["chunk_ntok"]
                if len(tlp) > MAX_KD_PER_BATCH:
                    sel = np.sort(rng.choice(len(tlp), MAX_KD_PER_BATCH, replace=False))
                    emask = np.isin(ecn, sel)
                    ecn = np.searchsorted(sel, ecn[emask])
                    ern, epn = ern[emask], epn[emask]
                    tlp, ntok = tlp[sel], ntok[sel]
                ec, er, ep = (
                    torch.from_numpy(x).cuda() for x in (ecn, ern, epn)
                )
                sel_logits = out.logits[er, ep].float()  # [E, Vs]
                lse = torch.logsumexp(sel_logits, dim=-1)
                tgt = ids_t[er, ep + 1]
                lp = sel_logits.gather(1, tgt[:, None]).squeeze(1) - lse
                n_chunks = len(tlp)
                s_chunk = torch.zeros(n_chunks, device="cuda").index_add_(0, ec, lp)
                t_chunk = torch.from_numpy(tlp).cuda()
                if args.arm == "alm_bkl":
                    kd_vec = alm_binary_kl(s_chunk, t_chunk)
                else:
                    kd_vec = alm_log_huber(s_chunk, t_chunk)
                kd = kd_vec.mean()
                with torch.no_grad():
                    kd_stats = {
                        "n_chunks": float(n_chunks),
                        "chunk_coverage": float(n_chunks) / len(batch["chunk_tlp"]),
                        "chunk_student_tokens_mean": float(ntok.mean()),
                        "chunk_abs_dlogp_mean": (s_chunk - t_chunk).abs().mean().item(),
                    }

            if args.arm != "ce" and kd is not None:
                if step < CALIB_STEPS:
                    calib_ce.append(ce.item())
                    calib_kd.append(kd.item())
                    loss = ce
                else:
                    if beta == 0.0:
                        beta = args.beta_scale * float(
                            np.mean(calib_ce) / np.mean(calib_kd)
                        )
                        run.summary["kd/beta"] = beta
                        run.summary["kd/beta_calibrated_unit"] = beta / args.beta_scale
                        print(f"beta = {beta:.4f} (scale {args.beta_scale} x calibrated)")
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
                    "epoch": epoch,
                }
                if kd is not None:
                    log["train/kd"] = kd.item()
                    log["train/beta"] = beta
                    log.update({f"kd/{k}": v for k, v in kd_stats.items()})
                run.log(log)
            if (step + 1) % EVAL_EVERY == 0 and step + 1 < n_steps:
                bpb = heldout_bpb(model, s_tok, eval_docs)
                run.log({"eval/bpb_subsample": bpb, "tokens_seen": tokens_seen})
                print(
                    f"step {step + 1}/{n_steps}: ce {ce.item():.4f}, "
                    f"subsample BPB {bpb:.4f}"
                )
            step += 1

    print("final full held-out eval ...")
    final_bpb = heldout_bpb(model, s_tok, heldout)
    wall = time.time() - t0
    run.summary["heldout/bpb"] = final_bpb
    run.summary["train/wall_seconds"] = wall
    run.summary["train/tokens_per_sec_final"] = tokens_seen / wall
    result = {
        "arm": args.arm,
        "beta_scale": args.beta_scale,
        "k": args.k if args.arm == "sskl" else None,
        "seed": args.seed,
        "epochs": args.epochs,
        "n_train_tokens": int(tokens_seen),
        "beta": beta,
        "heldout_bpb_final": final_bpb,
        "wall_seconds": round(wall, 1),
        "tokens_per_sec": round(tokens_seen / wall, 1),
        "note": args.note,
        "tags": tags,
        "wandb_run": run.id,
    }
    Path("outputs").mkdir(exist_ok=True)
    Path(f"outputs/{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    run.finish()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
