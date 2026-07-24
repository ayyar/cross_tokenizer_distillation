"""Arm A0 vertical slice: CE fine-tune of SmolLM2-135M on the frozen train split.

This is the no-teacher baseline arm at 1/20 scale. Its purpose here is to
prove the full loop — frozen data -> packing -> training -> periodic held-out
BPB -> W&B logging -> results artifact — before any distillation arm exists.

Note an expected outcome, recorded so nobody over-reads the numbers later:
SmolLM2 was pretrained on FineWeb-Edu, so CE fine-tuning on more FineWeb-Edu
should move held-out BPB only slightly. The slice validates plumbing, not
headroom.

Usage: uv run scripts/train_a0.py [--seed 0]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv

from ctd.bpb import corpus_bpb, score_document
from ctd.data import pack_token_stream
from ctd.runtime import ensure_torch_ops_runnable

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SEQ_LEN = 1024
BATCH_SIZE = 16
LR = 1e-4
WARMUP_STEPS = 30
EVAL_EVERY = 100  # steps; BPB on a held-out subsample
EVAL_SUBSAMPLE = 64  # docs for periodic eval; final eval uses all docs
MAX_LENGTH = 2048
STRIDE = 1024


def load_split(name: str) -> list[str]:
    with gzip.open(f"data/{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def heldout_bpb(model, tok, docs: list[str]) -> float:
    model.eval()
    scores = [
        score_document(model, tok, d, device="cuda", max_length=MAX_LENGTH, stride=STRIDE)
        for d in docs
    ]
    model.train()
    return corpus_bpb(scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    load_dotenv()
    ensure_torch_ops_runnable()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).cuda()
    model.gradient_checkpointing_disable()
    model.train()

    train_docs = load_split("train")
    heldout_docs = load_split("heldout")
    eval_docs = heldout_docs[:EVAL_SUBSAMPLE]

    print(f"tokenizing {len(train_docs)} train docs ...")
    token_lists = [tok.encode(d, add_special_tokens=False) for d in train_docs]
    packed = pack_token_stream(token_lists, seq_len=SEQ_LEN, eos_id=tok.eos_token_id)
    rng = np.random.default_rng(args.seed)
    packed = packed[rng.permutation(len(packed))]
    n_steps = len(packed) // BATCH_SIZE
    n_tokens = n_steps * BATCH_SIZE * SEQ_LEN
    print(f"{len(packed)} sequences of {SEQ_LEN} -> {n_steps} steps, {n_tokens / 1e6:.1f}M tokens")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1, fused=True)

    def lr_at(step: int) -> float:
        if step < WARMUP_STEPS:
            return LR * (step + 1) / WARMUP_STEPS
        t = (step - WARMUP_STEPS) / max(1, n_steps - WARMUP_STEPS)
        return LR * 0.5 * (1 + math.cos(math.pi * t))

    config = {
        "arm": "A0",
        "model": MODEL_ID,
        "seed": args.seed,
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "warmup_steps": WARMUP_STEPS,
        "n_steps": n_steps,
        "n_train_tokens": n_tokens,
        "optimizer": "AdamW(fused, wd=0.1), cosine to 0",
        "precision": "fp32 params, bf16 autocast",
    }
    import wandb

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "cross-tokenizer-distillation"),
        job_type="train",
        name=f"a0-ce-smollm2-135m-seed{args.seed}",
        config=config,
    )

    bpb0 = heldout_bpb(model, tok, eval_docs)
    run.log({"eval/bpb_subsample": bpb0, "tokens_seen": 0}, step=0)
    print(f"step 0: subsample BPB {bpb0:.4f}")

    t0 = time.time()
    for step in range(n_steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = torch.from_numpy(packed[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=batch, labels=batch)
        out.loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % 10 == 0:
            tokens_seen = (step + 1) * BATCH_SIZE * SEQ_LEN
            run.log(
                {
                    "train/loss": out.loss.item(),
                    "train/lr": lr,
                    "train/grad_norm": gnorm.item(),
                    "train/tokens_per_sec": tokens_seen / (time.time() - t0),
                    "tokens_seen": tokens_seen,
                },
                step=step + 1,
            )
        if (step + 1) % EVAL_EVERY == 0 and step + 1 < n_steps:
            bpb = heldout_bpb(model, tok, eval_docs)
            run.log({"eval/bpb_subsample": bpb}, step=step + 1)
            print(f"step {step + 1}/{n_steps}: loss {out.loss.item():.4f}, subsample BPB {bpb:.4f}")

    print("final full held-out eval ...")
    final_bpb = heldout_bpb(model, tok, heldout_docs)
    run.summary["heldout/bpb"] = final_bpb
    run.summary["train/wall_seconds"] = time.time() - t0

    ckpt_dir = Path(f"checkpoints/a0-seed{args.seed}")
    model.save_pretrained(ckpt_dir)
    tok.save_pretrained(ckpt_dir)

    out_path = Path("outputs") / f"a0_seed{args.seed}.json"
    out_path.parent.mkdir(exist_ok=True)
    result = config | {"heldout_bpb_final": final_bpb, "heldout_bpb_step0_subsample": bpb0}
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    run.finish()
    print(f"A0 seed {args.seed}: final held-out BPB {final_bpb:.4f} (wall {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
