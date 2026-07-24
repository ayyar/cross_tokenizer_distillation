"""Sanity-check the environment: CUDA, Hugging Face auth, W&B auth.

Usage: uv run scripts/verify_setup.py
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def check_cuda() -> bool:
    import torch

    ok = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if ok else "none"
    print(f"[{'OK' if ok else 'FAIL'}] torch {torch.__version__} | CUDA available: {ok} | device: {name}")
    return ok


def check_hf() -> bool:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    try:
        user = HfApi(token=token).whoami()
        print(f"[OK] Hugging Face authenticated as: {user['name']}")
        return True
    except Exception as e:
        print(f"[FAIL] Hugging Face auth failed: {e}")
        print("       Set HF_TOKEN in .env (get one at https://huggingface.co/settings/tokens)")
        return False


def check_wandb() -> bool:
    import wandb

    key = os.environ.get("WANDB_API_KEY")
    if not key:
        print("[FAIL] WANDB_API_KEY not set in .env")
        return False
    try:
        api = wandb.Api(api_key=key)
        print(f"[OK] W&B authenticated as: {api.viewer.entity}")
        return True
    except Exception as e:
        print(f"[FAIL] W&B auth failed: {e}")
        print("       Set WANDB_API_KEY in .env (get one at https://wandb.ai/authorize)")
        return False


if __name__ == "__main__":
    results = [check_cuda(), check_hf(), check_wandb()]
    sys.exit(0 if all(results) else 1)
