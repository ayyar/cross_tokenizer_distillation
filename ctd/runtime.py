"""Runtime environment fixes applied before any model forward pass.

torch 2.13 ships triton-backed "native op" overrides that JIT-compile at
first use and hard-fail on machines with no C compiler (triton needs one to
build its CUDA utils). This box has no gcc, so GPU scripts call
`ensure_torch_ops_runnable()` once at startup: if no C compiler is found,
triton-DSL overrides are deregistered and torch falls back to its standard
CUDA kernels (slightly slower, numerically standard).
"""

from __future__ import annotations

import os
import shutil


def sanitize_env() -> None:
    """Drop empty-string path overrides that .env templates leave behind.

    An empty `HF_HOME=` line makes huggingface_hub resolve its cache relative
    to the CWD, silently dumping hub/datasets/xet directories into the repo.
    Empty means "use the default", so enforce that.
    """
    for var in ("HF_HOME", "HF_HUB_CACHE", "WANDB_ENTITY"):
        if os.environ.get(var) == "":
            del os.environ[var]


def has_c_compiler() -> bool:
    return any(shutil.which(c) for c in ("cc", "gcc", "clang"))


def ensure_torch_ops_runnable(verbose: bool = True) -> bool:
    """Returns True if triton overrides were disabled. Also sanitizes env."""
    sanitize_env()
    if has_c_compiler():
        return False
    from torch._native import registry

    registry.deregister_op_overrides(disable_dsl_names=["triton"])
    if verbose:
        print("[ctd.runtime] no C compiler found: disabled torch triton native-op overrides")
    return True
