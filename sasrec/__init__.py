"""
sasrec - the code that train_v6.py and later versions share

v1-v4 are single files, so each lesson can be read top to bottom. From v6 on, the parts that
stay the same from version to version live here, and each train_vN.py shows only what it adds:

    model/       SASRec (v6, v7) and HSTU (v8+), plus the relative attention bias (v7+)
    dataset.py   loading the train/valid/test split and sampling training batches
    loss.py      sampled softmax loss, with per-user or per-position negatives
    evaluate.py  full-catalog HR@K and NDCG@K, and a top-10 demo for one user
    checkpoint.py  saving and resuming runs

This file holds the run setup every script calls first: checking the flags, seeding and TF32.
"""

import os
import random
from argparse import ArgumentParser, Namespace

import numpy as np
import torch


def check_args(parser: ArgumentParser, args: Namespace):
    """Stop with a message that names the flag when one is outside its range (parser.error prints it and exits).

    Without these checks such a flag fails later with an unrelated error (a division by zero, a
    tensor shape that doesn't fit), or trains nothing and prints a loss of 0.
    """
    minimums = {
        "batch_size": 1,
        "max_len": 2,  # one item to read and one to predict
        "dim": 1,
        "heads": 1,
        "num_negatives": 1,  # the loss ranks each target against its negatives; with none it is 0 from the start
        "topk": 1,
        "eval_every": 1,
    }
    for name, minimum in minimums.items():
        if getattr(args, name) < minimum:
            parser.error(f"--{name.replace('_', '-')} must be {minimum} or more, got {getattr(args, name)}")
    # each attention head gets dim / heads of the embedding's dimensions
    if args.dim % args.heads:
        parser.error(f"--dim must be divisible by --heads, got --dim {args.dim} and --heads {args.heads}")


def set_seed(seed: int, deterministic: bool = False):
    """Seed Python, NumPy, and Torch RNGs for reproducible training runs.

    This controls random user sampling, per-user negatives (NumPy's global RNG),
    per-position negatives and model initialization (torch), and CUDA RNGs when available.

    Seeding alone makes CPU runs exact. On CUDA, a few operations sum their
    results in whatever order the GPU threads finish, so the last bits can
    change from run to run. In nanoSASRec that's the backward pass of the
    relative bias lookups (v7+): millions of positions read the same few hundred rows,
    and their gradients are added up in a different order each time.
    `deterministic=True` makes PyTorch switch those operations to slower,
    fixed-order versions.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # cuBLAS needs this to give deterministic matrix multiplies. It must be set
        # before the first CUDA matrix multiply, so set it here, before training starts.
        # https://docs.pytorch.org/docs/stable/notes/randomness.html
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)


def set_tf32(enabled: bool):
    """Let CUDA matrix multiplies and convolutions use TF32 on Ampere and newer GPUs (the A10 is one).

    TF32 keeps float32's range but rounds the inputs of each multiply to 10 mantissa bits. On the
    A10 its peak throughput is about twice float32's, and results change only in their last digits.
    HSTU's ML-20M setup (Zhai et al. 2024) turns it on; nanoSASRec's v6+ scripts do too, so
    they compare like for like (DETAILS.md). No effect on CPU or Apple GPUs.
    """
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def get_git_sha() -> str:
    """The current commit's short SHA, printed at the start of a run so results can be traced to code.

    It ends in "-dirty" when tracked files have uncommitted changes, since the commit alone then
    doesn't say what ran. Modal's containers have no .git, so remote.py passes the launching
    machine's SHA in NANOSASREC_GIT_SHA.
    """
    if os.environ.get("NANOSASREC_GIT_SHA"):
        return os.environ["NANOSASREC_GIT_SHA"]
    try:
        import subprocess

        # run git in this file's folder, so the commit is this repository's wherever the script is launched from
        here = os.path.dirname(os.path.abspath(__file__))
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=here
        )
        if sha.returncode != 0:
            return "unknown"
        # exit code 1 means tracked files differ from HEAD (new, untracked files don't count)
        diff = subprocess.run(["git", "diff", "--quiet", "HEAD"], capture_output=True, timeout=5, cwd=here)
        dirty = diff.returncode == 1
        return sha.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"
