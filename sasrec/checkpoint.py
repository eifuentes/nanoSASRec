"""checkpoint.py - save and resume v6+ training runs (train_v4.py has its own copy).

Each run keeps its checkpoints in its own directory, named from the training
arguments that change what the run computes and differ from their defaults, so
adding a new flag doesn't rename existing runs. Re-running the same command
finds that directory and continues from the latest checkpoint. That works
after anything that kills the process: a crash, Ctrl-C, an out-of-memory kill,
or a cloud preemption. Modal re-runs the command for you after a preemption;
anywhere else, re-run it yourself. Only the epochs since the last checkpoint
are lost.

A checkpoint holds the model, the optimizer, and the state of every random
number generator training draws from (Python for user sampling, NumPy for
per-user negatives, torch for init, dropout and per-position negatives). Restoring all of them makes a
resumed run pick up exactly where it stopped. On CPU it then produces the same weights as a run that was
never interrupted; on a GPU the last bits can differ (DETAILS.md, "When a resumed run matches exactly").

A run's name doesn't change when the code does, so two checks stop a run from continuing a
checkpoint that older code wrote under the same name: the saved arguments must match the current
ones, and the model must be at the weights_version the checkpoint was saved under. A
weights_version is the name of a release, e.g. "1.0.0": the one in which that model's weights
last changed meaning. It moves only when they do, so a release that leaves a model alone leaves
its checkpoints good.

A run's name doesn't say what its data was either, only the dataset's name. So a checkpoint also
records its data (data_id()), and a run never continues, and compare.py never scores, a checkpoint
trained on other data than the data on disk.
"""

import glob
import hashlib
import json
import os
import random
from argparse import ArgumentParser, Namespace
from typing import Optional

import numpy as np
import torch

from sasrec import get_git_sha

# Arguments that don't change the weights a run produces, so they are left out of
# the run name. Leaving out --epochs means a finished run can be extended by
# re-running it with a larger --epochs (the learning rate is constant). --data-dir says
# where the data is, not what it is: each checkpoint records what it is (data_id()).
ARGS_EXCLUDED_FROM_RUN_HASH = (
    "data_dir",
    "device",
    "epochs",
    "eval_every",
    "topk",
    "checkpoint_dir",
    "checkpoint_every",
    # same math, only a fixed summation order on GPU
    "deterministic",
)


def _run_config(parser: ArgumentParser, args: Namespace) -> dict:
    """The arguments that change the weights and differ from their defaults."""
    return {k: v for k, v in vars(args).items() if k not in ARGS_EXCLUDED_FROM_RUN_HASH and v != parser.get_default(k)}


def run_dir(checkpoint_dir: str, parser: ArgumentParser, args: Namespace, split: str = "train-valid-test") -> str:
    """Directory for this run's checkpoints, e.g. checkpoints/train_v7-ml-20m-seed42-3f9a1c2e.

    `split` is the data.py --split the run trains on. Another split trains on different items, so
    it gets its own directory instead of resuming the default split's checkpoints.
    """
    config = _run_config(parser, args)
    if split != "train-valid-test":
        config["split"] = split
    # Keep the first 8 hex characters (32 bits) of the hash: short enough to read in a path,
    # and long enough that two different configurations practically never share one.
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    name = os.path.splitext(os.path.basename(parser.prog))[0]
    return os.path.join(checkpoint_dir, f"{name}-{args.dataset}-seed{args.seed}-{digest}")


def data_id(data_dir: str, dataset: str, split: str) -> dict:
    """What a checkpoint records about its data: the split's name and a fingerprint of split.json.

    The fingerprint is the first 16 hex characters of the file's SHA-256. data.py writes the same
    bytes every time it runs on the same ratings with the same flags, so the fingerprint changes
    exactly when the data does: another --split, a subsample, ties in another order, other data
    under the same dataset name. `split` is the name load_data() returned.
    """
    with open(f"{data_dir}/{dataset}/split.json", "rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()[:16]
    return {"split": split, "fingerprint": fingerprint}


def _rng_state() -> dict:
    """Snapshot every random number generator training draws from."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
    }


def _set_rng_state(state: dict):
    """Restore a snapshot from _rng_state(), so the next draws match an uninterrupted run."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if state["mps"] is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def save(
    directory: str, epoch: int, model: torch.nn.Module, optimizer: torch.optim.Optimizer, args: Namespace, data: dict
):
    """Save the state after `epoch` completed epochs as epoch_XXXX.pt. `data` is data_id() of the training data."""
    os.makedirs(directory, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "weights_version": model.weights_version,  # checked by resume() and compare.py
        "data": data,  # checked by resume() and compare.py
        "git_sha": get_git_sha(),  # the commit that saved this file. Nothing checks it: it is here to be read
        "optimizer": optimizer.state_dict(),
        "rng": _rng_state(),
        "args": vars(args),  # resume() checks these against the current arguments
    }
    path = os.path.join(directory, f"epoch_{epoch:04d}.pt")
    # Write to a temporary file, then rename. A crash or preemption mid-write leaves
    # only a .tmp file, which resume() ignores, never a truncated checkpoint.
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def resume(
    directory: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: Optional[Namespace] = None,
    data: Optional[dict] = None,
) -> int:
    """Restore the latest checkpoint in `directory`, if any. Returns the number of completed epochs.

    With `args`, first check that the checkpoint was written with the same arguments. The
    run name leaves out arguments at their defaults, so a run written before a default
    changed has the same name as a new run with the new default; this stops it resuming.
    A checkpoint saved under another weights_version is refused too (check_weights_version).

    With `data` (data_id() of the data that was loaded), also refuse a checkpoint trained on other
    data (check_data).
    """
    paths = sorted(glob.glob(os.path.join(directory, "epoch_*.pt")), reverse=True)
    if args is not None:
        # A longer run of the same command may have saved later epochs here. A run asked for
        # fewer epochs must not load them, or it would report their metrics as its own.
        paths = [p for p in paths if _epoch_of(p) <= args.epochs]
    for path in paths:
        try:
            # weights_only=False because the RNG states include NumPy arrays and tuples.
            # These are files this code wrote, not untrusted downloads.
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # e.g. a file cut short by a crash outside the rename window
            print(f"WARNING: skipping unreadable checkpoint {path}: {e}")
            continue
        if args is not None:
            _check_same_args(path, state["args"], vars(args))
        check_weights_version(path, state, model)
        if data is not None:
            check_data(path, state, data)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])  # moves optimizer state to the parameters' device
        _set_rng_state(state["rng"])
        print(f"Resumed from {path} ({state['epoch']} epochs completed)")
        return state["epoch"]
    print(f"No checkpoint in {directory}, starting from scratch")
    return 0


def _epoch_of(path: str) -> int:
    """The number of completed epochs in a checkpoint's file name, e.g. 50 for epoch_0050.pt."""
    return int(os.path.basename(path)[len("epoch_") : -len(".pt")])


def check_weights_version(path: str, state: dict, model: torch.nn.Module):
    """Raise if the checkpoint `state`, read from `path`, was saved under another weights_version than the model's.

    A model's weights_version names the release in which a code change last made saved weights
    compute something else, or start from another init (sasrec/model/sasrec.py). Neither the run
    name nor the saved arguments change with the code, so without this check a checkpoint from
    before that release would be resumed, or scored by compare.py, without error. Checkpoints
    record a version since 1.0.0, so one without is older and refused too.
    """
    saved = state.get("weights_version", "none (before 1.0.0)")
    current = model.weights_version
    if saved != current:
        raise ValueError(
            f"{path} was saved under weights version {saved}, and this model's weights last changed in "
            f"{current}, so its weights compute something else here. Delete its run directory or pass a new "
            "--checkpoint-dir to start fresh, or check out the code that trained it."
        )


def check_data(path: str, state: dict, data: dict):
    """Raise if the checkpoint `state`, read from `path`, was trained on other data than `data` (data_id()).

    Neither the run name nor the saved arguments say what the data was. Without this check, the same
    command on another copy of a dataset would resume the first copy's checkpoints, train nothing
    more, and print test metrics for a model that never saw this data. compare.py would score a
    final fit (data.py --split train) on test items it was trained on.

    Checkpoints record their data since 1.0.1. One without is from 1.0.0 and is accepted, with a note.
    """
    saved = state.get("data")
    if saved is None:
        print(
            f"NOTE: {path} doesn't record its data (saved before 1.0.1), so nothing checks it was trained on this data"
        )
        return
    if saved != data:
        raise ValueError(
            f"{path} was trained on other data (split {saved['split']}, fingerprint {saved['fingerprint']}) than "
            f"the data loaded here (split {data['split']}, fingerprint {data['fingerprint']}). Pass a new "
            "--checkpoint-dir to train on this data, or put back the data the run was trained on "
            f"(data.py --split {saved['split']} on the same ratings)."
        )


def _check_same_args(path: str, saved: dict, current: dict):
    """Raise if `path` was saved with arguments that change the weights and differ from the current ones.

    That covers an argument whose value changed and one the script no longer has: a checkpoint
    from an older version of the code may have trained a different model under the same run name.
    """
    changed = {
        k: (saved[k], current[k])
        for k in saved.keys() & current.keys()
        if k not in ARGS_EXCLUDED_FROM_RUN_HASH and saved[k] != current[k]
    }
    removed = sorted(k for k in saved.keys() - current.keys() if k not in ARGS_EXCLUDED_FROM_RUN_HASH)
    if changed or removed:
        details = [f"{k}: {old!r} -> {new!r}" for k, (old, new) in sorted(changed.items())]
        details += [f"{k}: {saved[k]!r} -> no longer an argument" for k in removed]
        raise ValueError(
            f"{path} was saved with different arguments ({', '.join(details)}), probably because a "
            "default changed or the code is newer than the checkpoint. Delete its run directory or "
            "pass a new --checkpoint-dir to start fresh."
        )
