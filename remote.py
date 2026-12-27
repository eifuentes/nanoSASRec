"""
remote.py - Modal GPU training wrapper for nanoSASRec

Runs any train_v*.py script on a remote GPU via Modal.
Automatically mounts all root-level .py files and the sasrec/ package.
Dataset zip is downloaded once and persisted in a Modal Volume.
v4+ scripts write checkpoints to a second Volume, so a preempted run resumes instead of starting over.

Usage:
    uv run modal run --detach remote.py --cmd "python -u train_v1.py --dataset ml-1m --epochs 200 --eval-every 20"

Runs use an A10 (24 GB), which fits every version up to 16 blocks with 256 negatives. Set REMOTE_GPU_TYPE
to pick another GPU for bigger runs, e.g. 16 blocks with 512 negatives per position:
    REMOTE_GPU_TYPE=A100-80GB uv run modal run --detach remote.py --cmd "python -u train_v9.py --dataset ml-20m --blocks 16 --num-negatives 512"

data.py runs first, with its default split (train-valid-test). --split picks another, e.g. a final
fit on every item before deploying:
    uv run modal run --detach remote.py --split train --cmd "python -u train_v9.py --dataset ml-20m"

Logs are viewable in the Modal dashboard after detaching.
"""

import glob
import os

import modal

app = modal.App("nanoSASRec")

image = modal.Image.debian_slim(python_version="3.12").uv_sync().add_local_python_source("sasrec")

# Mount all root-level .py files (data.py, train_v*.py, etc.)
for f in sorted(glob.glob("*.py")):
    image = image.add_local_file(f, f"/app/{f}")

data_volume = modal.Volume.from_name("nanoSASRec-data", create_if_missing=True)
# v4+ training scripts write resumable checkpoints to /app/checkpoints (their default --checkpoint-dir).
# Modal commits Volume writes in the background every few seconds, so when it preempts a container and
# restarts it with the same command, the new container finds the run's checkpoints and resumes.
# version=2 is Volumes v2, which allows many containers to write at once (v1 recommends at most five),
# so a whole sweep can checkpoint to one Volume. https://modal.com/docs/guide/volumes#volumes-v2-overview
# https://modal.com/docs/guide/volumes#background-commits  https://modal.com/docs/guide/preemption
checkpoint_volume = modal.Volume.from_name("nanoSASRec-checkpoints", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu=os.environ.get("REMOTE_GPU_TYPE", "A10"),
    timeout=86400,  # 24 hours
    volumes={"/app/data": data_volume, "/app/checkpoints": checkpoint_volume},
)
def train(cmd: str, split: str = "train-valid-test", git_sha: str = "unknown"):
    """Preprocess the dataset named in cmd onto the data volume with data.py --split, then run cmd in /app.

    git_sha is the launching machine's commit: the image has no .git, so v4+ training scripts read it
    from NANOSASREC_GIT_SHA (get_git_sha in train_v4.py and in sasrec/) and print it at the top of the log.
    """
    import re
    import subprocess

    # The dataset to preprocess comes from the training command, so it must name one
    # (v1-v4 default to ml-1m and v6+ to ml-20m, so there is no safe guess)
    dataset_match = re.search(r"--dataset[=\s]+(\S+)", cmd)
    if not dataset_match:
        raise SystemExit("remote.py needs --dataset in --cmd, e.g. --dataset ml-20m")
    dataset = dataset_match.group(1)

    subprocess.run(f"python -u data.py --dataset {dataset} --split {split}", shell=True, cwd="/app", check=True)
    # Commit the downloaded and processed data right away, not only when training finishes.
    # Jobs launched after this point find the dataset on the volume and skip the download.
    data_volume.commit()
    subprocess.run(cmd, shell=True, cwd="/app", check=True, env={**os.environ, "NANOSASREC_GIT_SHA": git_sha})
    data_volume.commit()
    checkpoint_volume.commit()


@app.local_entrypoint()
def main(cmd: str, split: str = "train-valid-test"):
    """Add --device cuda to cmd and start train() on Modal; with --detach it keeps running after you disconnect."""
    import re

    from sasrec import get_git_sha

    # checked here too, so a missing --dataset stops before a GPU is requested (train() needs its value)
    if not re.search(r"--dataset[=\s]+\S+", cmd):
        raise SystemExit("remote.py needs --dataset in --cmd, e.g. --dataset ml-20m")
    cmd += " --device cuda"
    git_sha = get_git_sha()  # this machine's commit; uncommitted changes show as "-dirty"
    print(f"Running: {cmd} (data.py --split {split}, git: {git_sha})")
    train.spawn(cmd, split, git_sha)
