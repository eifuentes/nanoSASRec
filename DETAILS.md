# Extended Details

Reference material that the [README](README.md) links to. You don't need it to follow the curriculum.

## Remote training on Modal

`remote.py` preprocesses the dataset named by `--dataset` in `--cmd` (it stops if there is none) with `data.py`'s default split, or the one its own `--split` names, mounts the local training scripts and the `sasrec/` package, adds `--device cuda`, and keeps downloaded data on a _Modal Volume_. The image has no `.git`, so it passes your local commit to the job, and the log starts with it (`git: <sha>`, ending in `-dirty` if tracked files had uncommitted changes).

Jobs run on an A10 (24 GB), which fits every version up to 16 blocks with 256 negatives. For more, such as 16 blocks with 512 negatives per position, set `REMOTE_GPU_TYPE` to another [Modal GPU](https://modal.com/docs/guide/gpu), e.g. `REMOTE_GPU_TYPE=A100-80GB`.

Before running several ML-20M jobs at once, with `sweep.sh` or by hand, run one job first and let it finish preprocessing. That fills the shared data volume, so the other jobs don't all try to download and extract the same dataset at once. If dataset processing goes wrong, you may need to wipe the _Modal Volume_.

## TF32

v6+ (every script built on the `sasrec/` package) turn on TF32 matrix multiplies on CUDA (`--tf32`, on by default), as HSTU's ML-20M setup does. TF32 keeps float32's range but rounds the inputs of each multiply to 10 mantissa bits. On the A10, its peak throughput is about twice float32's, and results change only in their last digits. `--no-tf32` turns it off. It has no effect on CPU or Apple GPUs. `train_v4.py` (v4 and v5) runs in plain float32.

## Memory of per-position negatives

v9's negatives are drawn fresh at every position: 256 item embeddings per position, the biggest tensor in training. `sasrec/loss.py` looks them up only at positions with a real target, about half of them on ML-20M; HSTU gets the same saving from jagged tensors, which store only the real positions. On an A10 that cuts a v9 training step from 19.1 to 12.7 GiB and an epoch from about 370s to 300s, and lets 512 negatives (8 blocks) and 16 blocks (256 negatives) fit on one A10.

The results don't change: over 10 epochs against the loss that scored every position (same seed), the training loss stays within 0.001 and validation HR@10 within 0.1 point, the GPU's usual run-to-run noise (see below). The v7-v10 results tables in CURRICULUM were trained with it.

## Checkpoints

v4+ scripts save checkpoints so an interrupted run can pick up where it left off, on Modal or anywhere else.

- **Where and when.** Every 5 epochs by default, and after the last epoch, to `checkpoints/<script>-<dataset>-seed<N>-<hash>/`. Pass `--checkpoint-every N` to save every N epochs, or `--checkpoint-every 0` to stop saving them. The hash covers the arguments that change the weights and differ from their defaults, so adding a new flag to a script doesn't rename existing runs. In v6+ it also covers a `data.py --split` other than the default, so a final fit on `--split train` starts fresh instead of resuming the run you validated.
- **Resuming.** After any interruption (a crash, Ctrl-C, a preemption), run the same command again. It restores the model, the optimizer and all random number generators from the latest checkpoint. On Modal, checkpoints live on their own Volume and Modal re-runs the command itself, so a preempted job picks up where it left off.
- **Extending a run.** `--epochs` is not part of the hash, so a finished run can be extended by re-running it with a larger `--epochs`. The learning rate is constant, so the result is the same as a single longer run.
- **Changing code.** The hash covers arguments, not code. After changing a training script, delete its run directory (or pass a new `--checkpoint-dir`) so the run starts fresh. Changing a default is caught for you: a run saved under the old default refuses to resume and says which argument changed.

### When a resumed run matches exactly

A resumed run matches an uninterrupted one exactly on CPU (`tests/test_checkpoint.py`). On GPU, two things can break that:

- **Summation order.** v7+ look up a learned bias for every pair of positions, so millions of entries read the same few hundred rows of each bias table. In the backward pass, CUDA adds their gradients in whatever order its threads finish. Floating-point addition depends on order, so the last bits change from run to run, and over training that grows to the third or fourth decimal of the loss. Pass `--deterministic` to make PyTorch use fixed-order versions of those operations. Then v7+ repeat exactly too, at about 20% more time per epoch (v7 on ML-20M, A10). v4-v6 have no bias tables and repeat exactly without it.
- **GPU model.** Different GPU models can run different kernels, so their results differ in the last bits even with `--deterministic`. Modal's `A10` can be either an A10 or an A10G, so a run preempted on one and resumed on the other won't match exactly.

This drift is noise of the same kind as changing the seed, and no larger. After 3 epochs of v7 on ML-20M it moved NDCG@10 by 0.0004 (0.1527 vs 0.1531) and left HR@10 unchanged, inside the seed-to-seed std of about 0.0008 ([Reading the Metrics](CURRICULUM.md#reading-the-metrics)). It doesn't change any conclusion in this repo.
