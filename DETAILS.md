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

## Why embedding tables start small

Every version starts its embedding tables small. On ML-1M the item table's std is 0.024 in v1-v3 (the SASRec authors' init) and 0.14 in v4; on ML-20M it is 0.06 in v5-v7 and 0.02 in v8+. PyTorch's default for `nn.Embedding` is N(0, 1). Here is `train_v4.py` with its two tables started there instead (ML-1M, 200 epochs, seed 42, full-catalog evaluation, on a Modal A10; the first row is v4's run from CURRICULUM v4, and the other three ran at commit `45e097d`):

| `train_v4.py` on ML-1M | The two tables start at | Their learning rate | First-epoch loss | Val HR@10 | Test HR@10 |
|------------------------|-------------------------|---------------------|------------------|-----------|------------|
| v4 as written | N(0, 1/d), std 0.14 | 0.001 | 5.36 | 0.3167 | 0.2993 |
| `big` | N(0, 1) | 0.001 | 17.44 | 0.2258 | 0.2175 |
| `big-small-scores` | N(0, 1), divided by sqrt(d) wherever they are read | 0.001 | 5.83 | 0.2361 | 0.2280 |
| `big-fast` | N(0, 1) | 0.007 | 13.39 | 0.3169 | 0.3003 |

N(0, 1) tables cost v4 9 points of validation HR@10 (`big`). Two things change when the tables start larger:

- **The first scores are larger.** The model scores an item by a dot product with its embedding, so the scores start about 7 times larger, and the loss starts at 17 where guessing gives 5.55.
- **The tables are slower to change.** Adam moves a weight by at most about the learning rate per step, whatever the size of the weight or of its gradient (Kingma & Ba 2015). At learning rate 0.001, a table with std 1 needs at least 1,000 steps to move as far as its own spread: 21 of the run's 200 epochs. At std 0.14 it needs 141 steps, and at 0.024 it needs 24.

The other two rows separate them. `big-small-scores` divides the tables by sqrt(d) wherever the model reads them, so the model starts out the way v4 does, with the same first scores and a loss near chance, but its tables are still large next to the optimizer's steps. It ends 8 points below v4. `big-fast` keeps the large first scores and gives the two tables a learning rate sqrt(d) ≈ 7 times higher, so they change as fast for their size as v4's do. It ends where v4 does. What costs is the slow tables, not the large first scores.

v1 shows the same cost on the SASRec paper's protocol: more than 8 points of HR@10 ([CURRICULUM v1](CURRICULUM.md#v1-vanilla-sasrec--bce-loss)).

<details>
<summary>The script that produced the three rows</summary>

```python
# Save as table_size.py in the repo root. It runs train_v4.py with both embedding tables started at N(0, 1),
# PyTorch's default, in one of three ways:
#   uv run python table_size.py big --device cuda                 # nothing else changes
#   uv run python table_size.py big-small-scores --device cuda    # every read of a table is divided by sqrt(d)
#   uv run python table_size.py big-fast --device cuda            # the tables' learning rate is multiplied by sqrt(d)
import sys

import torch.nn as nn
from torch.optim import Adam

import train_v4

ARM = sys.argv.pop(1)
assert ARM in ("big", "big-small-scores", "big-fast"), ARM
sys.argv += ["--checkpoint-dir", f"checkpoints/table-size/{ARM}"]  # its own folder, so it never resumes a run of v4
tables = []
build = train_v4.SASRec.__init__


def build_with_big_tables(self, *args, **kwargs):
    build(self, *args, **kwargs)
    for table in (self.item_embedding_table, self.position_embedding_table):
        nn.init.normal_(table.weight)  # N(0, 1)
        if table.padding_idx is not None:
            table.weight.data[table.padding_idx].zero_()
        if ARM == "big-small-scores":  # the model starts out computing what v4 computes
            table.register_forward_hook(lambda module, args, output: output / output.size(-1) ** 0.5)
        tables.append(table.weight)


def adam_with_fast_tables(params, lr, betas):
    rest = [p for p in params if all(p is not table for table in tables)]
    return Adam([{"params": tables, "lr": lr * tables[0].size(1) ** 0.5}, {"params": rest}], lr=lr, betas=betas)


train_v4.SASRec.__init__ = build_with_big_tables
if ARM == "big-fast":
    train_v4.Adam = adam_with_fast_tables
train_v4.main()
```

</details>

## A stray weight in the v4-v7 init

v4-v7 draw their starting weights with `nn.init.trunc_normal_(weight, std=1/sqrt(d))` and leave the cutoffs at their defaults, -2 and 2. Those are absolute values, 14 std out at dim 50 and 32 at dim 256, so nothing is cut and the weights are a plain normal, with one exception. The function turns a uniform draw into a normal one, and about one float32 draw in 20 million is exactly the lowest value the uniform can take. That draw maps to minus infinity and is clamped to the lower cutoff, so the weight starts at exactly -2.

An ML-20M model has about 10 million weights, so a run has a bit less than an even chance of starting with one such weight. At seed 42, every v5-v7 run in `sweep.sh` does (they share one random stream), usually in the item embedding table. ML-1M models are about 50 times smaller, and v4's run has none.

We found no effect on the results. By the end of training the weight no longer stands out. In the release run of v7 it ends at -2.66, when the std of the item embeddings has grown from 0.06 to 1.1; in the seed-43 run of v7 with v9's recipe it ends at -0.27. And of the three seeds of v7 with v9's recipe, 42 and 43 start with a stray weight and 44 doesn't; their test HR@10 is 0.3713, 0.3726 and 0.3726.

The call stays as it is because the v4-v7 results were trained with it, and changing it would change every starting weight. v8+ use HSTU's init, which doesn't have this case.
