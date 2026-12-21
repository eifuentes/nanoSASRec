# Extended Details

Running at scale, and side studies that the [README](README.md), [BENCHMARKS](BENCHMARKS.md) and [CURRICULUM](CURRICULUM.md) link to. You don't need it to follow the curriculum. Commits cited here that aren't on main belong to the pull requests that became v0.4.0 and v0.5.0; the top of [CURRICULUM](CURRICULUM.md) says how to fetch them.

## Remote training on Modal

For longer ML-20M runs, `remote.py` launches any `train_v*.py` script on [Modal](https://modal.com/). Create a Modal account and authenticate locally first:

```bash
uv sync --group cloud
uv run modal run --detach remote.py --cmd "python -u train_v9.py --dataset ml-20m"
REMOTE_GPU_TYPE=A100-80GB uv run modal run --detach remote.py --cmd "python -u train_v9.py --dataset ml-20m --blocks 16 --num-negatives 512"
```

`--cmd` must pass `--dataset`. `bash sweep.sh` launches the runs behind the README's results table and CURRICULUM's results tables this way (`--dry-run` lists them); the older ablations, v1-v3 and the appendix aren't in it. Any GPU machine where `uv sync` runs works too, such as [Lambda](https://lambda.ai/instances) or [Lightning AI](https://lightning.ai/) (this project is not sponsored).

`remote.py` preprocesses the dataset named by `--dataset` in `--cmd` (and stops if there is none), using `data.py`'s default split or the one its own `--split` names. It mounts the local training scripts and the `sasrec/` package, adds `--device cuda`, and keeps downloaded data on a _Modal Volume_. The image has no `.git`, so it passes your local commit to the job, and v4+ logs start with it (`git: <sha>`, ending in `-dirty` if tracked files had uncommitted changes).

Jobs run on an A10 (24 GB), which fits every version up to 16 blocks with 256 negatives. For more, such as 16 blocks with 512 negatives per position, set `REMOTE_GPU_TYPE` to another [Modal GPU](https://modal.com/docs/guide/gpu), e.g. `REMOTE_GPU_TYPE=A100-80GB`.

Before launching several ML-20M jobs at once (with `sweep.sh` or by hand), run one first and let it finish preprocessing. That fills the shared data volume, so the others don't all download and extract the dataset at the same time. If preprocessing goes wrong, you may need to wipe the _Modal Volume_.

## TF32

v6+ (every script built on the `sasrec/` package) use TF32 matrix multiplies on CUDA, as HSTU's ML-20M setup does. `--tf32` is on by default and `--no-tf32` turns it off. TF32 keeps float32's range but rounds each multiply's inputs to 10 mantissa bits. On the A10 its peak throughput is about twice float32's, and results change only in the last digits. It does nothing on CPU or Apple GPUs. `train_v4.py` (v4 and v5) runs in plain float32.

## Memory of per-position negatives

v9 draws fresh negatives at every position: 256 item embeddings per position, the biggest tensor in training. `sasrec/loss.py` looks them up only at positions with a real target, about half of them on ML-20M. (HSTU gets the same saving from jagged tensors, which store only the real positions.) On an A10 this cuts a v9 training step from 19.1 to 12.7 GiB and an epoch from about 370s to 300s, and lets 512 negatives (8 blocks) and 16 blocks (256 negatives) fit on one A10.

The results don't change. Over 10 epochs with the same seed, against a loss that scores every position, the training loss stays within 0.001 and validation HR@10 within 0.1 point: the GPU's usual run-to-run noise (see below). The release runs that draw negatives per position (v9, v10 and v7 + v9's recipe) were trained this way.

## Checkpoints

v4+ scripts save checkpoints so an interrupted run can pick up where it left off, on Modal or anywhere else.

- **Where and when.** Every 5 epochs by default, and after the last epoch, to `checkpoints/<script>-<dataset>-seed<N>-<hash>/`. `--checkpoint-every N` saves every N epochs, and `--checkpoint-every 0` turns saving off. The hash covers only the arguments that change the weights and differ from their defaults, so adding a new flag to a script doesn't rename existing runs. In v6+ it also covers a `data.py --split` other than the default, so a final fit on `--split train` starts fresh instead of resuming the run you validated.
- **Resuming.** After any interruption (a crash, Ctrl-C, a preemption), run the same command again. It restores the model, the optimizer and all random number generators from the latest checkpoint. On Modal, checkpoints live on their own Volume and Modal re-runs the command itself, so a preempted job resumes on its own.
- **Extending a run.** `--epochs` is not part of the hash, so you can extend a finished run by re-running it with a larger `--epochs`. The learning rate is constant, so this matches one longer run.
- **Changing code.** The hash covers arguments, not code. After changing a training script, delete its run directory (or pass a new `--checkpoint-dir`) so the run starts fresh. Changing a default is caught for you: a run saved under the old default refuses to resume and says which argument changed. So is a change to what a model computes from the same weights. Each model has a `weights_version`, the release in which that last happened (`"1.0.0"` for SASRec, v4-v7; `"0.5.0"` for HSTU, v8+), and each checkpoint records the one it was saved under. A checkpoint saved under another refuses to resume, and `compare.py` refuses to score it. A release that leaves a model alone leaves its checkpoints good, which is why HSTU's 0.5.0 runs still load. Each checkpoint also records the commit that saved it (`git_sha`), which nothing checks.

### When a resumed run matches exactly

A resumed run matches an uninterrupted one exactly on CPU (`tests/test_checkpoint.py`). On GPU, two things can break that:

- **Summation order.** v7+ look up a learned bias for every pair of positions, so millions of entries read the same few hundred rows of each bias table. In the backward pass, CUDA sums their gradients in whatever order its threads finish. Floating-point addition depends on order, so the last bits change from run to run, and over training that grows to the third or fourth decimal of the loss. `--deterministic` makes PyTorch use fixed-order versions of those operations, so v7+ repeat exactly too, at about 20% more time per epoch (v7 on ML-20M, A10). v4-v6 have no bias tables and repeat exactly without it.
- **GPU model.** Different GPU models can run different kernels, so their results differ in the last bits even with `--deterministic`. Modal's `A10` can be either an A10 or an A10G, so a run preempted on one and resumed on the other won't match exactly.

This drift is the same kind of noise as changing the seed, and no larger. After 3 epochs of v7 on ML-20M it moved NDCG@10 by 0.0004 (0.1527 vs 0.1531) and left HR@10 unchanged, inside the seed-to-seed std of about 0.0008 ([Reading the Metrics](CURRICULUM.md#reading-the-metrics)). It doesn't change any conclusion in this repo.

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
- **The tables are slower to change.** Adam moves a weight by at most about the learning rate per step, however large the weight or its gradient (Kingma & Ba 2015). At learning rate 0.001, a table with std 1 needs at least 1,000 steps to move as far as its own spread: 21 of the run's 200 epochs. At std 0.14 it needs 141 steps, and at 0.024 it needs 24.

The other two rows pull these apart. `big-small-scores` divides the tables by sqrt(d) wherever the model reads them, so it starts out like v4, with the same first scores and a loss near chance, but its tables are still large next to the optimizer's steps. It ends 8 points below v4. `big-fast` keeps the large first scores but gives the two tables a learning rate sqrt(d) ≈ 7 times higher, so they change as fast for their size as v4's do. It ends where v4 does. The cost comes from the slow tables, not the large first scores.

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

## v7 with the SASRec authors' init

v1-v3 start the way the SASRec authors' code does. v4-v7 draw every weight from one normal with std 1/sqrt(d) and don't scale the item embeddings ([CURRICULUM, Differences](CURRICULUM.md#differences)). The attention and feed-forward weights get the same std either way, so what differs is the embedding tables. On ML-1M the two score the same ([CURRICULUM v4](CURRICULUM.md#v4-implementation-refinements)). Here is v7 on ML-20M started each way (8 blocks, 100 epochs, seed 42, one run each on a Modal A10; the first row is the release run at commit `b910df8`, and the second ran at `da1f647`):

| v7 on ML-20M | Item table starts at | Items go in at | Position table starts at | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 |
|--------------|----------------------|----------------|--------------------------|-----------|-------------|------------|--------------|
| v7 as written | std 0.0625 | 0.0625 | 0.0625 | 0.3996 | 0.2373 | 0.3656 | 0.2202 |
| The authors' init | std 0.0086 | 0.138 (× sqrt(d)) | 0.066 | 0.3945 | 0.2347 | 0.3603 | 0.2169 |

The authors' init ends 0.5 points of HR@10 behind on both validation and test. That is beyond the noise between two single runs (about 0.3 points, [Reading the Metrics](CURRICULUM.md#reading-the-metrics)), though it is one seed of each. On validation the two were level at epochs 10 and 20 (0.3593 against 0.3606 at epoch 20), and the authors' init was 0.4 to 0.6 points behind at every check from epoch 30 on.

The second row starts v7 the way v1-v3 start: both embedding tables and every linear weight are drawn Glorot uniform, and the item embeddings are multiplied by sqrt(d) going in. The relative bias tables, which v1-v3 lack, start as in v7. So two things differ: the item table, which the scores read, starts 7 times smaller, and the items go in at twice the size of the positions, where v7 has them equal. We haven't tested which of the two matters.

Half a point matters when v7 is compared with HSTU. v8, HSTU's layer with v7's loss, scores 0.3913 on validation and 0.3582 on test. That is 0.8 and 0.7 points behind v7 as written, and 0.3 and 0.2 behind v7 with the authors' init, at the edge of the noise on validation and inside it on test.

Under v9's recipe (`--negatives position --temperature 0.05 --l2-norm`), where SASRec's block leads HSTU's by 0.45 points over three seeds, the gap between the two inits goes away. Here is the same script with those three flags, one run at commit `06cf12e`, against the release runs at `b910df8` (8 blocks, 100 epochs):

| v7 + v9's recipe on ML-20M | Val HR@10 | Test HR@10 | Test NDCG@10 |
|----------------------------|-----------|------------|--------------|
| v7 as written, seed 42 | 0.4080 | 0.3713 | 0.2259 |
| v7 as written, mean of seeds 42-44 | 0.4086 | 0.3722 | 0.2273 |
| The authors' init, seed 42 | 0.4087 | 0.3728 | 0.2274 |
| v9 (HSTU), mean of seeds 42-44 | 0.4043 | 0.3676 | 0.2244 |

The authors' init lands within 0.15 points of v7 as written on every metric, a tie, and next to the mean of its three seeds. It is 0.5 points of test HR@10 and 0.3 of NDCG@10 ahead of v9's mean, beyond the noise for one run against a mean of three (about 0.26 points of HR@10). So under the recipe, the lead of SASRec's block over HSTU's doesn't come from v4-v7's init. On validation the authors' init was ahead early (0.35 points at epoch 10, 0.18 at epoch 50) and within 0.1 from epoch 60 on. We haven't tested why the recipe removes the gap.

v4-v7's init isn't better everywhere: on HSTU's layer it is 0.9 points behind HSTU's own init ([CURRICULUM v8](CURRICULUM.md#v8-hstu)).

<details>
<summary>The script that produced the second row</summary>

```python
# Save as authors_init.py in the repo root. It runs train_v7.py with the SASRec authors' init in place of v4-v7's:
#   uv run python authors_init.py --dataset ml-20m --device cuda
import sys

import torch.nn as nn

import train_v7
from sasrec.model import SASRec

sys.argv += ["--checkpoint-dir", "checkpoints/authors-init"]  # its own folder, so it never resumes a run of v7
build, forward = SASRec.__init__, SASRec.forward


def build_with_authors_init(self, *args, **kwargs):
    build(self, *args, **kwargs)
    # Glorot uniform on both embedding tables and every linear layer, as in v1-v3 (the biases already start at
    # zero). The relative bias tables, which v1-v3 don't have, keep v7's init.
    tables = [self.item_embedding_table] + ([self.position_embedding_table] if self.abs_pos_emb else [])
    for module in self.modules():
        if isinstance(module, nn.Linear) or any(module is table for table in tables):
            nn.init.xavier_uniform_(module.weight)
    self.item_embedding_table.weight.data[0].zero_()  # the padding row stays zero


def forward_with_scaled_items(self, x, timestamps=None):
    # item embeddings are multiplied by sqrt(d) going in. The loss and the evaluation read the table unscaled.
    scale = self.item_embedding_table.register_forward_hook(
        lambda module, args, output: output * output.size(-1) ** 0.5
    )
    try:
        return forward(self, x, timestamps)
    finally:
        scale.remove()


SASRec.__init__ = build_with_authors_init
SASRec.forward = forward_with_scaled_items
train_v7.main()
```

</details>

## A stray weight in the v4-v7 init

v4-v7 draw their starting weights with `nn.init.trunc_normal_(weight, std=1/sqrt(d))` and leave the cutoffs at their defaults, -2 and 2. Those are absolute values, 14 std out at dim 50 and 32 at dim 256, so nothing is cut and the weights are a plain normal, with one exception. The function turns a uniform draw into a normal one, and about one float32 draw in 20 million is exactly the lowest value the uniform can take. That draw maps to minus infinity and is clamped to the lower cutoff, so the weight starts at exactly -2.

An ML-20M model has about 10 million weights, so a run has a bit less than an even chance of starting with one such weight. At seed 42, every v5-v7 run in `sweep.sh` does (they share one random stream), usually in the item embedding table. ML-1M models are about 50 times smaller, and v4's run has none.

We found no effect on the results. By the end of training the weight no longer stands out: in the release run of v7 it ends at -2.66, by which time the item embeddings' std has grown from 0.06 to 1.1, and in the seed-43 run of v7 with v9's recipe it ends at -0.27. Of the three seeds of v7 with v9's recipe, 42 and 43 start with a stray weight and 44 doesn't; their test HR@10 is 0.3713, 0.3726 and 0.3726.

The call stays as it is in 0.5.0 because the v4-v7 results were trained with it, and changing it would change every starting weight; 1.0 replaces this init ([CURRICULUM](CURRICULUM.md#differences)). v8+ use HSTU's init, which doesn't have this case.

## Biases and the output projection in attention

The attention in v1-v7 has four linear layers (the query, key and value projections and an output projection), and none has a bias. The two feed-forward layers do. The rule in v1-v7 is that a linear layer has a bias where the papers' equations write one. Most code, the SASRec authors' own included, does otherwise:

| | Bias on Q, K and V | Output projection | Bias in the feed-forward layers |
|---|--------------------|-------------------|---------------------------------|
| SASRec paper (Eq. 3 and 4), one head | no | none | yes |
| Transformer paper (Vaswani et al. 2017) | no | yes, without a bias | yes |
| The authors' code, and gSASRec's | yes | none | yes |
| PyTorch's `nn.MultiheadAttention`, used by the common PyTorch port, RecTools and eSASRec | yes | yes, with a bias | not part of it |
| v1-v7 | no | yes, without a bias | yes |

- **The biases in code are defaults.** TensorFlow's dense layer, PyTorch's `nn.Linear` and `nn.MultiheadAttention` all add a bias unless told not to. Neither the SASRec paper nor the Transformer paper writes one on these projections.
- **They have little to do here.** A bias on the keys changes nothing: it adds the same amount to every score a query compares, and softmax ignores that. A bias on the values or on the output projection adds one fixed vector to every position's output (softmax weights sum to 1), which the feed-forward's last bias already does. Only a bias on the queries gives the model something new: a score for each key that doesn't depend on which position is asking.
- **The output projection is the Transformer's.** With one head, as in v1-v4, it adds nothing the value projection couldn't do alone, since two matrices applied in a row are one matrix. With several heads (v5+), each head works in its own slice of the vector, and the output projection lets every head write to all of it.

Does any of this move the results? Here is `train_v1.py` on ML-1M with each layout (200 epochs, seed 42, on a MacBook GPU with `--device mps`, commit `da1f647`):

| Attention layout | Bias on Q, K and V | Output projection | Test HR@10 | Test NDCG@10 | Full-catalog val HR@10 | Full-catalog test HR@10 |
|------------------|--------------------|-------------------|------------|--------------|------------------------|-------------------------|
| `as-written`: v1 | no | yes | 0.8220 | 0.5926 | 0.2578 | 0.2402 |
| `paper`: its Eq. 3 | no | no | 0.8185 | 0.5905 | 0.2609 | 0.2407 |
| `authors`: the authors' code | yes | no | 0.8154 | 0.5923 | 0.2535 | 0.2373 |
| `pytorch`: `nn.MultiheadAttention` | yes | yes, with a bias | 0.8171 | 0.5896 | 0.2520 | 0.2344 |

The first two metrics are v1's own, against 100 sampled items; the last two rank against the whole catalog (CURRICULUM v4).

The four layouts are within a point of each other on every metric. A single run carries about 0.5 points of test-set noise on the sampled metric and 0.6 against the full catalog, and two Mac runs of the same command differ by about 0.2. The two layouts without biases score a little higher against the full catalog. Nothing here favors adding the biases, so v1-v7 keep the paper's equations. We haven't run this comparison on ML-20M.

<details>
<summary>The script that produced the four rows</summary>

```python
# Save as attention_layers.py in the repo root. It runs train_v1.py with its attention laid out one of four ways,
# then scores the trained model against the full catalog as well:
#   uv run python attention_layers.py as-written --device mps   # v1: no biases, and an output projection
#   uv run python attention_layers.py paper --device mps        # no biases, no output projection (the paper's Eq. 3)
#   uv run python attention_layers.py authors --device mps      # a bias on Q, K and V, no output projection
#   uv run python attention_layers.py pytorch --device mps      # a bias on Q, K, V and the output projection
import sys

import torch
import torch.nn as nn

import train_v1
import train_v4

ARM = sys.argv.pop(1)
assert ARM in ("as-written", "paper", "authors", "pytorch"), ARM
build = train_v1.SelfAttention.__init__


def build_like(self, embedding_dim, num_heads=1):
    build(self, embedding_dim=embedding_dim, num_heads=num_heads)
    if ARM == "as-written":
        return
    # SASRec.__init__ applies init_weights after this, so the new layers start like the rest: Glorot, zero biases
    bias = ARM in ("authors", "pytorch")
    for name in ("query_proj", "key_proj", "value_proj"):
        setattr(self, name, nn.Linear(embedding_dim, embedding_dim, bias=bias))
    self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=True) if ARM == "pytorch" else nn.Identity()


def score_on_full_catalog(user, model, user_train, user_valid, user_test, num_items, max_len, device, titles):
    with torch.no_grad():
        for mode in ("valid", "test"):
            hr, ndcg = train_v4.evaluate(
                model.eval(), user_train, user_valid, user_test, len(user_train), num_items, max_len, device, mode=mode
            )
            print(f"full catalog, {mode}: HR@10 {hr:.4f} NDCG@10 {ndcg:.4f}")


train_v1.SelfAttention.__init__ = build_like
train_v1.demo = score_on_full_catalog  # main() calls demo() with the trained model when it finishes
train_v1.main()
```

</details>

**v8+ and the bias HSTU's equation writes.** The HSTU paper's equation writes a bias on both the projection that makes U, V, Q and K and the output projection. HSTU's code goes both ways on the first: the setup behind the paper's ML-20M numbers has no bias there, and a later release of the layer has one, starting at zero. v8+ follow the ML-20M setup, so they leave that bias out and keep the one on the output projection. So no version has a bias on the projections that feed attention. Here is v8 on ML-20M with the bias added (8 blocks, 50 epochs, seed 42, on a Modal A10; v8's row is the first 50 epochs of the release run at commit `b910df8`, and the other ran at `bbb330d`). The bias starts at zero, so the two models start from the same weights and compute the same thing before training.

| Validation HR@10 at epoch | 10 | 20 | 30 | 40 | 50 |
|---------------------------|----|----|----|----|----|
| v8 | 0.3416 | 0.3626 | 0.3724 | 0.3785 | 0.3820 |
| v8 with the bias | 0.3432 | 0.3644 | 0.3724 | 0.3794 | 0.3827 |

The two are within 0.2 points at every check, inside the noise between two single runs (about 0.3 points, [Reading the Metrics](CURRICULUM.md#reading-the-metrics)). That is a tie, so v8+ keep the layout behind the paper's numbers.

<details>
<summary>The script that produced the row with the bias</summary>

```python
# Save as uvqk_bias.py in the repo root. It runs train_v8.py with a bias on the projection that makes U, V, Q and K,
# as the HSTU paper's equation writes it (f1(X) = W1(X) + b1). v8 has no bias there.
#   uv run python uvqk_bias.py --dataset ml-20m --epochs 50 --device cuda
import sys

import torch
import torch.nn as nn

import train_v8
from sasrec.model import HSTU

sys.argv += ["--checkpoint-dir", "checkpoints/uvqk-bias"]  # its own folder, so it never resumes a run of v8
build = HSTU.__init__


def build_with_uvqk_bias(self, *args, **kwargs):
    build(self, *args, **kwargs)
    # The bias starts at zero and is added after the model is built. It draws no random numbers, so every
    # other weight starts exactly as in v8, and the model's first output is v8's.
    for layer in self.hstu_layers:
        layer.uvqk_proj.bias = nn.Parameter(torch.zeros(layer.uvqk_proj.out_features))


HSTU.__init__ = build_with_uvqk_bias
train_v8.main()
```

</details>
