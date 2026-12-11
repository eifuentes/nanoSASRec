# nanoSASRec

The simplest, most readable implementation of Self-Attentive Sequential Recommendation (SASRec), following the research line that made it the standard baseline and the improvements that eventually led to the Hierarchical Sequential Transduction Unit (HSTU).

The official curriculum is 10 versions: eight training scripts plus two depth sweeps, v5 for SASRec and v10 for HSTU. v1-v4 are single files you can read top to bottom; v6+ share a small `sasrec/` package.

Inspired by [nanoGPT](https://github.com/karpathy/nanoGPT): every training version is runnable directly, every design decision cites a paper, and every version has a concrete reproduction target.

## Why this exists

Most recommender systems (collaborative filtering, two-tower models, deep learning recommender models) learn what a user *likes*. They struggle with what a user *needs right now*. On Amazon, someone who just bought a DSLR camera doesn't need more camera recommendations. They need a lens, then a memory card, then a camera bag. With movies, a user who just watched all three Lord of the Rings films back-to-back is on a fantasy binge, not looking for the romantic comedies their five-year profile suggests. The sequence encodes intent progression that a static user profile can't capture.

This matters because real user behavior is *streaky*. People shop in projects, watch in moods, and listen in phases. Sequential models pick up on these short-term patterns while still remembering long-term preferences, which is why they have become the standard in production recommendation at companies like Meta, YouTube and Kuaishou.

Sequential recommendation models the *order* of a user's actions. GRU4Rec (2016) brought RNNs to it, and Transformers turned out to be better at it. **SASRec** (Kang & McAuley, 2018) was the first to apply a causal Transformer decoder to item sequences.

This project builds up SASRec from its original framing all the way to its HSTU variant, one component at a time. Each step makes a change, measures what it does, and cites the paper behind it. To use LLMs as an analogy: if SASRec is the original Transformer, HSTU is a later, production-scale descendant. This repo tests which of HSTU's changes actually move the numbers on a public benchmark. By v10 you'll understand causal self-attention, loss design for large catalogs, how depth scales, and which production techniques do and don't transfer to a public benchmark.

## Quick start

```bash
uv sync
uv run python data.py --dataset ml-1m
uv run python train_v1.py --epochs 200 --eval-every 20 --device mps  # or cpu, cuda
# v5 onward train on MovieLens 20M: uv run python data.py --dataset ml-20m
```

Train v1 on MovieLens 1M in about 10 minutes on a MacBook GPU (`mps`). The [Versions](#versions) table below shows how the curriculum progresses, and [CURRICULUM.md](CURRICULUM.md) walks through every version: the command, the numbers, and what works, what doesn't, and why. The 8-block ML-20M versions take about 5 to 10 hours for 100 epochs on one A10 GPU.

Needs Python 3.12+ and PyTorch 2.7+. No frameworks, no config systems, no custom CUDA kernels.

## What it looks like

```
Recent history:  Batman (1989), Batman Returns (1992), Batman & Robin (1997)
Ground truth:    Batman Forever (1995)
Model top-3:
  1. Batman Forever (1995)
  2. Superman III (1983)
  3. Avengers, The (1998)
```

A hand-picked test user, scored by v4 on ML-1M. The model never trains on the ground truth, and it ranks it first among every movie the user hasn't rated yet. Most users aren't this easy: v4 puts the ground truth in the top 10 for about 30% of them.

## Versions

| Version | What changes | Dataset | Key finding |
|------|-------------|---------|-------------|
| `train_v1.py` | Vanilla SASRec + BCE loss | ML-1M | BCE overconfidence problem |
| `train_v2.py` | Sampled softmax loss | ML-1M | Competition between candidates fixes ranking |
| `train_v3.py` | gBCE loss + calibration | ML-1M | Calibration needs 2x the epochs; sampled softmax still ranks better |
| `train_v4.py` | Init, reversed positions, dropout, full-catalog eval, block-wiring flags | ML-1M | Implementation details add +13% NDCG on sampled validation |
| `train_v5.sh` | Depth and block-wiring ablation (2/4/8/16 blocks) | ML-20M | Depth helps with pre-LN blocks; the original code's wiring fails to train from 8 blocks |
| `train_v6.py` | Gated residuals (ReZero) | ML-20M | 8 blocks with ReZero match 16 blocks without it |
| `train_v7.py` | Relative position + time bias, from HSTU | ML-20M | Adds 1.3 points of HR@10 to SASRec |
| `train_v8.py` | HSTU's layer | ML-20M | Behind SASRec's layer with the same loss |
| `train_v9.py` | HSTU's training recipe: L2 norm, temperature, negatives per position | ML-20M | Adds 1.0 point to HSTU and 0.7 to SASRec |
| `train_v10.sh` | HSTU depth sweep (4/8/16 blocks) | ML-20M | Depth helps; SASRec with HSTU's bias and recipe keeps up |

Each version is runnable independently. Read v1-v10 in order for the full progression, or jump to any version. The terms in the table are defined in [CURRICULUM.md](CURRICULUM.md#terms).

## Datasets

| Dataset | Role | Users | Items | Avg len | When used |
|---------|------|-------|-------|---------|-----------|
| ML-1M | Curriculum baseline | 6,040 | 3,416 | 165.5 | v1-v4 |
| ML-20M | Benchmark target | 138,493 | 26,744 | 144.4 | v5-v10 |

- **ML-1M** follows the SASRec (Kang & McAuley 2018) protocol, as used in the BERT4Rec replicability study (Petrov & Macdonald 2022): 5-core filtering, which repeatedly drops users and items with fewer than 5 interactions, leaving 3,416 of the 3,706 movies.
- **ML-20M** follows the HSTU (Zhai et al. 2024) and eSASRec (Tikhonovich et al. 2025) protocol: no filtering, so the full 26,744-item catalog is kept.

In both, each user's history is sorted by time, and interactions with tied timestamps keep the order of the source file.

## Evaluation

`data.py --dataset <name>` writes the split to `data/<name>/split.json`: for each user, the training sequence, the validation item and the test item, with timestamps, plus a map from item index back to the MovieLens movie ID. Every training script reads it, so all versions train and evaluate on the same split. A `metadata.json` next to it records the source file, its MD5 and the protocol. `data.py` checks each download against the MD5 GroupLens publishes, and the ML-20M counts against the published numbers.

Each history is split leave-one-out: the last item is the test target, the one before it the validation target, and the rest is training data ([diagram](CURRICULUM.md#reading-the-metrics)). On your own data, `data.py --split` can hold out less: `train-test` (no validation) or `train` (everything trains, for a final fit before deploying). v6+ skip whatever evaluation the split leaves out, and v1-v4 need the default, `train-valid-test`, which every result here uses. From v4 onward, validation and test rank the ground truth against the full item catalog, leaving out items already in the user's history. From v7 onward, the model also reads the time it predicts at (`now_ts`). A live system would pass the time of the request; MovieLens has none, so evaluation passes the held-out item's own timestamp ([what that is worth](CURRICULUM.md#v7-relative-position--time-bias)). v1-v3 keep sampled evaluation (the ground truth against 100 random items), because they teach loss functions.

## Benchmarks

Full-catalog test metrics on ML-20M (dim 256, 8 heads, 100 epochs, seed 42): every model ranks the ground truth against all 26,744 items, not a sampled subset. HR@10 and NDCG@10 are explained in [Reading the Metrics](CURRICULUM.md#reading-the-metrics).

| Version | What changed | Blocks | HR@10 | NDCG@10 |
|---------|-------------|--------|-------|---------|
| v5 | SASRec baseline | 8 | 0.3164 | 0.1847 |
| v5 | SASRec baseline | 16 | 0.3251 | 0.1928 |
| v6 | + ReZero | 8 | 0.3247 | 0.1922 |
| v7 | + relative position and time bias | 8 | 0.3379 | 0.1997 |
| v8 | HSTU's layer instead of SASRec's | 8 | 0.3308 | 0.1959 |
| v9 | + HSTU's training recipe | 8 | 0.3411 | 0.2050 |
| v7 + v9's recipe | SASRec's layer, HSTU's bias and recipe | 8 | 0.3452 | 0.2073 |
| v10 | v9 at 4 blocks | 4 | 0.3266 | 0.1941 |
| v10 | v9 at 16 blocks | 16 | 0.3472 | 0.2095 |
| **v7 + v9's recipe** | **SASRec's layer, HSTU's bias and recipe** | **16** | **0.3528** | **0.2128** |

From v7 on, these rows predate `now_ts`: their time gaps run back from each position's own item, not from the moment it predicts ([CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias)). The v1.0 benchmark reruns them and reports every row from 8 blocks up over seeds 42-44.

Every row is one seed (42). Measured earlier on v7 and v9 over seeds 42-44, the seed-to-seed spread is about 0.1 points of HR@10, so we treat gaps under about 0.3 points as ties, judged on validation, where models are picked. Models are never picked on test. [CURRICULUM.md](CURRICULUM.md) has the validation numbers and the ablations behind each step.

The main finding: SASRec with HSTU's relative bias and training recipe matches HSTU at 8 blocks and is slightly ahead at 16. HSTU's layer on its own is behind SASRec's (v8 against v7). On ML-20M, HSTU's gains come from its bias, its recipe and depth.

Published results on the full 26,744-item ML-20M catalog:

| Method | Tied timestamps | Source | HR@10 | NDCG@10 |
|--------|-----------------|--------|-------|---------|
| v7 + v9's recipe (16 blocks) | file order | this repo | 0.3528 | 0.2128 |
| v10 (HSTU, 16 blocks) | file order | this repo | 0.3472 | 0.2095 |
| v7 + v9's recipe (8 blocks) | file order | this repo | 0.3452 | 0.2073 |
| v9 (HSTU, 8 blocks) | file order | this repo | 0.3411 | 0.2050 |
| eSASRec (4 blocks) | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3289 | 0.1966 |
| eSASRec (8 blocks) | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3457 | 0.2107 |
| HSTU (8 blocks, re-run) | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3464 | 0.2040 |
| FuXi-α (8 blocks, re-run) | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3468 | 0.2043 |
| SASRec | reordered | [Zhai et al. (2024)](PAPERS.md#the-bridge-to-hstu) | 0.2889 | 0.1621 |
| HSTU (4 blocks) | reordered | [Zhai et al. (2024)](PAPERS.md#the-bridge-to-hstu) | 0.3273 | 0.1895 |
| HSTU-large (16 blocks) | reordered | [Zhai et al. (2024)](PAPERS.md#the-bridge-to-hstu) | 0.3556 | 0.2098 |

All rows use the same leave-one-out split, except for how they order interactions that share a timestamp. Ours and eSASRec's keep the order of the source file. HSTU's preprocessing reorders them, which changes about 25% of the test targets, so the reordered rows aren't directly comparable.

The published models differ from the rows above in two more ways. Their final models train on the validation item, which our models never see in training. And Zhai et al.'s time bias reads the timestamp of the item being predicted ([PAPERS](PAPERS.md)), which the rows above don't; since v1.0.0rc1 ours do too, as `now_ts`. We measured each once (8 blocks, 100 epochs, seed 42; the "none" row is the `9bb88c6` run above, the others ran at `eae5178`, except v7 + recipe with `now_ts` at `88cc443`):

| Change | v9 HR@10 | v7 + recipe HR@10 |
|--------|----------|-------------------|
| none (the rows above) | 0.3411 | 0.3452 |
| train on the validation item too | 0.3430 | 0.3491 |
| time gaps from `now_ts`, the predicted item's time (now the default) | 0.3685 | 0.3733 |

- **Training on the validation item is worth little:** 0.2 points for v9 and 0.4 for v7 + recipe. With it, v7 + recipe at 8 blocks scores 0.3491, against 0.3457 to 0.3468 for eSASRec and the re-run HSTU and FuXi-α.
- **Measuring time gaps from `now_ts` is worth a lot on MovieLens:** 2.7 points on test for v9 and 2.8 for v7 + recipe, and 2.6 and 2.8 on validation. A live system passes the time of the request; MovieLens has none, so evaluation passes the held-out item's own timestamp, which is more exact than a live system gets. Of v9's 2.7 points, 1.2 come from ratings saved in the same second as the one before, a MovieLens quirk ([CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias) breaks it down). Zhai et al.'s rows get this help too.

One difference runs the other way. When ranking, ours and eSASRec's leave out every item in the user's history; HSTU's leaves out only the items in the model's 200-item input window. With HSTU's filter, our 8-block v9 and v7 + recipe score 0.3 points of HR@10 lower (0.3381 and 0.3423), so against Zhai et al.'s rows our filter is worth about that much.

At 8 blocks, SASRec with HSTU's bias and recipe ties eSASRec and the re-run HSTU and FuXi-α on HR@10 (0.3452 against 0.3457 to 0.3468). On NDCG@10, eSASRec is ahead (0.2107 against 0.2073) and the re-run HSTU and FuXi-α are behind (0.2040, 0.2043). At 16 blocks it reaches 0.3528, below HSTU-large's 0.3556 on a differently ordered split.

### Reproducibility

Every ML-20M version from v6 on trains with these settings, the defaults in `train_v6.py` to `train_v9.py`; v5 passes the same flags to `train_v4.py`:

```
--dim 256 --blocks 8 --heads 8      # embedding size, attention blocks, heads
--max-len 200 --batch-size 128
--dropout 0.2 --lr 1e-3             # Adam with betas (0.9, 0.98), constant learning rate
--num-negatives 256                 # sampled softmax
--epochs 100 --seed 42
```

v6 adds a ReZero gate to every residual branch (`--residual-gate rezero`). v7 adds relative position and time bias (`--rel-pos-bias per-distance --rel-time-bias log128`; either can be `none`, and a dataset without timestamps needs `--rel-time-bias none`) and keeps absolute positions. v8 swaps in HSTU's layer. v9 adds HSTU's training recipe: `--negatives position --temperature 0.05 --l2-norm`. v7 and v8 accept the same flags, but there `--l2-norm` keeps the final LayerNorm, which v9 drops. v6+ run matrix multiplies in TF32 on CUDA; `--no-tf32` turns it off ([DETAILS](DETAILS.md#tf32)). A finished run resumes from its checkpoint when run again with a larger `--epochs`. Each version's full command, including the v5 and v10 sweeps, is under **Run** in [CURRICULUM.md](CURRICULUM.md). `compare.py` checks whether the gap between two finished runs is beyond test-set and seed noise ([how it works](CURRICULUM.md#reading-the-metrics)).

## Papers

See [PAPERS.md](PAPERS.md) for the full research lineage from GRU4Rec through HSTU and which paper justifies which code decision.

## Remote GPU Training

For longer ML-20M runs, `remote.py` can launch any `train_v*.py` script on [Modal](https://modal.com/). Create a Modal account and authenticate locally before using it.

```bash
uv sync --group cloud
uv run modal run --detach remote.py --cmd "python -u train_v9.py --dataset ml-20m"
REMOTE_GPU_TYPE=A100-80GB uv run modal run --detach remote.py --cmd "python -u train_v9.py --dataset ml-20m --blocks 16 --num-negatives 512"
```

Jobs run on an A10 (24 GB) unless `REMOTE_GPU_TYPE` names another [Modal GPU](https://modal.com/docs/guide/gpu). An A10 fits every version up to 16 blocks with 256 negatives. `--cmd` must pass `--dataset`. The data is prepared with `data.py`'s default split; `--split train-test` or `--split train` before `--cmd` picks another. `bash sweep.sh` launches every run behind the README and CURRICULUM numbers this way (`--dry-run` lists them). Each log starts with the commit it ran (`git: <sha>`, ending in `-dirty` if the code had uncommitted changes).

You can also use a regular GPU VM from providers like [Lambda](https://lambda.ai/instances), [Lightning AI](https://lightning.ai/), or any cloud where `uv sync` can run. This project is not sponsored. [DETAILS.md](DETAILS.md#remote-training-on-modal) has tips for running several Modal jobs at once.

### Checkpoints

v4+ scripts save a checkpoint every 5 epochs (`--checkpoint-every`) and after the last epoch, under `checkpoints/`. After any interruption, run the same command again and it picks up where it left off. To train a finished run for longer, run it again with a larger `--epochs`. [DETAILS.md](DETAILS.md#checkpoints) covers how runs are named, when a resumed run matches an uninterrupted one exactly, and what to do after changing code.

## Contributing

Install the dev tools, then run Ruff and the tests before committing:

```bash
uv sync --group dev
uv run ruff format .
uv run ruff check .
uv run pytest
```

The tests run on CPU in a few seconds on tiny synthetic data, and GitHub Actions runs the same commands on every pull request. They cover the evaluation protocol, causal masking in every model, how training batches are built, and exact resume from checkpoints.

What's next is tracked in [GitHub issues](https://github.com/eifuentes/nanoSASRec/issues): pick one up, or open a new one.
