# nanoSASRec

The simplest, most readable implementation of Self-Attentive Sequential Recommendation (SASRec), following the research line that made it the standard baseline and the improvements that eventually led to the Hierarchical Sequential Transduction Unit (HSTU).

The official curriculum is 10 versions: eight training scripts plus two depth sweeps, v5 for SASRec and v10 for HSTU. v1-v4 are single files you can read top to bottom; v6+ share a small `sasrec/` package.

Inspired by [nanoGPT](https://github.com/karpathy/nanoGPT): every training version is runnable directly, every design decision cites a paper, and every version has a concrete reproduction target.

## Why this exists

Most recommender systems (collaborative filtering, two-tower models, deep learning recommender models) learn what a user *likes*. They struggle with what a user *needs right now*. On Amazon, someone who just bought a DSLR camera doesn't need more camera recommendations. They need a lens, then a memory card, then a camera bag. With movies, a user who just watched all three Lord of the Rings films back-to-back is on a fantasy binge, not looking for the romantic comedies their five-year profile suggests. The sequence encodes intent progression that a static user profile can't capture.

This matters because real user behavior is *streaky*. People shop in projects, watch in moods, and listen in phases. Sequential models pick up on these short-term patterns while still remembering long-term preferences, which is why they have become the standard in production recommendation at companies like Meta, YouTube and Kuaishou.

Sequential recommendation models the *order* of a user's actions. GRU4Rec (2016) brought RNNs to it, and Transformers turned out to be better at it. **SASRec** (Kang & McAuley, 2018) applied a causal Transformer decoder to item sequences and became the standard baseline.

This project builds up SASRec from its original framing all the way to its HSTU variant, one component at a time. Each step makes a change, measures what it does, and cites the paper behind it. To use LLMs as an analogy: if SASRec is the original Transformer, HSTU is a later, production-scale descendant. This repo tests which of HSTU's changes actually move the numbers on a public benchmark. By v10 you'll understand causal self-attention, loss design for large catalogs, how depth scales, and which production techniques do and don't transfer to a public benchmark.

## Quick start

```bash
uv sync
uv run python data.py --dataset ml-1m
uv run python train_v1.py --epochs 200 --eval-every 20 --device mps  # or cpu, cuda
# v5 onward train on MovieLens 20M: uv run python data.py --dataset ml-20m
```

Train v1 on MovieLens 1M in about 9 minutes on a MacBook GPU (`mps`). The [Versions](#versions) table below shows how the curriculum progresses, and [CURRICULUM.md](CURRICULUM.md) walks through every version: the command, the numbers, and what works, what doesn't, and why. The 8-block ML-20M versions take about 5 to 10 hours for 100 epochs on one A10 GPU.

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
| `train_v1.py` | Vanilla SASRec + BCE loss | ML-1M | Reproduces the paper (HR@10 0.82 against 100 sampled items); PyTorch's default init would cost more than 8 points |
| `train_v2.py` | Sampled softmax loss, 256 negatives | ML-1M | 6 points of HR@10 over v1 against the full catalog (0.26 to 0.32 on validation), and only 1 on the sampled metric |
| `train_v3.py` | gBCE loss + calibration | ML-1M | With the same 256 negatives, BCE, gBCE and sampled softmax land within a point of each other against the full catalog |
| `train_v4.py` | Init, reversed positions, dropout, full-catalog eval, block-wiring flags | ML-1M | Full-catalog evaluation; the refinements leave accuracy where v2 has it (0.32) |
| `train_v5.sh` | Depth and block-wiring ablation (2/4/8/16 blocks) | ML-20M | Depth helps with pre-LN blocks; the original code's wiring fails to train from 8 blocks |
| `train_v6.py` | Gated residuals (ReZero) | ML-20M | 8 blocks with ReZero match 16 blocks without it |
| `train_v7.py` | Relative position + time bias, from HSTU | ML-20M | Adds 4.1 points of HR@10 to SASRec, nearly all from time (with MovieLens caveats, see Benchmarks) |
| `train_v8.py` | HSTU's layer | ML-20M | Behind SASRec's layer with the same loss |
| `train_v9.py` | HSTU's training recipe: L2 norm, temperature, negatives per position | ML-20M | Adds 0.9 points to HSTU and 0.6 to SASRec |
| `train_v10.sh` | HSTU depth sweep (4/8/16 blocks) | ML-20M | Depth helps; SASRec with HSTU's bias and recipe stays slightly ahead |

Each version is runnable independently. Read v1-v10 in order for the full progression, or jump to any version. The terms in the table are defined in [CURRICULUM.md](CURRICULUM.md#terms).

## Datasets

| Dataset | Role | Users | Items | Avg len | When used |
|---------|------|-------|-------|---------|-----------|
| ML-1M | Curriculum baseline | 6,040 | 3,416 | 165.5 | v1-v4 |
| ML-20M | Benchmark target | 138,493 | 26,744 | 144.4 | v5-v10 |

- **ML-1M** follows the SASRec (Kang & McAuley 2018) protocol, as used in the BERT4Rec replicability study (Petrov & Macdonald 2022): 5-core filtering, which repeatedly drops users and items with fewer than 5 interactions, leaving 3,416 of the 3,706 movies.
- **ML-20M** follows the HSTU (Zhai et al. 2024) and eSASRec (Tikhonovich et al. 2025) protocol: no filtering, so the full 26,744-item catalog is kept.

In both, each user's history is sorted by time, and interactions with tied timestamps keep the order of the source file.

That last choice looks harmless and isn't. ML-20M's file lists ratings saved in the same second by movie ID, and models learn that order: it is worth about 1.5 points of HR@10 to v9. We keep the split, since every version is trained and scored on it, but it is a lesson in how carefully a recommender's dataset has to be built. [CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias) has the example and the measurements.

## Evaluation

`data.py --dataset <name>` writes the split to `data/<name>/split.json`: for each user, the training sequence, the validation item and the test item, with timestamps, plus a map from item index back to the MovieLens movie ID. Every training script reads it, so all versions train and evaluate on the same split. A `metadata.json` next to it records the source file, its MD5 and the protocol. `data.py` checks each download against the MD5 GroupLens publishes, and both datasets' counts against the published numbers.

Each history is split leave-one-out: the last item is the test target, the one before it the validation target, and the rest is training data ([diagram](CURRICULUM.md#reading-the-metrics)). On your own data (first add a loader to `data.py`'s `DATASETS`, and the dataset's name to the training script's `DATASETS`), `data.py --split` can hold out less: `train-test` (no validation) or `train` (everything trains, for a final fit before deploying). v6+ skip whatever evaluation the split leaves out, and v1-v4 need the default, `train-valid-test`, which every result here uses. From v4 onward, validation and test rank the ground truth against the full item catalog, leaving out items already in the user's history. From v7 onward, the model also reads the time it predicts at (`now_ts`). A live system would pass the time of the request; MovieLens has none, so evaluation passes the held-out item's own timestamp ([what that is worth](CURRICULUM.md#v7-relative-position--time-bias)). v1-v3 keep sampled evaluation (the ground truth against 100 random items), the SASRec paper's protocol; [CURRICULUM v4](CURRICULUM.md#v4-implementation-refinements) also scores their models against the full catalog.

## Benchmarks

Full-catalog test metrics on ML-20M (dim 256, 8 heads, 100 epochs, seed 42): every model ranks the ground truth against all 26,744 items, not a sampled subset. HR@10 and NDCG@10 are explained in [Reading the Metrics](CURRICULUM.md#reading-the-metrics).

| Version | What changed | Blocks | HR@10 | NDCG@10 |
|---------|-------------|--------|-------|---------|
| v5 | SASRec baseline | 8 | 0.3164 | 0.1847 |
| v5 | SASRec baseline | 16 | 0.3251 | 0.1928 |
| v6 | + ReZero | 8 | 0.3247 | 0.1922 |
| v7 | + relative position and time bias | 8 | 0.3656 | 0.2202 |
| v8 | HSTU's layer instead of SASRec's | 8 | 0.3582 | 0.2154 |
| v9 | + HSTU's training recipe | 8 | 0.3671 | 0.2243 |
| v7 + v9's recipe | SASRec's layer, HSTU's bias and recipe | 8 | 0.3713 | 0.2259 |
| v10 | v9 at 4 blocks | 4 | 0.3483 | 0.2100 |
| v10 | v9 at 16 blocks | 16 | 0.3777 | 0.2324 |
| **v7 + v9's recipe** | **SASRec's layer, HSTU's bias and recipe** | **16** | **0.3833** | **0.2353** |

From v7 on, the model reads the time each prediction is made (`now_ts`). MovieLens has no request times, so evaluation passes the held-out item's own timestamp, and part of what these rows score comes from two quirks of the dataset: ratings saved in the same second, and the movie-ID order the file stores them in ([below](#how-these-compare-with-published-results)). v5 and v6 don't use time; their rows were run before v0.4.0 (commit `9bb88c6`) and not rerun, because their code still gives the same results. The rows from v7 on ran at `b910df8`. Commits cited from before v0.4.0 belong to the pull request that became it; `git fetch origin pull/44/head` makes them available.

**When a gap counts.** Every row is one run. `compare.py` puts two kinds of noise on the gap between two runs: which users happen to be in the test set (about 0.09 points of HR@10 here), and which seed trained each model (a std of 0.08 points, measured over seeds 42-44 of v9 and of v7 + v9's recipe at 8 blocks). A gap counts when it is more than twice their combined std, about 0.3 points of HR@10 between two single runs; smaller gaps are ties. Design decisions are judged on validation, and nothing is picked on test ([how it works](CURRICULUM.md#reading-the-metrics)). [CURRICULUM.md](CURRICULUM.md) has the validation numbers and the ablations behind each step.

The main finding: SASRec with HSTU's relative bias and training recipe is slightly ahead of HSTU, at 8 blocks (by 0.45 points of test HR@10, averaged over three seeds each) and at 16 (by 0.6, one seed). HSTU's layer on its own is behind SASRec's (v8 against v7). On ML-20M, HSTU's gains come from its bias, its recipe and depth. The SASRec rows start from this repo's own weight init, not the SASRec authors'. Without the recipe, that init is worth half a point of HR@10 at v7, most of v7's lead over v8. With the recipe at 8 blocks, the two inits tie, so the lead over HSTU there doesn't come from the init ([DETAILS](DETAILS.md#v7-with-the-sasrec-authors-init)).

### How these compare with published results

Published results on the full ML-20M catalog, with ours:

| Method | Reads the predicted item's time | Tied timestamps | Source | HR@10 | NDCG@10 |
|--------|---------------------------------|-----------------|--------|-------|---------|
| v7 + v9's recipe (16 blocks) | yes | file order | this repo | 0.3833 | 0.2353 |
| v10 (HSTU, 16 blocks) | yes | file order | this repo | 0.3777 | 0.2324 |
| v7 + v9's recipe (8 blocks) | yes | file order | this repo | 0.3713 | 0.2259 |
| v9 (HSTU, 8 blocks) | yes | file order | this repo | 0.3671 | 0.2243 |
| v9 (HSTU, 8 blocks), tied ratings shuffled | yes | random | this repo | 0.3516 | 0.2072 |
| v10 (HSTU, 4 blocks) | yes | file order | this repo | 0.3483 | 0.2100 |
| v7 + v9's recipe (8 blocks), v0.4.0 | no | file order | this repo | 0.3452 | 0.2073 |
| v9 (HSTU, 8 blocks), v0.4.0 | no | file order | this repo | 0.3411 | 0.2050 |
| eSASRec (4 blocks) | no | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3289 | 0.1966 |
| eSASRec (8 blocks) | no | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3457 | 0.2107 |
| HSTU (4 blocks, re-run) | yes, if run as released | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3431 | 0.2029 |
| HSTU (8 blocks, re-run) | yes, if run as released | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3464 | 0.2040 |
| FuXi-α (4 blocks, re-run) | yes, if run as released | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3553 | 0.2118 |
| FuXi-α (8 blocks, re-run) | yes, if run as released | file order | [Tikhonovich et al. (2025)](PAPERS.md#esasrec-2025) | 0.3468 | 0.2043 |
| SASRec | no | reordered | [Zhai et al. (2024)](PAPERS.md#the-bridge-to-hstu) | 0.2906 | 0.1621 |
| HSTU (4 blocks) | yes | reordered | [Zhai et al. (2024)](PAPERS.md#the-bridge-to-hstu) | 0.3252 | 0.1878 |
| HSTU-large (16 blocks) | yes | reordered | [Zhai et al. (2024)](PAPERS.md#the-bridge-to-hstu) | 0.3567 | 0.2106 |

None of the published rows is directly comparable with ours, for five reasons:

- **The predicted item's time.** Ours measure time gaps back from it (`now_ts`), as HSTU's released code does. On MovieLens that adds about 2.7 points of HR@10 (the paired study in [CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias); the rows above are separate runs and sit 2.6 above the v0.4.0 rows, which measure gaps from each position's own item). About 1.2 of those points come from ratings saved in the same second as the one before, which a live system never sees. eSASRec reads no time. The re-runs of HSTU and FuXi-α used the authors' code, which passes the held-out item's timestamp at evaluation as ours does; the re-run code is no longer public, so we couldn't check. The closest comparison with eSASRec is therefore the v0.4.0 rows: at 8 blocks, v7 + recipe ties it on HR@10 (0.3452 against 0.3457) and is behind on NDCG@10 (0.2073 against 0.2107), and v9 is behind on both.
- **Tied timestamps.** All rows use the same leave-one-out split, except for how they order ratings that share a timestamp. Ours and eSASRec's keep the order of the source file, which lists them by movie ID, and models learn that order. HSTU's preprocessing leaves ties in arbitrary order. Retrained with tied ratings in random order, v9 at 8 blocks scores 0.3516, about 1.5 points lower (the "tied ratings shuffled" row; [CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias)).
- **The validation item.** Zhai et al.'s released code has no validation split and trains on everything but the test item. eSASRec holds the validation item out of training, as we do, and keeps the checkpoint with the best validation score (we keep the last epoch). Before v0.4.0 (8 blocks, seed 42, commit `eae5178`), training on it added 0.2 points to v9 (0.3430) and 0.4 to v7 + recipe (0.3491).
- **Which seen items are left out of the ranking.** Ours and eSASRec's leave out every item in the user's history; HSTU's only those in the model's 200-item input window. Both are reasonable choices, and they give different numbers. With HSTU's filter, our 8-block v9 and v7 + recipe from v0.4.0 scored 0.3 points of HR@10 lower (0.3381 and 0.3423).
- **Negatives.** v9 and eSASRec train with 256 negatives per position, HSTU with 128. Here 256 was worth about 1 point of validation HR@10 ([CURRICULUM v9](CURRICULUM.md#v9-hstus-training-recipe), measured without a "now").

Against Zhai et al.'s HSTU, which reads the predicted item's time as ours does, our v9 is about 2 points higher at both depths they report (4 blocks: 0.3483 against 0.3252; 16 blocks: 0.3777 against 0.3567). The measured differences above add up to about 2.6 points: the order of tied ratings (+1.5), 256 negatives (+1), the ranking filter (+0.3) and their training on the validation item (-0.2). Each was measured once, at 8 blocks, so the sum is rough, but it covers the gap. The difference is protocol, and we don't claim to beat HSTU-large.

### Reproducibility

Every ML-20M version from v6 on trains with these settings, the defaults in `train_v6.py` to `train_v9.py`; v5 passes the same flags to `train_v4.py`, at 50 epochs first (CURRICULUM v5):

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

Jobs run on an A10 (24 GB) unless `REMOTE_GPU_TYPE` names another [Modal GPU](https://modal.com/docs/guide/gpu). An A10 fits every version up to 16 blocks with 256 negatives. `--cmd` must pass `--dataset`. The data is prepared with `data.py`'s default split; `--split train-test` or `--split train` before `--cmd` picks another. `bash sweep.sh` launches the runs behind the benchmark table and CURRICULUM's results tables this way (`--dry-run` lists them); the older ablations, v1-v3 and the appendix aren't in it. Each log starts with the commit it ran (`git: <sha>`, ending in `-dirty` if the code had uncommitted changes).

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

The tests run on CPU in a few seconds on tiny synthetic data, and GitHub Actions runs the same checks on every pull request that isn't a draft. They cover the evaluation protocol, causal masking in every model, how training batches are built, and exact resume from checkpoints.

What's next is tracked in [GitHub issues](https://github.com/eifuentes/nanoSASRec/issues): pick one up, or open a new one.
