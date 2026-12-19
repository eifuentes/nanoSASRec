# nanoSASRec

The simplest, most readable implementation of Self-Attentive Sequential Recommendation (SASRec), following the research line that made it the standard baseline and the improvements that eventually led to the Hierarchical Sequential Transduction Unit (HSTU).

The official curriculum is 10 versions: eight training scripts plus two depth sweeps, v5 for SASRec and v10 for HSTU. v1-v4 are single files you can read top to bottom; v6+ share a small `sasrec/` package.

Inspired by [nanoGPT](https://github.com/karpathy/nanoGPT): every training version is runnable directly, design decisions cite a paper or say where they depart from one, and every version has a concrete reproduction target.

## Why this exists

Most recommender systems (collaborative filtering, two-tower models, deep learning recommender models) learn what a user *likes*. They struggle with what a user *needs right now*. On Amazon, someone who just bought a DSLR camera doesn't need more camera recommendations. They need a lens, then a memory card, then a camera bag. With movies, a user who just watched all three Lord of the Rings films back-to-back is on a fantasy binge, not looking for the romantic comedies their five-year profile suggests. The sequence encodes intent progression that a static user profile can't capture.

This matters because real user behavior is *streaky*. People shop in projects, watch in moods, and listen in phases. Sequential models pick up on these short-term patterns while still remembering long-term preferences, which is why they have become the standard in production recommendation at companies like Meta, YouTube and Kuaishou.

Sequential recommendation models the *order* of a user's actions. GRU4Rec (2016) brought RNNs to it, and Transformers turned out to be better at it. **SASRec** (Kang & McAuley, 2018) applied a causal Transformer decoder to item sequences and became the standard baseline.

This project builds up SASRec from its original framing all the way to its HSTU variant, one component at a time. Each step makes a change, measures what it does, and cites the paper behind it. To use LLMs as an analogy: if SASRec is the original Transformer, HSTU is a later, production-scale descendant. This repo tests which of HSTU's changes actually move the numbers on a public benchmark. By v10 you'll understand causal self-attention, loss design for large catalogs and how depth scales.

## Quick start

```bash
uv sync
uv run python data.py --dataset ml-1m
uv run python train_v1.py --epochs 200 --eval-every 20 --device mps  # or cpu, cuda
# v5 onward train on MovieLens 20M: uv run python data.py --dataset ml-20m
```

v1 trains on MovieLens 1M in about 9 minutes on a MacBook GPU (`mps`); the 8-block ML-20M versions take about 5 to 10 hours for 100 epochs on one A10 GPU. [CURRICULUM.md](CURRICULUM.md) walks through every version: the command, the numbers, and what works, what doesn't, and why.

Needs Python 3.12+ and PyTorch 2.7+. No frameworks, no config systems, no custom CUDA kernels.

For ML-20M you'll want a GPU: `remote.py` launches any training script on [Modal](https://modal.com/) ([DETAILS](DETAILS.md#remote-training-on-modal)), and v4+ save checkpoints and pick up where they left off when run again ([DETAILS](DETAILS.md#checkpoints)).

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
| `train_v7.py` | Relative position + time bias, from HSTU | ML-20M | Adds 4.1 points of HR@10 to SASRec, nearly all from time (with MovieLens caveats, see [BENCHMARKS](BENCHMARKS.md#reading-the-results-table)) |
| `train_v8.py` | HSTU's layer | ML-20M | Behind SASRec's layer with the same loss; most of that gap is v4-v7's init |
| `train_v9.py` | HSTU's training recipe: L2 norm, temperature, negatives per position | ML-20M | Adds 0.9 points to HSTU and 0.6 to SASRec |
| `train_v10.sh` | HSTU depth sweep (4/8/16 blocks) | ML-20M | Depth helps; SASRec with HSTU's bias and recipe stays slightly ahead |

Read v1-v10 in order, or jump to any version. The terms in the table are defined in [CURRICULUM.md](CURRICULUM.md#terms), and HR@10 in [Reading the Metrics](CURRICULUM.md#reading-the-metrics).

## Results

Full-catalog test metrics on ML-20M (dim 256, 8 heads, 100 epochs, seed 42, one run per row): every model ranks the ground truth against all 26,744 items. HR@10 and NDCG@10 are explained in [Reading the Metrics](CURRICULUM.md#reading-the-metrics).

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

**The main finding:** SASRec with HSTU's relative bias and training recipe is slightly ahead of HSTU, at 8 blocks (by 0.45 points of test HR@10, averaged over three seeds each) and at 16 (by 0.6, one seed). HSTU's layer on its own is behind SASRec's (v8 against v7), though about half a point of that gap comes from v4-v7's weight init ([BENCHMARKS](BENCHMARKS.md#reading-the-results-table)). On ML-20M, HSTU's gains come from its bias, its recipe and depth.

A gap under about 0.3 points of HR@10 between two single runs is a tie. Part of every score here comes from how MovieLens stores ratings saved in the same second, most of all from v7 on. [BENCHMARKS.md](BENCHMARKS.md) covers both, along with the datasets, the evaluation protocol, how to reproduce every row and how these numbers compare with published results.

## Where to go next

- [CURRICULUM.md](CURRICULUM.md): every version, its command, its numbers, and what works, what doesn't, and why.
- [BENCHMARKS.md](BENCHMARKS.md): datasets, evaluation, noise, reproducibility, and published results.
- [PAPERS.md](PAPERS.md): the research lineage from GRU4Rec through HSTU, and which paper justifies which code decision.
- [DETAILS.md](DETAILS.md): running on Modal, checkpoints, and side studies (weight init, attention biases, TF32).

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
