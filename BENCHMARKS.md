# Benchmarks

How the results in the [README](README.md#results) were made, how far to trust them, and how they compare with published numbers. For what each version changes and why, see [CURRICULUM.md](CURRICULUM.md).

## Datasets

| Dataset | Role | Users | Items | Avg len | When used |
|---------|------|-------|-------|---------|-----------|
| ML-1M | Curriculum baseline | 6,040 | 3,416 | 165.5 | v1-v4 |
| ML-20M | Benchmark target | 138,493 | 26,744 | 144.4 | v5-v10 |

- **ML-1M** follows the SASRec (Kang & McAuley 2018) protocol, as used in the BERT4Rec replicability study (Petrov & Macdonald 2022): 5-core filtering, which repeatedly drops users and items with fewer than 5 interactions, leaving 3,416 of the 3,706 movies.
- **ML-20M** follows the leave-one-out setup of HSTU's released code (Zhai et al. 2024) and of eSASRec's benchmark against HSTU (Tikhonovich et al. 2025): no filtering, so the full 26,744-item catalog is kept. (The eSASRec paper's main experiments use a split by time with core filtering instead.)

In both, each user's history is sorted by time, and interactions with the same timestamp keep the source file's order. That looks harmless and isn't: ML-20M's file lists ratings saved in the same second by movie ID, and models learn that order, which is worth about 1.5 points of HR@10 to v9. We keep the split, since every version trains and scores on it, and treat it as a lesson in how carefully a recommender's dataset has to be built ([CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias) has the example and the measurements). ML-1M's file has no such order: inside a pair of ratings saved in the same second, the later one has the higher movie ID 56% of the time, close to a coin flip.

## Evaluation

`data.py --dataset <name>` writes the split to `data/<name>/split.json`: for each user, the training sequence, the validation item and the test item, with timestamps, plus a map from item index back to the MovieLens movie ID. Every training script reads it, so all versions train and evaluate on the same split. A `metadata.json` next to it records the source file, its MD5 and the protocol. Both files record a `data_version`, the release in which `data.py`'s output last changed. A training script refuses a split written under another one and asks you to re-run `data.py`. `data.py` checks each download against the MD5 GroupLens publishes, and both datasets' counts against the published numbers.

Each history is split leave-one-out: the last item is the test target, the one before it the validation target, and the rest is training data ([diagram](CURRICULUM.md#reading-the-metrics)). From v4 on, validation and test rank the ground truth against the full item catalog, leaving out items already in the user's history. v1-v3 keep the SASRec paper's sampled evaluation (the ground truth against 100 random items); [CURRICULUM v4](CURRICULUM.md#v4-implementation-refinements) also scores their models against the full catalog. From v7 on, the model also reads the time it predicts at (`now_ts`). A live system would pass the time of the request; MovieLens has none, so evaluation passes the held-out item's own timestamp ([what that is worth](CURRICULUM.md#v7-relative-position--time-bias)).

Every row of the README's results table uses the default split, `train-valid-test`. On your own data (add a loader to `data.py`'s `DATASETS` and the dataset's name to the training script's `DATASETS`), `data.py --split` can hold out less: `train-test` (no validation) or `train` (everything trains, for a final fit before deploying). v6+ skip whatever evaluation the split leaves out; v1-v4 need the default, and at least 3 interactions for every user. A dataset without timestamps runs v7 and v8 with `--rel-time-bias none`. `train_v9.py` needs timestamps, so use `train_v8.py --rel-time-bias none --negatives position --temperature 0.05 --l2-norm` there (it keeps v8's final LayerNorm).

## Reading the results table

The [README's results table](README.md#results) has one run per row, scored against the full ML-20M catalog. Three things to keep in mind when reading it:

**Part of every score is MovieLens.** From v7 on, the model reads the held-out item's own timestamp as its "now" ([Evaluation](#evaluation)), so part of what these rows score comes from two quirks of MovieLens: ratings saved in the same second, and the movie-ID order the file stores them in ([below](#how-these-compare-with-published-results)). v5 and v6 don't read time, but they pick up the movie-ID order too, less ([CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias)).

**When a gap counts.** Every row is one run. `compare.py` puts two kinds of noise on the gap between two runs: which users happen to be in the test set (about 0.09 points of HR@10 and 0.05 of NDCG@10 here), and which seed trained each model (a std of about 0.10 points of HR@10 and 0.06 of NDCG@10, measured over seeds 42-46 of v9 and of v7 + v9's recipe at 8 blocks). A gap counts when it is more than twice their combined std, about 0.3 points of HR@10 or 0.2 of NDCG@10 between two single runs; smaller gaps are ties. Design decisions are judged on validation, and nothing is picked on test ([how it works](CURRICULUM.md#reading-the-metrics)); [CURRICULUM.md](CURRICULUM.md) has the validation numbers and the ablations behind each step.

**What changed in v1.0.0.** SASRec's embeddings (v4-v7) now start the way HSTU's do, with the sqrt(d) scale, so v7 and v8 start their embeddings the same way, and v8 changes the layer and little else. And attention hides padding in every version: in v0.5.0, v7 could read the calendar date through it ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)). Between them, these two changes took v7 from 0.7 points of HR@10 ahead of v8 to a tie, mostly through the init, and v7 + v9's recipe from 0.45 points ahead of v9 to a tie, through the padding ([CURRICULUM v8](CURRICULUM.md#v8-hstu), [v9](CURRICULUM.md#v9-hstus-training-recipe)).

## How these compare with published results

Published results on the full ML-20M catalog, with ours:

| Method | Reads the predicted item's time | Tied timestamps | Source | HR@10 | NDCG@10 |
|--------|---------------------------------|-----------------|--------|-------|---------|
| v7 + v9's recipe (16 blocks) | yes | file order | this repo | 0.3787 | 0.2320 |
| v10 (HSTU, 16 blocks) | yes | file order | this repo | 0.3777 | 0.2324 |
| v7 + v9's recipe (8 blocks) | yes | file order | this repo | 0.3675 | 0.2231 |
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

- **The predicted item's time.** Ours measure time gaps back from it (`now_ts`), as HSTU's released code does. On MovieLens that adds about 2.7 points of HR@10 (the paired study in [CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias); the rows above are separate runs and sit 2.2 to 2.6 above the v0.4.0 rows, which measure gaps from each position's own item). About 1.2 of those points come from ratings saved in the same second as the one before, which a live system never sees. eSASRec reads no time. The HSTU and FuXi-α re-runs used HSTU's and FuXi-α's released code, which passes the held-out item's timestamp at evaluation as ours does (the re-run code is no longer public, so we couldn't check). The closest comparison with eSASRec is therefore the v0.4.0 v9 row, which is behind it on both metrics at 8 blocks (0.3411 against 0.3457, and 0.2050 against 0.2107). The v0.4.0 v7 + v9's recipe row matches eSASRec on HR@10 (0.3452 against 0.3457) and is behind on NDCG@10, but that run could still read the calendar date through padding ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)), which eSASRec can't. eSASRec also runs without the sqrt(d) scale on its item embeddings (RecTools, the library its code runs on, leaves it off by default); every version here has it from v1.0.0 on.
- **Tied timestamps.** All rows use the same leave-one-out split, except for how they order ratings that share a timestamp. Ours and eSASRec's keep the order of the source file, which lists them by movie ID, and models learn that order. HSTU's preprocessing leaves ties in arbitrary order. Retrained with tied ratings in random order, v9 at 8 blocks scores 0.3516, about 1.5 points lower (the "tied ratings shuffled" row; [CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias)).
- **The validation item.** Zhai et al.'s released code has no validation split and trains on everything but the test item. eSASRec holds a validation item out of training, as we do, and keeps the checkpoint with the best validation score (we keep the last epoch). Its test item is ours for every user. Its validation item differs from ours for the 21% of users whose last two ratings before the test item share a second: its code holds out the first item of that same-second group in file order, ours the last. Before v0.4.0 (8 blocks, seed 42, commit `eae5178`), training on the validation item added 0.2 points to v9 (0.3430, inside the noise) and 0.4 to v7 + v9's recipe (0.3491).
- **Which seen items are left out of the ranking.** Ours and eSASRec's leave out every item in the user's history; HSTU's only those in the model's 200-item input window. Both are reasonable, and they give different numbers. With HSTU's filter, our 8-block v9 and v7 + v9's recipe from v0.4.0 scored 0.3 points of HR@10 lower (0.3381 and 0.3423).
- **Negatives.** v9 and eSASRec train with 256 negatives per position, HSTU with 128. Here 256 was worth about 1 point of validation HR@10 ([CURRICULUM v9](CURRICULUM.md#v9-hstus-training-recipe), measured without a "now").

Against Zhai et al.'s HSTU, which reads the predicted item's time as ours does, our v9 is about 2 points higher at both depths they report (4 blocks: 0.3483 against 0.3252; 16 blocks: 0.3777 against 0.3567). The measured differences above add up to about 2.6 points: the order of tied ratings (+1.5), 256 negatives (+1), the ranking filter (+0.3) and their training on the validation item (-0.2). Each was measured once, at 8 blocks, so the sum is rough, but it covers the gap, so we don't claim to beat HSTU-large.

The re-run rows are closer to ours in protocol (same test split, same tie order), and our v9 is 0.5 points above the HSTU re-run at 4 blocks and 2.1 at 8 (0.3671 against 0.3464). If the re-run kept the released code's 128 negatives and its ranking filter, those two would account for about 1.3 of the 2.1 points by the measurements above. Its code is no longer public, so we can't check, and we don't claim to beat it either.

## Reproducibility

Every ML-20M version from v6 on trains with these settings, the defaults in `train_v6.py` to `train_v9.py`; v5 passes the same flags to `train_v4.py`:

```
--dim 256 --blocks 8 --heads 8      # embedding size, attention blocks, heads
--max-len 200 --batch-size 128
--dropout 0.2 --lr 1e-3             # Adam with betas (0.9, 0.98), constant learning rate
--num-negatives 256                 # sampled softmax
--epochs 100 --seed 42
```

v6 adds a ReZero gate to every residual branch (`--residual-gate rezero`). v7 adds relative position and time bias (`--rel-pos-bias per-distance --rel-time-bias log128`; either can be `none`, and a dataset without timestamps needs `--rel-time-bias none`) and keeps absolute positions. v8 swaps in HSTU's layer. v9 adds HSTU's training recipe: `--negatives position --temperature 0.05 --l2-norm`. v7 and v8 accept the same flags, but there `--l2-norm` keeps the final LayerNorm, which v9 drops. v6+ run matrix multiplies in TF32 on CUDA; `--no-tf32` turns it off ([DETAILS](DETAILS.md#tf32)). Each version's full command, including the v5 and v10 sweeps, is under **Run** in [CURRICULUM.md](CURRICULUM.md). The two "v7 + v9's recipe" rows are `train_v7.py --negatives position --temperature 0.05 --l2-norm`, plus `--blocks 16` for the second. `bash sweep.sh --dry-run` prints the command behind every row of the README's table and of CURRICULUM's results tables.

To check whether a gap between two finished runs is beyond the noise ([When a gap counts](#reading-the-results-table)):

```bash
uv run python compare.py checkpoints/<run A> checkpoints/<run B> --seed-std 0.10 0.06 --device cuda
```

**Which commit each result ran at.** Every results table names its commit:

- `2597319`, tagged `v1.0.0-rc.1`: the v1.0.0 results of v1-v7 and of v7 + v9's recipe, and seeds 45 and 46 of v9. v1.0.0 trains the same models the same way; what changed after the tag is docs, comments, tests and a few input checks.
- `eecfed9`: plain v7. Its log names `2897e03`, the pull-request commit with the same files. The only difference from `2597319` is how the weights and data versions are named.
- `637b8c1`: the two runs on v1.0.0's init with padding still visible ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)). Their logs name `0ac6bb1`, the pull-request commit with the same files.
- `b910df8`, in v0.5.0: v8, v9 (seeds 42 to 44) and v10. HSTU's layer computes the same thing in v1.0.0, and those checkpoints still score to the same numbers. (v0.5.0 saved no weights version, so a checkpoint of yours from then is refused; ours were stamped with "0.5.0", the version they were trained at.)
- `8a6ef6b` and `d9774e5`: also on main, between v0.4.0 and v0.5.0.
- `45e097d`, `da1f647`, `bbb330d` and `06cf12e`: commits of the pull request that became v0.5.0. `git fetch origin pull/52/head` makes them available.
- `9bb88c6`, `227780d`, `eae5178`, `2ad5293`, `eb9f661`, `70056a2` and `1aedc7e`: from before v0.4.0, commits of the pull request that became it (`git fetch origin pull/44/head`).
