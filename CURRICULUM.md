# nanoSASRec Walkthrough

A walkthrough of v1 to v10, plus an appendix on Dense All Action (v11), an earlier experiment kept for context. Each version builds on the one before. Each has a **Run** command that reproduces it and a **Takeaway**: what changed, the results, and what we learned. v1-v3 also show the full training output. v1-v4 train on MovieLens 1M and run on a laptop; v5-v10 train on MovieLens 20M on one GPU. Set `--device` to `cpu`, `mps` or `cuda` for your hardware.

Every results table names the commit it ran at. The main results of v1-v7 ran at `2597319`, the commit tagged `v1.0.0-rc.1`: v1.0.0 trains the same models the same way. v8-v10's ran at `b910df8`, in v0.5.0, and HSTU's layer computes the same thing since. Older results are kept where they still teach something, with their own commit; [BENCHMARKS](BENCHMARKS.md#reproducibility) says how to check each one out.

Where the code departs from a paper, or from the code its authors released, the version's section says so, and [Differences](#differences), after v10, lists them all in one place.

## Terms

- **Positive, negative**: the item the user really chose next, and a random item they didn't. Training teaches the model to score the positive above the negatives.
- **HR@10, NDCG@10**: the two ranking metrics every table reports (see Reading the Metrics).
- **BCE** (binary cross-entropy): scores each item as its own yes/no question.
- **Sampled softmax**: the true item competes with a set of random items for probability.
- **gBCE** (generalized BCE, from gSASRec): BCE with the positive's term reweighted to make up for sampling only a few negatives.
- **Block, sublayer, layer**: a SASRec block is two sublayers, attention and then a feed-forward network. HSTU's paper calls its block a layer. `--blocks` counts either.
- **Pre-LN**: each sublayer reads `LayerNorm(x)` and adds its output back onto `x`. **Post-LN** normalizes after the add instead: `LayerNorm(x + sublayer(x))`.
- **d**: the embedding size (`--dim`), as in sqrt(d).
- **ReZero**: a gate on each residual branch, one learned number that starts at zero, so every block starts switched off.
- **HSTU**: Zhai et al.'s 2024 recommender block, which replaces softmax attention with SiLU attention and a gate.
- **SiLU**: `x * sigmoid(x)`, a smooth ReLU. HSTU uses it in place of softmax and as φ1.
- **φ1**: HSTU's nonlinearity on the projections before attention.
- **Relative bias**: a learned number added to each attention score, read from how many steps back an item is and how long before the prediction it happened (v7).
- **`now_ts`**: the time a prediction is made, which the time bias measures its gaps back from. The next item's timestamp in training, the time of the request when serving (v7).
- **Negatives per user / per position**: one random set of wrong items shared by every position of a user's sequence, or a fresh set at every position (v9).
- **L2 normalization and temperature**: scaling the output and item embeddings to length 1, so scores are cosine similarities, then dividing scores by a small number (the temperature) to sharpen the softmax (v9).
- **v7 + v9's recipe**: `train_v7.py`, SASRec's block with HSTU's bias, trained with v9's loss settings (`--negatives position --temperature 0.05 --l2-norm`).
- **Point**: 0.01 of HR@10 or NDCG@10, so 0.3595 against 0.3213 is 3.8 points.
- **std**: standard deviation.
- **⊙, σ**: multiplying two vectors feature by feature, and the sigmoid function.
- **Full-catalog vs sampled evaluation**: ranking the held-out item against every item, or against 100 random ones (see Reading the Metrics).
- **A10**: the 24 GB NVIDIA GPU used for the ML-20M runs, 16 blocks included.

## Reading the Metrics

**Avg loss (Sampled Softmax, or SSM, v2/v4+):** Each training step, the model sees 1 correct item and N random wrong items (256 in every version) and has to pick the right one. A model guessing uniformly across 257 candidates is right with probability 1/257, a loss of -log(1/257) ≈ 5.55. As the model learns to give the correct item more probability, the loss drops. The `~X% correct` in the training output is exp(-loss): roughly the probability the model gives the correct item among the 257 candidates.

v2, v4 and v6 write sampled softmax as explicit `exp/sum/log`, which mirrors the equation but breaks for large scores: `exp` overflows, or the probability rounds to 0 and its log is -infinity. v7+ use the stable `logsumexp` form of the same loss (`sasrec/loss.py`).

| Loss | ~P(correct) | What's happening |
|------|-------------|------------------|
| 5.5 | 0.4% | Guessing randomly |
| 3.0 | 5% | Starting to pick up signal |
| 2.0 | 14% | Learning real patterns |
| 1.0 | 37% | Strong preferences |

**Avg loss (BCE, v1/v3):** Instead of picking from a set, the model answers a yes/no question for each item: "is this the next item?" A coin flip gives 50/50 on each question, a loss of -log(0.5) ≈ 0.69. v1 adds the positive's and the negative's loss, so its chance level is 2 x 0.69 ≈ 1.39. These values can't be compared with SSM losses, since they measure different things. v3 averages the loss over the positive and its 256 negatives, so its chance level is about 0.69 and its values end much smaller (around 0.006).

**How each user's history is split.** Leave-one-out, by time. For a user who watched A, B, C, D, E and F in that order:

```
History, oldest to newest:   A   B   C   D   E   F
                             └─ training ┘   │   └─ test target
                                             └─ validation target

Training     reads A B C       predicts B C D
Validation   reads A B C D     ranks E against the catalog
Test         reads A B C D E   ranks F against the catalog
```

In training, each position predicts the next item. E is never a training target, but it is part of the history the model reads at test time. Items the user has already seen are left out of the ranking.

**Validation metrics (during training):** HR@10 and NDCG@10 on the second-to-last item of each user. v1-v3 rank it against 100 sampled negatives, which is fast but inflates the numbers: ranking 1 item out of 101 is much easier than 1 out of 26,744, and sampled metrics can even change which of two models looks better (Krichene & Rendle, KDD 2020). v4+ validate on the full catalog, the same way as test. On ML-20M, validation HR@10 runs 3 to 4 points above test, probably because the test item is one step further from the training data. The gap is steady across versions, so validation is a trustworthy guide for picking models and checkpoints.

**Test metrics (final benchmark):** HR@10 and NDCG@10 on the last item of each user, given everything before it, ranked against every item in the catalog except those already in the user's history: 3,416 items for ML-1M and 26,744 for ML-20M. This is the number to compare with published papers ([BENCHMARKS](BENCHMARKS.md#how-these-compare-with-published-results) lists what still differs). v1-v3 report sampled eval, the SASRec paper's protocol, so v1 can be checked against the paper; v4 also scores their models on the full catalog.

**HR@10 (Hit Rate):** Did the ground truth item land in the top 10? Yes = 1, no = 0, averaged across all users.

**NDCG@10 (Normalized Discounted Cumulative Gain):** Not just "did it make the top 10?" but "how high?" A hit at rank r scores 1/log2(r+1): 1.0 at rank 1, 0.63 at rank 2, 0.39 at rank 5 and 0.29 at rank 10. So moving from rank 3 to rank 1 counts far more than moving from rank 10 to rank 8, which matches how people click the first few results. An NDCG@10 of 0.22 with HR@10 around 0.37 means that when the ground truth makes the top 10, it lands around rank 2-3 on average.

**Is a gap real, or noise?** Every number in a results table is noisy in two ways. Other test users like these would give a slightly different number, and another seed trains a slightly different model. The rule these docs use: on ML-20M, a gap between two single runs counts when it is more than about 0.3 points of HR@10 or 0.2 of NDCG@10, and anything smaller is a tie. On ML-1M, with 23 times fewer users, gaps under about a point are ties. The rest of this section says where those numbers come from; on a first read you can skip to v1 and come back at v5, where the comparisons start to depend on them.

`compare.py` checks a gap between two finished runs (v6+) in five steps:

1. Rank every user's held-out item with each run's last checkpoint, as training does.
2. For each user, take the difference d between the two runs' HR@10 (1 - 1, 1 - 0, 0 - 1 or 0 - 0). Its mean is exactly the gap in the table. Both runs see the same users, so the many users both get right or both miss cancel out: a paired comparison.
3. **Test-set noise** is the standard error of that mean, std(d) / √n. With `--bootstrap`, resampling the users gives the same interval, as a check.
4. **Training noise** comes from extra seeds of one config: the standard deviation (std) of its HR@10 across seeds (`--seed-std`). Each table row is one run, so a gap between two rows carries the seed noise of both, √2 times that std.
5. We treat the two noises as independent, so their variances add: std of the gap = √(standard error² + 2 x seed std²). A run is ahead when the gap is more than 2 of those, about a 95% interval. Otherwise we call it a tie.

On ML-20M (138,493 users), test-set noise on a gap is about 0.09 points of HR@10 and 0.05 of NDCG@10. Over seeds 42-46 of two configs at 8 blocks, v9 and v7 + v9's recipe, the seed std is about 0.10 points of HR@10 and 0.06 of NDCG@10 (validation and test pooled); we use those two numbers for every config. Together, a gap between two single runs counts when it is more than about 0.33 points of HR@10 or 0.2 of NDCG@10. With k seeds of each config, compare their means: the seed term shrinks to 2 x seed std² / k, which for 5 seeds puts the bar at about 0.22 points of HR@10 and 0.13 of NDCG@10. The test-set term doesn't shrink, because every seed is scored on the same users.

```bash
uv run python compare.py checkpoints/<run A> checkpoints/<run B> --seed-std 0.10 0.06 --device cuda
```

`compare.py` reads v6+ runs, so v1-v4, on ML-1M, get a rougher rule. With 6,040 users, one run's HR@10 carries about 0.6 points of test-set noise, and the seed std over three seeds of v4 is about 0.3 ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding) has those runs). So for v1-v4 we call gaps under about a point ties.

Design decisions are judged on validation. Test only describes the gaps a table reports; nothing is picked on it. Two caveats: a seed std from 5 seeds of two configs is a rough estimate (the four groups it pools range from 0.05 to 0.15 for HR@10), and across the dozen or so comparisons in these docs, one could come out "ahead" by chance at 95%. The paired test and its bootstrap check are standard in retrieval and recommendation evaluation, and so is judging a gap against seed noise ([PAPERS](PAPERS.md#is-a-gap-real-noise-in-evaluation)).

## v1: Vanilla SASRec + BCE Loss

### Run

`uv run python data.py --dataset ml-1m` once, then `uv run python train_v1.py --device mps --epochs 200 --eval-every 20`

### Output

```text
Number Users: 6,040
Number Items: 3,416
Dataset Lengths: 6040 6040 6040
Model parameters: 211,500
Estimate batches per epoch: 47
[20:43:50] [Epoch 1/200] Avg loss: 1.1714 | Avg P(pos): 0.5850
[20:43:53] [Epoch 2/200] Avg loss: 0.9969 | Avg P(pos): 0.6705
[20:43:55] [Epoch 3/200] Avg loss: 0.9677 | Avg P(pos): 0.6778
[20:43:57] [Epoch 4/200] Avg loss: 0.9080 | Avg P(pos): 0.7052
[20:44:00] [Epoch 5/200] Avg loss: 0.8565 | Avg P(pos): 0.7262
...
[20:44:46] [Epoch 20/200] Avg loss: 0.5874 | Avg P(pos): 0.8178 | HR@10: 0.7859 NDCG@10: 0.5171
[20:45:43] [Epoch 40/200] Avg loss: 0.5102 | Avg P(pos): 0.8442 | HR@10: 0.8169 NDCG@10: 0.5634
[20:46:40] [Epoch 60/200] Avg loss: 0.4869 | Avg P(pos): 0.8520 | HR@10: 0.8290 NDCG@10: 0.5851
[20:47:36] [Epoch 80/200] Avg loss: 0.4659 | Avg P(pos): 0.8587 | HR@10: 0.8353 NDCG@10: 0.6001
[20:48:31] [Epoch 100/200] Avg loss: 0.4591 | Avg P(pos): 0.8611 | HR@10: 0.8343 NDCG@10: 0.6021
[20:49:25] [Epoch 120/200] Avg loss: 0.4438 | Avg P(pos): 0.8661 | HR@10: 0.8392 NDCG@10: 0.6067
[20:50:21] [Epoch 140/200] Avg loss: 0.4425 | Avg P(pos): 0.8666 | HR@10: 0.8432 NDCG@10: 0.6113
[20:51:16] [Epoch 160/200] Avg loss: 0.4422 | Avg P(pos): 0.8666 | HR@10: 0.8427 NDCG@10: 0.6085
[20:52:11] [Epoch 180/200] Avg loss: 0.4336 | Avg P(pos): 0.8696 | HR@10: 0.8454 NDCG@10: 0.6101
[20:53:06] [Epoch 200/200] Avg loss: 0.4281 | Avg P(pos): 0.8713 | HR@10: 0.8442 NDCG@10: 0.6139
[20:53:16] [Epochs 200] Test metrics: HR@10: 0.8214 NDCG@10: 0.5923

  Prediction demo (user 1):
    Recent history:  Bug's Life, A (1998), Antz (1998), Hunchback of Notre Dame, The (1996), Hercules (1997), Mulan (1998)
    Ground truth:    Pocahontas (1995)
    Model top-10:
       1. Lion King, The (1994)
       2. Fantasia 2000 (1999)
       3. Muppet Christmas Carol, The (1992)
       4. Prince of Egypt, The (1998)
       5. Swan Princess, The (1994)
       6. Anastasia (1997)
       7. Fantasia (1940)
       8. Nightmare Before Christmas, The (1993)
       9. Alice in Wonderland (1951)
      10. Babe (1995)
```

### Takeaway

**What we built.** A causal Transformer decoder (SASRec) trained with binary cross-entropy loss and 1 negative per positive, evaluated with leave-one-out ranking against 100 random negatives. Each position attends to the items before it and predicts the next one, so a sequence gives one training signal per position, not one per user.

**One training example, from real data.** User 1, the user in the demo above, has 51 training items in ML-1M. v1 reads the last 199 items of a history; here the window is 8 so it fits on the page. `sample_batch` cuts the end of user 1's history into 7 positions, each with one random negative (seed 42):

| Position | Has read, oldest to newest | Positive: the next item | Negative: one random item |
|----------|----------------------------|-------------------------|---------------------------|
| 1 | Tarzan | A Close Shave | The Conversation |
| 2 | Tarzan, A Close Shave | Aladdin | Double Team |
| 3 | Tarzan, A Close Shave, Aladdin | Toy Story | Microcosmos |
| 4 | ... Toy Story | A Bug's Life | Ghost |
| 5 | ... A Bug's Life | Antz | Under Capricorn |
| 6 | ... Antz | The Hunchback of Notre Dame | Peter Pan |
| 7 | ... The Hunchback of Notre Dame | Hercules | Lethal Weapon 3 |

Position 3 has read Tarzan, A Close Shave and Aladdin, and nothing after them, and is trained to score Toy Story above Ghost. One sequence gives seven training signals. The next two items, Mulan and Pocahontas, are user 1's validation and test items and never appear as targets. A negative is only an item outside the user's training history, not one they dislike: Peter Pan would fit user 1's history well. Most random items are as easy to rule out as Lethal Weapon 3 after a row of animated films, which is the weakness at the end of this section.

**Where in the code.** `train_v1.py` reads top to bottom, but this order follows the data: `sample_batch` (how a history becomes inputs, targets and negatives), `SASRec.forward` (embeddings, the attention mask, the blocks), `SASRec.predict` and the loss in `main`, then `evaluate`.

**It reproduces the paper.** v1 uses the paper's settings for ML-1M (embedding size 50, 2 blocks, 1 head, dropout 0.2, Adam at learning rate 0.001, batches of 128) and its evaluation, and comes within a point of its numbers: test HR@10 0.8214 and NDCG@10 0.5923 in the run above (a MacBook GPU, commit `2597319`; 0.8192 and 0.5887 on a Modal A10), against 0.8245 and 0.5905 in the paper (Table III).

**What the metrics mean.** Validation HR@10 = 0.84 means that for 84% of users, the model ranked the actual next item in the top 10 of 101 candidates. NDCG@10 = 0.61 means that when it did, the item tended to land in the first two or three positions, not at position 10.

**The starting weights matter more than they look.** `init_weights` starts the model the way the code released with the paper does ("the authors' code" from here on): Glorot uniform for every weight (Glorot & Bengio 2010), zero biases, and item embeddings multiplied by sqrt(d) going in. The paper doesn't mention any of this, and the model trains without it. But PyTorch's default for an embedding table is N(0, 1), about 40 times larger than the item table here (std 0.024). With PyTorch's defaults the same model ends more than 8 points lower, at test HR@10 0.7338 and NDCG@10 0.4735 (`train_v1.py` at commit `d9774e5`, which set no init). For its first 40 epochs it also sits at a validation HR@10 of 0.43 to 0.44, about what ranking by popularity scores (0.43 in the paper's Table III), before it starts using the sequence. The likely cause is the optimizer, not the model: Adam moves a weight by at most about the learning rate per step, so a table that starts 40 times larger takes 40 times as long to change by the same proportion ([DETAILS](DETAILS.md#why-embedding-tables-start-small) tests this on v4).

**Padding is left out of everything.** The model reads the last 199 items of each user. A user with fewer gets item 0 in front of their sequence, so every row of a batch has the same length. That filler isn't something the user did, so it is left out three ways: its embedding is zero, the loss skips it as a target, and no item attends to it. The paper's attention formula hides only later positions; the authors' code hides padding too, and v1 follows the code. Every position still attends to itself, so a padding position has something to attend to: itself and nothing else (`SASRec.forward` draws the mask). On ML-1M this doesn't move the accuracy. With padding left visible (`train_v1.py` at commit `637b8c1`, the same seed on the same MacBook), test HR@10 is 0.8219 against 100 sampled items and 0.2404 against the full catalog; with it hidden, 0.8194 and 0.2369, a tie on 6,040 users. (Runs on a MacBook GPU aren't bit-for-bit repeatable: the run above, from the same code, gives 0.8214.)

Here is the mask for a window of 5, as if user 1 had rated only Antz, The Hunchback of Notre Dame and Hercules. Each row is a position reading; each column is a position it may read (✓) or not (·):

```
reads →        pad   pad   Antz   Hunchback   Hercules
pad             ✓     ·     ·        ·           ·        padding: itself only
pad             ·     ✓     ·        ·           ·        padding: itself only
Antz            ·     ·     ✓        ·           ·
Hunchback       ·     ·     ✓        ✓           ·
Hercules        ·     ·     ✓        ✓           ✓
```

Everything above the diagonal is hidden because it is the future: the causal mask. The padding columns are hidden because they aren't the user's. The diagonal stays, so a padding row still has one position to attend to.

**What's wrong: overconfidence.** BCE treats each item as its own yes/no question, "is this the next item?", and with one negative it only has to tell the true item from one random item. That is easy, so the model learns to say yes freely. Avg P(pos), averaged over real targets, ends at 0.87: the model is 87% sure the true item is next, though it is one of 3,416 candidates and a guess would be right about 0.03% of the time (1 in 3,416). With so little to tell apart, it can score many items about as high as the true one. v2 puts the true item up against 256 negatives at once.

## v2: Sampled Softmax Loss

### Run

`uv run python train_v2.py --device mps --epochs 200 --eval-every 20`

### Output

```text
Number Users: 6,040
Number Items: 3,416
Dataset Lengths: 6040 6040 6040
Model parameters: 211,500
Estimate batches per epoch: 47
[20:53:19] [Epoch 1/200] Avg loss: 5.0504 (~0.6% correct)
[20:53:21] [Epoch 2/200] Avg loss: 4.6537 (~1.0% correct)
[20:53:22] [Epoch 3/200] Avg loss: 4.5223 (~1.1% correct)
[20:53:24] [Epoch 4/200] Avg loss: 4.2897 (~1.4% correct)
[20:53:25] [Epoch 5/200] Avg loss: 4.1063 (~1.6% correct)
...
[20:53:59] [Epoch 20/200] Avg loss: 3.1267 (~4.4% correct) | HR@10: 0.8007 NDCG@10: 0.5694
[20:54:41] [Epoch 40/200] Avg loss: 2.8763 (~5.6% correct) | HR@10: 0.8248 NDCG@10: 0.6134
[20:55:25] [Epoch 60/200] Avg loss: 2.7761 (~6.2% correct) | HR@10: 0.8379 NDCG@10: 0.6214
[20:56:08] [Epoch 80/200] Avg loss: 2.7319 (~6.5% correct) | HR@10: 0.8409 NDCG@10: 0.6298
[20:56:50] [Epoch 100/200] Avg loss: 2.7006 (~6.7% correct) | HR@10: 0.8373 NDCG@10: 0.6298
[20:57:32] [Epoch 120/200] Avg loss: 2.6499 (~7.1% correct) | HR@10: 0.8429 NDCG@10: 0.6341
[20:58:14] [Epoch 140/200] Avg loss: 2.6574 (~7.0% correct) | HR@10: 0.8510 NDCG@10: 0.6415
[20:58:57] [Epoch 160/200] Avg loss: 2.6534 (~7.0% correct) | HR@10: 0.8464 NDCG@10: 0.6381
[20:59:43] [Epoch 180/200] Avg loss: 2.6249 (~7.2% correct) | HR@10: 0.8480 NDCG@10: 0.6421
[21:00:24] [Epoch 200/200] Avg loss: 2.6407 (~7.1% correct) | HR@10: 0.8498 NDCG@10: 0.6401
[21:00:34] [Epochs 200] Test metrics: HR@10: 0.8219 NDCG@10: 0.6201

  Prediction demo (user 1):
    Recent history:  Bug's Life, A (1998), Antz (1998), Hunchback of Notre Dame, The (1996), Hercules (1997), Mulan (1998)
    Ground truth:    Pocahontas (1995)
    Model top-10:
       1. Lion King, The (1994)
       2. Anastasia (1997)
       3. Prince of Egypt, The (1998)
       4. Little Mermaid, The (1989)
       5. Charlotte's Web (1973)
       6. Rescuers Down Under, The (1990)
       7. 101 Dalmatians (1961)
       8. Alice in Wonderland (1951)
       9. Balto (1995)
      10. Swan Princess, The (1994)
```

### Takeaway

**What we changed.** The loss, and with it the negatives: each positive now faces 256 of them, where v1 has one. The model is the same as v1's, except that v1's `predict()` helper is gone, because scoring now happens in the training loop. The changes are in three places: `sample_batch` returns negatives shared by all of a user's positions, shape (batch, num_negs), instead of one per position, shape (batch, seq_len), and draws them with NumPy, with replacement; a matmul scores every position against every negative; and sampled softmax replaces BCE.

**What sampled softmax does differently.** Instead of a separate yes/no question for each candidate (BCE), sampled softmax asks "which of these 257 items is the correct next one?" The positive competes against 256 negatives in one softmax. The probabilities must sum to 1, so the model can't say yes to everything: pushing one item up pushes the others down.

A small example, with three candidates and made-up scores:

| | Positive | Negative 1 | Negative 2 |
|---|---|---|---|
| Score | 3.0 | 2.0 | 2.0 |
| BCE: sigmoid(score), each item on its own | 0.95 | 0.88 | 0.88 |
| Softmax: each item's share of 1 | 0.58 | 0.21 | 0.21 |
| BCE with every score 2 higher | 0.99 | 0.98 | 0.98 |
| Softmax with every score 2 higher | 0.58 | 0.21 | 0.21 |

BCE says yes to all three. Raising every score makes it surer of all of them, and only its negative terms push back. Softmax doesn't move when every score rises by the same amount: only the gaps between scores count, so the only way to raise the positive's share is to score it further above the negatives.

**Why the loss doesn't go to zero.** v2's loss drops from 5.05 to 2.64 and is nearly flat by the end, well below chance (5.55). It can't reach zero, because picking the one true item out of 257 is genuinely uncertain.

**What improved: where the right item lands.** v1 already puts the ground truth in the top 10 of its 101 candidates for 84% of users, and v2 barely moves that: HR@10 is 0.85 on validation and the same 0.82 on test. What moves is where in the top 10 the item lands: NDCG@10 gains 2.6 points on validation and 2.8 on test. Ranking against 100 random items hides most of the change, though: against the whole catalog, v2 is 6 points of HR@10 ahead of v1 (v4).

**Why shared negatives work.** Each user's 256 negatives are reused across all 199 positions in their sequence. An unseen item is unseen at every position, so there's no need for different negatives per position. (One exception comes later: HSTU's training recipe in v9 does better with a fresh set at every position.) v2 trains no slower than v1 (about 7 minutes against 9 on a MacBook GPU) while scoring 256x more candidates.

**Why 256 negatives, here and in every later version.** Each paper picked its own number:

| Paper | Negatives for each positive |
|-------|-----------------------------|
| SASRec (Kang & McAuley 2018), v1's paper | 1 |
| Klenitskiy & Vasilev (2023), v2's | 3,000 in its results; it calls about 1,000 a good option |
| gSASRec (Petrov & Macdonald 2023), v3's | 256 on ML-1M |
| eSASRec (Tikhonovich et al. 2025) | 256 on ML-20M |
| HSTU (Zhai et al. 2024), v8-v10's | 128 on ML-1M and ML-20M |

v1 keeps its paper's one negative. From v2 to v10 we use 256, whatever the version's own paper used. The number moves the metrics by itself, so if it changed between versions, part of a version's gain would come from the extra negatives and not from the change it teaches. HSTU's paper holds the number constant across the methods it compares for the same reason (its Appendix D). 256 is gSASRec's number on ML-1M and eSASRec's on ML-20M, and every version still fits on one A10 with it, 16 blocks included, even once v9 draws a fresh set at every position ([DETAILS](DETAILS.md#memory-of-per-position-negatives)).

That leaves two known gaps to the papers. HSTU's 128 would cost v9 about a point on ML-20M (v9). And v2 would score a little higher with its own paper's 3,000:

| `train_v2.py` on ML-1M | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 |
|------------------------|-----------|-------------|------------|--------------|
| `--num-negatives 128` | 0.3096 | 0.1736 | 0.2959 | 0.1655 |
| 256, the default | 0.3161 | 0.1770 | 0.2992 | 0.1713 |
| `--num-negatives 3000` | 0.3280 | 0.1878 | 0.3098 | 0.1795 |

These are ranked against the full catalog, which v4 introduces, with the script printed there (200 epochs, seed 42, on a Modal A10 with `--device cuda`, commit `2597319`; the 256 row is v2's row in v4's table). 128 is 0.3 to 0.7 points of HR@10 below 256, a tie. 3,000 is 1.1 to 1.2 points above 256, at the edge of what one run of each can show on 6,040 users, and close to what the paper reports for it (0.3159 and 0.1857 on test). More negatives seem to help, slowly.

**What's still wrong.** Sampled softmax with 256 negatives is better than BCE with 1, but it only approximates a softmax over the full catalog: each step sees 256/3,415 ≈ 7.5% of the items. Petrov & Macdonald (2023) showed that even sampled softmax is somewhat overconfident: its predicted probabilities run higher than the true ones. v3's gBCE goes back to BCE and corrects the overconfidence directly. v3 also answers a question v2 leaves open, since v2 changed two things at once: did the softmax help, or the 256 negatives?

## v3: Generalized BCE Loss

### Run

`uv run python train_v3.py --device mps --epochs 200 --eval-every 20`

### Output

```text
Number Users: 6,040
Number Items: 3,416
Dataset Lengths: 6040 6040 6040
Model parameters: 211,500
Estimate batches per epoch: 47
[21:00:37] [Epoch 1/200] Avg loss: 0.3601 | Avg P(pos): 0.3129
[21:00:39] [Epoch 2/200] Avg loss: 0.0676 | Avg P(pos): 0.0787
[21:00:41] [Epoch 3/200] Avg loss: 0.0260 | Avg P(pos): 0.0288
[21:00:44] [Epoch 4/200] Avg loss: 0.0153 | Avg P(pos): 0.0147
[21:00:46] [Epoch 5/200] Avg loss: 0.0113 | Avg P(pos): 0.0090
...
[21:01:25] [Epoch 20/200] Avg loss: 0.0079 | Avg P(pos): 0.0077 | HR@10: 0.5230 NDCG@10: 0.2924
[21:02:15] [Epoch 40/200] Avg loss: 0.0065 | Avg P(pos): 0.0409 | HR@10: 0.7828 NDCG@10: 0.5417
[21:03:04] [Epoch 60/200] Avg loss: 0.0061 | Avg P(pos): 0.0583 | HR@10: 0.8132 NDCG@10: 0.5925
[21:03:53] [Epoch 80/200] Avg loss: 0.0060 | Avg P(pos): 0.0672 | HR@10: 0.8265 NDCG@10: 0.6120
[21:04:41] [Epoch 100/200] Avg loss: 0.0059 | Avg P(pos): 0.0713 | HR@10: 0.8293 NDCG@10: 0.6187
[21:05:29] [Epoch 120/200] Avg loss: 0.0058 | Avg P(pos): 0.0765 | HR@10: 0.8344 NDCG@10: 0.6260
[21:06:17] [Epoch 140/200] Avg loss: 0.0058 | Avg P(pos): 0.0779 | HR@10: 0.8411 NDCG@10: 0.6318
[21:07:05] [Epoch 160/200] Avg loss: 0.0058 | Avg P(pos): 0.0792 | HR@10: 0.8440 NDCG@10: 0.6320
[21:07:52] [Epoch 180/200] Avg loss: 0.0057 | Avg P(pos): 0.0820 | HR@10: 0.8406 NDCG@10: 0.6368
[21:08:40] [Epoch 200/200] Avg loss: 0.0057 | Avg P(pos): 0.0817 | HR@10: 0.8434 NDCG@10: 0.6350
[21:08:49] [Epochs 200] Test metrics: HR@10: 0.8121 NDCG@10: 0.6090

  Prediction demo (user 1):
    Recent history:  Bug's Life, A (1998), Antz (1998), Hunchback of Notre Dame, The (1996), Hercules (1997), Mulan (1998)
    Ground truth:    Pocahontas (1995)
    Model top-10:
       1. Lion King, The (1994)
       2. Anastasia (1997)
       3. Iron Giant, The (1999)
       4. Prince of Egypt, The (1998)
       5. Balto (1995)
       6. Rescuers Down Under, The (1990)
       7. Pocahontas (1995) <- hit
       8. 101 Dalmatians (1961)
       9. Parent Trap, The (1998)
      10. Stuart Little (1999)
```

### Takeaway

**What we changed.** Only the loss, again. The model is the same as in v1 and v2, and v3 samples 256 negatives per user as v2 does. It also keeps their init, the SASRec authors', rather than the defaults of gSASRec's PyTorch code (PyTorch's N(0, 1) embedding tables, no sqrt(d) scale, and a separate table for scoring items), so v2 to v3 changes only the loss. Sampled softmax is replaced with generalized binary cross-entropy (gBCE), which goes back to BCE's yes/no question for each item, then corrects BCE's overconfidence with one calibration parameter, `t`.

**What gBCE does differently.** With 256 sampled negatives, the model sees only α = 256/3,415 ≈ 7.5% of the items it should be ranked against. BCE trained this way learns probabilities that are far too high, because it has no idea how many items it never saw. gBCE fixes this by raising the positive's predicted probability to a power β, which is the same as multiplying the positive term by β: `-log(P^β) = β · -log(P)`. β comes from `t` and the sampling rate: `β = α · (t · (1 - 1/α) + 1/α)`. With `t = 0`, β = 1 and gBCE is plain BCE. With `t = 1`, β = α and the correction is complete. The paper's value for ML-1M, `t = 0.75`, gives β ≈ 0.31 here. As in the gSASRec authors' PyTorch code, the loss is the average of the positive term and the 256 negative terms.

**With the same 256 negatives, the three losses rank alike.** v2 changed the loss and the number of negatives together. `train_v3.py --t 0` is plain BCE with v3's 256 negatives, which separates the two:

| Loss (ML-1M, 200 epochs, MacBook GPU, commit `2597319`) | Negatives | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 |
|--------------------------|-----------|-----------|-------------|------------|--------------|
| v1: BCE | 1 | 0.8442 | 0.6139 | 0.8214 | 0.5923 |
| v2: sampled softmax | 256 | 0.8498 | 0.6401 | 0.8219 | 0.6201 |
| plain BCE (`--t 0`, β = 1) | 256 | 0.8424 | 0.6349 | 0.8147 | 0.6107 |
| **v3: gBCE (`t = 0.75`, β ≈ 0.31)** | **256** | **0.8434** | **0.6350** | **0.8121** | **0.6090** |

Against 100 random items, HR@10 doesn't tell the four apart: they are within a point of each other. NDCG@10 does. The three losses with 256 negatives are 1.7 to 2.8 points ahead of v1 and within about a point of each other, a tie on 6,040 users. So most of what v2 gained over v1 came from the 256 negatives, not the softmax. Petrov & Macdonald report the same on ML-1M: with 256 negatives, 7.5% of the catalog, BCE, gBCE and sampled softmax reach a similar NDCG@10, and gBCE's advantage shows with few negatives (their Section 6.2.4). v4 scores these models against the full catalog, where the gap to v1 is much larger.

**gBCE starts more slowly.** β < 1 shrinks the positive's share of the gradient, and the model takes longer to start using the sequence: at epoch 20, v3's validation HR@10 is 0.52, against 0.61 for plain BCE and 0.80 for sampled softmax. By epoch 200 it has caught up with plain BCE.

**`t` and the number of negatives work together.** α is the fraction of negatives sampled, so the correction depends on both knobs. With all 3,415 negatives, α = 1 and β = 1 for any `t`: there is nothing to correct. With a single negative and `t = 0.75`, β ≈ 0.25. `num_negatives` sets how big the gap is; `t` sets how much of it to close.

**What calibration buys, and what it doesn't.** gBCE's benefit is in the probability values themselves, which matter when you use a score as a probability, for example multiplying P(purchase) by price to estimate revenue. HR@10 and NDCG@10 only see the order of the scores, so they can't show it. `Avg P(pos)` does move: over real targets at 200 epochs it is 0.082 for gBCE and 0.18 for plain BCE, both with 256 negatives, against 0.87 for v1 with one. More negatives already pull the probabilities down, and gBCE pulls them further. Lower isn't automatically better calibrated, though: calibration compares each probability with how often the item really is next, which the paper measures against the full catalog and this repo doesn't compute.

**Which loss to carry forward.** With 256 negatives, the choice changes little here. Sampled softmax is the simplest of the three (no `t` to set) and what HSTU and eSASRec train with, so v4+ use it. gBCE is the one to reach for when a score has to work as a probability, or when only a few negatives fit in memory.

**What we learned about the loss.** v1-v3 hold the architecture fixed and change only the training signal. On ML-1M, the number of negatives is what moves the metrics: with 256 in place of 1, full-catalog HR@10 rises by about 6 points, whichever of the three losses uses them (v4 has the table). This matches Klenitskiy & Vasilev's 2023 finding that the loss, not attention, held SASRec back, and Petrov & Macdonald's that with enough negatives the three losses come out alike. Later versions show the architecture still has room: depth in v5, and a relative bias in v7.

## v4: Implementation Refinements

### Run

`uv run python train_v4.py --device mps`

### Takeaway

**Why.** v1-v3 keep the SASRec paper's model and its sampled evaluation, so that v1 can be checked against the paper. Before scaling up, v4 moves to the setup the rest of the curriculum uses: every item ranked, checkpoints that survive an interruption, and embeddings that start the same way on any dataset.

**What changed.** Same sampled softmax loss as v2, plus five implementation refinements, full-catalog evaluation and resumable checkpoints. v4 is the last single-file version: v5 runs this same script, and v6+ import a shared `sasrec/` package.

**Results on ML-1M, against the full catalog (200 epochs, dim 50, 2 blocks, 1 head, seed 42, on a Modal A10 with `--device cuda`; commit `2597319`):**

| Version | Loss | Negatives | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 |
|---------|------|-----------|-----------|-------------|------------|--------------|
| v1* | BCE | 1 | 0.2531 | 0.1329 | 0.2374 | 0.1249 |
| v2* | sampled softmax | 256 | 0.3161 | 0.1770 | 0.2992 | 0.1713 |
| `train_v3.py --t 0`* | BCE | 256 | 0.3156 | 0.1743 | 0.3010 | 0.1705 |
| v3* | gBCE | 256 | 0.3121 | 0.1745 | 0.2927 | 0.1668 |
| **v4** | **sampled softmax** | **256** | **0.3096** | **0.1740** | **0.2954** | **0.1654** |

\*`train_v1.py` to `train_v3.py` themselves rank against 100 sampled items. To put every version on one metric, each was trained as is, then scored with v4's `evaluate` function, which takes the model unchanged:

<details>
<summary>The script that produced the v1-v3 rows</summary>

```python
# Save as full_catalog.py in the repo root. It runs train_v1.py, train_v2.py or train_v3.py as it is, then scores
# the trained model against the full catalog, e.g.: uv run python full_catalog.py train_v2 --device cuda
import importlib
import sys

import torch

import train_v4

script = importlib.import_module(sys.argv.pop(1))  # train_v1, train_v2 or train_v3; what follows are its own arguments


def score_on_full_catalog(user, model, user_train, user_valid, user_test, num_items, max_len, device, titles):
    with torch.no_grad():
        for mode in ("valid", "test"):
            hr, ndcg = train_v4.evaluate(
                model.eval(), user_train, user_valid, user_test, len(user_train), num_items, max_len, device, mode=mode
            )
            print(f"full catalog, {mode}: HR@10 {hr:.4f} NDCG@10 {ndcg:.4f}")


# Each script's main() calls demo() with the trained model when it finishes, as long as data.py wrote the
# movie titles (it does for both MovieLens datasets).
script.demo = score_on_full_catalog
script.main()
```

</details>

**The refinements don't change the accuracy.** v4 trains with v2's loss and negatives and ends within 0.7 points of it on every metric. On 6,040 users a single HR@10 carries about 0.6 points of test-set noise, so that is a tie. So are the four rows with 256 negatives, all within a point of each other. What stands apart is v1, 6 points of HR@10 behind with its one negative.

**What sampled evaluation hides.** Ranked against 101 items, v2's validation HR@10 is 0.85 in these A10 runs, as on the Mac in v2. Against all 3,416 items, the same model's is 0.32. Only the full-catalog number says how often the right movie would make a real top 10. Sampled evaluation also squeezes models together: v1 and v2 are 0.6 points of HR@10 apart on it (0.8444 and 0.8505) and 6 points apart here.

**Against published numbers.** Petrov & Macdonald (2023) score the same 3,416-item ML-1M against the full catalog (their Table 3). Their SASRec with BCE and one negative reaches 0.247 on HR@10 (which they call Recall@10) and 0.131 on NDCG@10; v1's test numbers are 0.2374 and 0.1249. Their gSASRec reaches 0.300 and 0.176, and v3's are 0.2927 and 0.1668. Their setup differs from ours in three ways: they train until validation stops improving for 200 epochs (v3 at 400 epochs scores 0.3008 and 0.1725, same commit), their released configs use 128 dimensions and dropout 0.5 where v3 has 50 and 0.2, and they hold the validation item out for only 512 users, so the other users' second-to-last item is trained on. Zhai et al. (2024) report SASRec on ML-1M at HR@10 0.2853 and NDCG@10 0.1603 with full-catalog eval. Our v4 is higher (0.2954), but the numbers aren't directly comparable: our ML-1M drops items with fewer than 5 ratings (3,416 items), and theirs keeps the full catalog (3,706 items).

**What the refinements do:**

- **HSTU's embedding init.** v1-v3 start every weight with Glorot uniform, the default of TensorFlow, which the authors' code runs on. For an embedding table its std depends on the catalog size: 0.024 for the items on ML-1M, 0.0086 on ML-20M. From v4 on, the item embeddings start the way HSTU's do, from a normal with std 0.02 cut at 2 std (0.018 after the cut), the same on every dataset, and the position embeddings from Xavier normal. The item embeddings are still multiplied by sqrt(d) going in, as in v1-v3 and HSTU, and the linear layers keep v1-v3's Glorot uniform. So from v4 on, SASRec and HSTU (v8) start their embeddings the same way, and v8 changes the layer and little else (v8 lists the rest). On ML-1M this doesn't move the accuracy, since v4 as a whole ties v2.
- **Reversed positional embeddings** number positions back from the prediction, so index 0 is always the most recent item. Huang (2025, arxiv: 2504.09596) argues positions should count back from the item being predicted, and reversing the window does that for the last position. Here it changes nothing: every sequence is left-padded to the same length, so forward numbering already puts the prediction in a fixed position, and the two orders are the same table with its rows relabeled. Reversal matters when sequence lengths vary, as with right padding.
- **Attention weight dropout** is new in v4. v1-v3 apply dropout only where the paper's formula does; standard Transformer implementations (e.g. tensor2tensor) and the SASRec authors' code also apply it to the attention weights after softmax.
- **Two cleanups:** the causal mask is built once as a registered buffer instead of every forward pass, and the feed-forward activation and hidden size are configurable.

**One more detail, kept from v1: how each block is wired.** Every version uses pre-LN blocks: each sublayer (attention, then the feed-forward network) reads `LayerNorm(x)`, and its output is added back onto `x` itself. That is the formula in the SASRec paper, but the authors' released code ([kang205/SASRec](https://github.com/kang205/SASRec)) wires it differently in two places, shown dotted below.

```mermaid
flowchart LR
  subgraph P["pre-LN: the paper's formula, and v1+"]
    direction TB
    px["x"] --> pln["LayerNorm"]
    pln -->|"Q, K, V"| pattn["Attention"]
    pattn --> padd(("+"))
    px -->|"residual: x"| padd
  end
  subgraph O["the authors' released code"]
    direction TB
    ox["x"] --> oln["LayerNorm"]
    oln -->|"Q"| oattn["Attention"]
    ox -.->|"K, V: raw x"| oattn
    oattn --> oadd(("+"))
    oln -.->|"residual: LayerNorm(x)"| oadd
  end
```

The diagram shows the attention half of a block; the feed-forward half repeats the same residual pattern. Two `train_v4.py` flags each flip one of the dotted wires:

- `--attention-block-residual-from`: what each sublayer's output is added back onto, `input` (`x`, the default) or `normed` (`LayerNorm(x)`).
- `--attention-block-kv-from`: what attention's keys and values read, `normed` (`LayerNorm(x)`, like the queries, the default) or `input` (`x`).

Flip both and you have the authors' code. At v4's 2 blocks the choice hardly matters. With more blocks it decides whether depth works at all, as v5 shows.

**Why the code and the paper differ.** The authors' attention and feed-forward functions come from an earlier TensorFlow Transformer ([Kyubyong/transformer](https://github.com/kyubyong/transformer)). That Transformer was post-LN, with the residual add and the LayerNorm inside each function. The SASRec code comments out the inner LayerNorm and normalizes the queries before the call instead. The residual add stayed inside, so it now adds back the normalized queries, while the keys and values, passed in separately, stay unnormalized. That looks like a side effect of moving the LayerNorm rather than a design choice, but the authors haven't said.

Others have noticed. [pmixer/SASRec.pytorch#47](https://github.com/pmixer/SASRec.pytorch/issues/47) (2025) points out the mismatch, and that port has used standard LayerNorm since; they compared at 2 and 3 blocks, where the wirings are close. Many ports still copy the original wiring, among them the default SASRec layer of RecTools (the open-source library eSASRec's code runs on), the code behind gSASRec, and the SASRec baseline in HSTU's released code. Guo et al. (2024) found that SASRec's residual pattern is part of why it doesn't scale with depth. As far as we found, nobody had traced that to the mismatch between the released code and the paper's formula, or shown that either wire alone collapses the model, which v5 does.

**The lesson.** v4's refinements are neutral on ML-1M: same loss, same negatives, same result as v2. The details that move the numbers are elsewhere: the starting weights, which the paper never mentions and which are worth more than 8 points of HR@10 to v1, and the block wiring, which v5 tests at depth. D'Ercoli et al. (2025), re-implementing SASRec and a successor on one codebase, also suspect implementation details behind gaps between papers.

## v5: Scaling to ML-20M

### Run

`bash train_v5.sh cuda`

This preprocesses ML-20M and runs everything below in one pass, about 45 A10-hours in all: first three 3-epoch runs at 8 blocks that test each wire on its own (about 15 minutes each), then the pre-LN block and the SASRec authors' block (the wiring in the code released with the paper, v4) at 2, 4, 8 and 16 blocks, 100 epochs each, shallow depths first.

### Takeaway

**Why.** ML-1M is small enough to train on a laptop, and too small to tell good models apart: v2, v3 and v4 all tie on it. ML-20M is the benchmark HSTU and eSASRec report on, and it is large enough for depth to matter.

**What changed.** No new code. v5 runs `train_v4.py` at 2, 4, 8 and 16 attention blocks on a much larger dataset, with both block wirings from v4. Two things scale up at once: the data, from ML-1M (6K users, 3.4K items) to ML-20M (138K users, 27K items), and the model, from dim=50 to dim=256 with 8 attention heads. The catalog, embedding size (256), sequence length (200) and batch size (128) match Zhai et al.'s (2024) ML-20M setup.

**Results on ML-20M (100 epochs, dim 256, 8 heads, batches of 128, seed 42, full-catalog eval, one A10 GPU; commit `2597319`, as are the two tables after this one):**

| Blocks | Params | Val HR@10 | Test HR@10 | Test NDCG@10 | Time/epoch |
|--------|--------|-----------|------------|--------------|------------|
| 2 | 7.7M | 0.3167 | 0.2849 | 0.1630 | ~65s |
| 4 | 8.5M | 0.3363 | 0.3053 | 0.1774 | ~116s |
| 8 | 10.1M | 0.3533 | 0.3201 | 0.1886 | ~214s |
| 16 | 13.2M | 0.3634 | 0.3274 | 0.1942 | ~411s |

**Depth pays off, with diminishing returns.** Every step up in depth helps: from 2 to 16 blocks, test HR@10 rises 4.3 points (+15%) and NDCG@10 3.1 (+19%). But each doubling costs nearly 2x the training time for a smaller gain: 2.0 points from 2 to 4 blocks, 1.5 from 4 to 8 and 0.7 from 8 to 16, while 16 blocks take 6.3x the time of 2. v6 adds a gate that lets a stack of any depth start as a pass-through.

**Depth only pays off with pre-LN wiring.** Three papers report plain SASRec collapsing when it gets deep: Guo et al. (2024) from 4 blocks on ML-20M, FuXi-α (Ye et al. 2025, from the same group) at 8 blocks, where it scores HR@10 0.0412, and eSASRec (Tikhonovich et al., 2025), whose 8-block SASRec baseline scores 0.0465. eSASRec's baseline runs on RecTools' port of the SASRec authors' code, which is wired differently from ours (see v4). Guo et al. say their SASRec "applies [the residual connection] after layer normalization", which matches the SASRec authors' code. Guo et al.'s repository has no code, but FuXi-α's does, and it reports the same 2-block SASRec numbers: its SASRec is the baseline from HSTU's released code, where the queries read `LayerNorm(x)`, the keys and values read `x`, and the residual adds onto the normalized tensor. That is the authors' wiring, so Guo et al. very likely ran it too, though they don't say which code they used. Running the same sweep with both wiring flags flipped reproduces the collapse:

| Blocks | Pre-LN (v5) Test HR@10 | Pre-LN NDCG@10 | Authors' code Test HR@10 | Authors' code NDCG@10 |
|--------|------------|--------------|------------|--------------|
| 2 | 0.2849 | 0.1630 | 0.2737 | 0.1544 |
| 4 | 0.3053 | 0.1774 | 0.2914 | 0.1680 |
| 8 | 0.3201 | 0.1886 | **0.0303** | **0.0144** |
| 16 | 0.3274 | 0.1942 | **0.0328** | **0.0152** |

At 2 and 4 blocks the authors' wiring trains, 1.1 and 1.4 points of HR@10 behind pre-LN, and from 8 blocks it stops improving early. Its training loss sits at about 3.0 from the third epoch to the last, below chance (5.55) but far above pre-LN's 1.50 after 3 epochs, and validation agrees. Its 8-block HR@10 (0.0303) is collapsed like the 0.0465 of eSASRec's SASRec baseline and FuXi-α's 0.0412, so those collapses very likely come from the block wiring, not from SASRec itself ([the investigation](https://github.com/eifuentes/nanoSASRec/issues/32)). The 4-block row has a published counterpart too: the SASRec baseline in Zhai et al. (2024) is 4 blocks of this wiring in their released code, and scores 0.2906 where ours scores 0.2914. Their protocol differs from ours in several ways ([BENCHMARKS](BENCHMARKS.md#how-these-compare-with-published-results)), so the match is partly luck, but the pre-LN block is 1.4 points above both.

**Either change alone is enough to collapse.** Because the collapse shows from the first epoch, 3 epochs at 8 blocks are enough to test each change on its own:

| 8 blocks, after 3 epochs | Training loss | Val HR@10 |
|--------------------------|---------------|-----------|
| Pre-LN | 1.50 | 0.2177 |
| Residual from `LayerNorm(x)` only (`--attention-block-residual-from normed`) | 3.03 | 0.0338 |
| Keys and values from `x` only (`--attention-block-kv-from input`) | 3.08 | 0.0416 |

These are one seed each, but the gaps, about 0.22 against 0.04, are far beyond the seed-to-seed spread. Guo et al. see the collapse from 4 blocks; here, at 4, the authors' wiring still trains, 1.4 points behind. If they ran the code above with its ML-20M settings, their loss differs from v5's (128 negatives, L2 normalization and a temperature of 0.05); we haven't tested whether that explains the difference. Their fix, the residual pattern used in Llama, moves the residual back onto `x` and recovers part of the lost accuracy (HR@10 0.138 at 8 blocks against 0.033), which fits the keys-and-values change collapsing on its own here. v6 shows a fix that also gets the authors' wiring through the first epochs.

## v6: Gated Residuals

### Run

`uv run python data.py --dataset ml-20m` once, if v5 hasn't already, then `uv run python train_v6.py --device cuda`

### Takeaway

v6 is the first version to import the shared `sasrec/` package. The package keeps only the pre-LN wiring, the one that scales in v5; v4's wiring flags stay in `train_v4.py`. From v6 on, matrix multiplies on CUDA run in TF32, as in HSTU's ML-20M setup ([DETAILS](DETAILS.md#tf32)); `--no-tf32` turns it off.

**The problem with stacking blocks.** Each attention block adds its output back to a residual stream that flows through the whole model. Before training, every block is a random transformation, and each one adds its output to the stream before it has learned anything useful. With 2 blocks this hardly matters. With 8 or 16, the item embeddings that the stream starts from can be outweighed by noise, and early training goes into sorting that out. With the wrong wiring, it never does (v5).

**ReZero's fix is simple.** Scale each sublayer's output (attention and feed-forward) by its own learnable scalar, initialized to zero (`AttentionBlock` in `sasrec/model/sasrec.py`). At the start of training every block is switched off, so the residual stream is just the item embeddings. As training goes on, each scalar grows from zero, turning its block on as it learns something worth adding. Total cost: 16 extra parameters for 8 blocks.

**Gate or no gate.** The only difference between v5 and v6 is a gate between a sublayer's output and the add:

```mermaid
flowchart LR
  subgraph N["no gate (v5): x + F(LayerNorm(x))"]
    direction TB
    nx["x"] --> nln["LayerNorm"] --> nf["F: attention or feed-forward"] --> nadd(("+"))
    nx -->|"residual"| nadd
  end
  subgraph R["ReZero (v6): x + α · F(LayerNorm(x))"]
    direction TB
    rx["x"] --> rln["LayerNorm"] --> rf["F: attention or feed-forward"] --> ra["multiply by α, starts at 0"] --> radd(("+"))
    rx -->|"residual"| radd
  end
```

**What each block does before any training.** How far each of the 8 blocks moves the stream at initialization, as a multiple of the stream's own size (0 means the block passes its input through unchanged):

```python
import torch
from sasrec.model import SASRec
from sasrec.model.sasrec import AttentionBlock

torch.manual_seed(42)
model = SASRec(num_items=26744, max_seq_len=200, dropout_rate=0.2, embedding_dim=256, num_blocks=8,
               num_heads=8, residual_gate="none").eval()
moved = []
for block in model.modules():
    if isinstance(block, AttentionBlock):
        block.register_forward_hook(lambda m, i, o: moved.append(((o - i[0]).norm(dim=-1) / i[0].norm(dim=-1)).mean().item()))
with torch.no_grad():
    model(torch.randint(1, 26745, (16, 199), generator=torch.Generator().manual_seed(0)))
print([round(m, 2) for m in moved])  # [2.6, 1.13, 0.85, 0.65, 0.61, 0.52, 0.45, 0.4]
```

| 8 blocks, at initialization | Block 1 | Block 2 | Block 4 | Block 8 | After training |
|-----------------------------|---------|---------|---------|---------|----------------|
| Pre-LN, no gate (v5) | 2.60 | 1.13 | 0.65 | 0.40 | trains |
| Pre-LN + ReZero (v6) | 0 | 0 | 0 | 0 | trains |
| Pre-LN, no gate, v0.5.0's init | 8.69 | 1.42 | 0.60 | 0.42 | trains |
| Authors' code, no gate, v0.5.0's init | 13.25 | 0.79 | 0.87 | 1.02 | collapses |
| Authors' code + ReZero, v0.5.0's init | 10.38* | 0 | 0 | 0 | trains (3-epoch check) |

The first row is the snippet's output; the second comes from setting `residual_gate="rezero"`. The last three were measured the same way on an earlier version of this code, with v0.5.0's init and both the wiring flags and ReZero ([the same investigation as in v5](https://github.com/eifuentes/nanoSASRec/issues/32)). The shared package now keeps only the pre-LN wiring, so the snippet can't rebuild the authors'-code rows.

\*The authors' block starts by normalizing the small item embeddings, which scales them up without changing their direction.

Plain pre-LN is not a pass-through: on v0.5.0's init its first block outweighed the item embeddings almost 9 to 1, which is the burying described above; on today's, 2.6 to 1. Pre-LN trains either way. A likely reason: its residual stream is a plain sum that nothing re-normalizes, so each later block's share of it shrinks. The authors' block keeps moving the stream by about its full size at every block. With ReZero, every block starts as a pass-through on either wiring, and ReZero gets the authors' block past the first epochs too. In a one-off run at 8 blocks (from that investigation, on v0.5.0's init, with 512 negatives, where chance is 6.24), its loss after 3 epochs is 1.88 with ReZero, the same as v6, against 3.74 without. These numbers describe the start of training only; we haven't trained that combination further, or measured why the authors' block then stays stuck.

**Results on ML-20M (dim 256, 8 heads, 100 epochs, seed 42, full-catalog eval; commit `2597319`):**

| Config | Blocks | Params | Val HR@10 | Test HR@10 | Test NDCG@10 |
|--------|--------|--------|-----------|------------|--------------|
| v5 | 2 | 7.7M | 0.3167 | 0.2849 | 0.1630 |
| v5 | 8 | 10.1M | 0.3533 | 0.3201 | 0.1886 |
| v5 | 16 | 13.2M | **0.3634** | **0.3274** | **0.1942** |
| v6 (ReZero) | 8 | 10.1M | 0.3558 | 0.3213 | 0.1898 |

**On accuracy, ReZero ends in a tie.** At 8 blocks, v6 is 0.1 points of test HR@10 ahead of v5 and 0.25 on validation, both inside the noise between two single runs (about 0.3 points, [Reading the Metrics](#reading-the-metrics)). Doubling the depth without ReZero does more: v5 at 16 blocks is 0.6 points ahead of v6 on test and 0.8 on validation, at more than twice the time per epoch (411s against 179s; TF32 accounts for part of that, since v5 at 8 blocks takes 214s).

**It gets there faster.** With every block starting as a pass-through, v6 learns more quickly early on. Its training loss after 3 epochs is 1.38, against 1.50 for v5, and it is ahead at every validation check of the two 8-block runs:

| Validation HR@10 at epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---------------------------|----|----|----|----|----|----|----|----|----|-----|
| v5, 8 blocks | 0.2901 | 0.3168 | 0.3260 | 0.3344 | 0.3416 | 0.3444 | 0.3463 | 0.3498 | 0.3513 | 0.3533 |
| v6 | 0.3029 | 0.3239 | 0.3326 | 0.3390 | 0.3452 | 0.3471 | 0.3526 | 0.3532 | 0.3545 | 0.3558 |

The lead is 1.3 points at epoch 10 and 0.7 at epochs 20 and 30, beyond the noise. After that it is 0.3 to 0.6, and it ends at 0.25. One pair of runs can't say whether that last quarter point is real. (v5 runs in float32 and v6 in TF32, which changes results only in their last digits.)

It wasn't always a tie. Through v0.5.0, when v4-v7 started from a larger init (every weight from a normal with std 1/sqrt(d), and no sqrt(d) scale on the items), ReZero added 0.8 points at 8 blocks and matched v5 at 16 (runs at `9bb88c6`, from before v0.4.0). The likely reason the gain went away is the init: on today's, the first block moves the stream by 2.6 times its size before any training, against 8.7 on the old one (the table above), so there is much less for ReZero to fix. We haven't tested that directly.

**What ReZero buys is safety.** Every block starts as a pass-through, whatever the init, the wiring or the depth, so adding blocks can't bury the input before training starts. Where the start is bad enough to stop training, that is the difference between a model that trains and one that collapses: ReZero gets the SASRec authors' wiring past the first epochs at 8 blocks, where it otherwise collapses (above), and it keeps HSTU's layer stable without its input LayerNorm (v8). Where the start is already gentle, as with pre-LN on today's init, it costs nothing, speeds up the first epochs and ends level. v6 keeps it on, and v7 builds on it (HSTU's layer, from v8 on, has a gate of its own and no ReZero): 16 parameters for a model that starts the same way at any depth.

**Two kinds of gate.** ReZero's gate is a fixed number per sublayer, the same for every input; SkipInit and LayerScale are close relatives ([PAPERS](PAPERS.md#depth-scaling-and-residual-stabilization)). LiGR, which eSASRec uses, computes its gate from the input: `x + σ(W·x) ⊙ F(LayerNorm(x))`, a learned value per feature and per position. It starts near 0.5, so it halves each sublayer's output instead of switching it off.

`train_v6.py --residual-gate` picks the gate: `none` (v5's block) or `rezero` (the default). A LiGR gate isn't implemented ([the issue that tracks it](https://github.com/eifuentes/nanoSASRec/issues/42)); the LiGR preprint itself was withdrawn by its authors in 2026 ([PAPERS](PAPERS.md#depth-scaling-and-residual-stabilization)).

## v7: Relative Position & Time Bias

### Run

`uv run python train_v7.py --device cuda`

### Takeaway

**Why.** Absolute position embeddings say which position an item sits in, not how long ago it happened. A relative bias lets attention depend on both how many steps back an item is and how much time has passed.

**What changed.** v7 keeps v6's SASRec block and adds a learned number to every attention score, read from how far apart the two items are, in steps and in time (`sasrec/model/bias.py`). This is HSTU's bias, tried on SASRec first so that v8 is mostly a change of block.

Here's the distance matrix for a 5-item sequence (each entry is query position minus key position):

```
query ↓    item_1  item_2  item_3  item_4  item_5
item_1  [    0      -1      -2      -3      -4   ]
item_2  [    1       0      -1      -2      -3   ]
item_3  [    2       1       0      -1      -2   ]
item_4  [    3       2       1       0      -1   ]
item_5  [    4       3       2       1       0   ]
```

Negative values mean "this item is in the future", and causal masking zeros those out. What remains are the positive distances: "this item was 1 step back, that one was 3 steps back."

**From distances to learned values.** Each distance gets its own learned value, from 0 to 198 steps back (`--rel-pos-bias per-distance`). Time gaps run from seconds to years, so they're grouped on a log scale: bucket = floor(ln(gap in seconds) / 0.301), each bucket about 1.35 times wider than the one before (`--rel-time-bias log128`). One minute lands in bucket 13, one day in 37, one year in 57, and the 129 buckets (0 to 128) leave room for any gap. Both layouts are HSTU's. v7 learns one value per attention head for each distance and each time bucket, shared by all blocks: (199 + 129) x 8 heads = 2,624 parameters, against 50,944 for the absolute position embeddings. Either bias can be turned off with `none`, and a dataset without timestamps needs `--rel-time-bias none`.

v7 keeps v6's absolute position embeddings too, as HSTU does (`--no-abs-pos-emb` drops them).

The bias tables start the way HSTU's do, from a normal with std 0.02. And the time bias only ever sees gaps between real ratings: a short history is filled on the left with item 0 and timestamp 0, and since no item attends to a padding position (v1), that filler timestamp never reaches an output. In v0.5.0, attention in v1-v7 didn't hide padding, and v7 could read the calendar date through it ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)).

**Time gaps are measured from "now".** How long the user has been away matters: 10 seconds after their last rating they are mid-session, 3 weeks later they are starting fresh. So each position measures its time gaps back from the moment it predicts, not from its own item. Position `i` predicts item `i+1`, so its gap to item `j` is `ts[i+1] - ts[j]`, as in HSTU. The model reads one more timestamp than items: each item's time, then `now_ts`, the time the last position predicts at.

```
items:       Alien     Heat      Fargo
timestamps:  7:00:00   7:00:40   7:01:10   now_ts
"now" for:             Alien     Heat      Fargo
```

In training, each position's "now" is the next item's timestamp, so a batch's timestamps are simply those of the whole sequence. In a live system, `now_ts` is the time of the request. MovieLens has no request log, so evaluation passes the held-out item's own timestamp. That is more exact than a live system gets: it knows when the request arrived, not when the user will act on the answer.

**What real gaps look like.** User 76677 in ML-20M, at the moment of their test item (Sex Drive, rated on 29 March 2009), so "now" is that rating's timestamp. These are the last six items the model reads:

| Item, oldest first | Rated before "now" | Time bucket |
|--------------------|--------------------|-------------|
| Borat (2006) | 567 days | 58 |
| Seven Pounds (2008) | 61 days | 51 |
| The Love Guru (2008) | 5 min 15 s | 19 |
| Changeling (2008) | 2 min 42 s | 16 |
| The Curious Case of Benjamin Button (2008) | 1 min 50 s | 15 |
| Madagascar: Escape 2 Africa (2008) | 54 s | 13 |

After two months away, this user rated five movies in about five minutes, the test item included. The position bias sees these six as one to six steps back. The time bias also sees that the last four belong to the current visit and the first two don't. Most MovieLens ratings come in bursts like this one: 83% of consecutive ratings in ML-20M are less than a minute apart, and 4% are a day or more apart. They are times of rating, not of watching; "What 'now' is worth", below, says how much of the time bias's gain that leaves specific to MovieLens.

**Results on ML-20M (8 blocks, dim 256, 8 heads, 100 epochs, seed 42; v6 at commit `2597319`, v7 at `eecfed9`, which trains the same model):**

| Config | Test HR@10 | Test NDCG@10 |
|--------|------------|--------------|
| v6 (ReZero) | 0.3213 | 0.1898 |
| v7 (+ relative bias) | **0.3595** | **0.2158** |

The bias adds 3.8 points of test HR@10 (also 3.8 on validation: 0.3942 against 0.3558), for 2,624 parameters and about 20% more time per epoch (216s against 179s). A few thousand parameters that say when things happened are worth far more than doubling the depth was in v5 (0.7 points). Without a "now", in v0.4.0, the same bias added 1.3 points; read the difference with the two MovieLens caveats below.

**What each piece of the bias is worth.** v7 without one piece at a time (8 blocks, 100 epochs, seed 42, commit `2597319`; v7 itself at `eecfed9`, which trains the same model):

| Config | Validation HR@10 | Validation NDCG@10 | Test HR@10 |
|--------|------------------|--------------------|------------|
| v7: position bias, time bias and absolute positions | **0.3942** | **0.2336** | **0.3595** |
| No time bias (`--rel-time-bias none`) | 0.3596 | 0.2103 | 0.3255 |
| No position bias (`--rel-pos-bias none`) | 0.3903 | 0.2310 | 0.3555 |
| No absolute positions (`--no-abs-pos-emb`) | 0.3941 | 0.2335 | 0.3575 |

- **Time does most of the work.** Without the time bias, v7 loses 3.5 points of validation HR@10. The position bias adds a little beyond the noise: without it, v7 loses 0.39 on validation and 0.40 on test (`compare.py`). Without absolute positions it loses 0.01 on validation and 0.20 on test, a tie. Guo et al. (2024) also find time matters more than position.
- **v7 keeps all three**, as HSTU does, so that v8 changes the layer and little else. The position bias costs 1,592 parameters and the absolute positions 50,944.

An earlier round of these runs (commit `227780d`, before time gaps were measured from "now", validation at epoch 70) compared bucket layouts. T5's (Raffel et al. 2020; in the causal form its implementation uses, 16 exact buckets, then 16 log-spaced) and HSTU's tie within 0.15 points, for both distances and time gaps, so v7 uses HSTU's.

**What "now" is worth, and how much of that is MovieLens.** Before this became the only mode, we trained two later models at 8 blocks, v9 (HSTU with its training recipe) and v7 + v9's recipe (this version's model trained the same way), both without a "now" (gaps from each position's own item, `ts[i] - ts[j]`) and with it, then grouped users by how long after their last input item they rated the held-out one ([this issue](https://github.com/eifuentes/nanoSASRec/issues/45) has every table). Test HR@10 for v9:

| Time since the last item | Users | Without "now" | With "now" | Gain (points) |
|--------------------------|-------|---------------|------------|---------------|
| same second | 20.6% | 0.5795 | 0.6373 | +5.8 |
| 1 second to 1 hour | 69.9% | 0.3032 | 0.3123 | +0.9 |
| over 1 hour | 9.5% | 0.1023 | 0.1995 | +9.7 |
| all users | 100% | 0.3411 | 0.3685 | +2.7 |

v7 + v9's recipe gains about the same, 2.8 points: 0.3452 to 0.3733. On validation, v9 goes from 0.3787 to 0.4051 and v7 + v9's recipe from 0.3813 to 0.4096. All four runs are on v0.4.0's code, where a flag, since removed, chose where the gaps were measured from. They are earlier runs than the rows in v9's table (v9 scores 0.3671 there, same settings and seed; the 0.1 points between them are run-to-run noise). In all of them, v7 could still read through padding ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)), which was worth 0.2 to 0.6 points to it over all users; v9 couldn't.

- **Users who come back after an hour or more gain the most.** Their hit rate about doubles, and a live system gets this too, because it knows how long the user has been away. They are 1 in 10 users here and add 0.9 of the 2.7 points.
- **Same-second ratings are a MovieLens quirk.** In ML-20M, 31% of ratings share an exact second with another rating by the same user, and 8.6% sit in groups of five or more, so the site must have saved them together. A gap of 0 tells the model the held-out item was saved with the last one. No request can happen between the two, so a live system never sees this case. It adds 1.2 points.
- **In between, the gain is small and needs an accurate time.** We scored the same models again with `now_ts` moved 1 minute earlier (never before the last input item). Over all users the gain shrank from 2.7 points to 0.3 on test (0.3441, against 0.3411 with no "now"), and on validation it fell below the model with no "now" (0.3669 against 0.3787). For gaps over a day, a time 1 hour early cost nothing: gaps are bucketed on a log scale, so what matters is the error relative to the gap.

Two lessons for your own data. Train on the time you will have when serving: log the request time and use it as `now_ts`, because a model trained on exact times and given a slightly wrong one did no better than one with no "now" at all. And read our time-aware numbers (v7 onward) with this in mind: of the 2.7 points "now" adds on the MovieLens test set, 1.2 come from same-second ratings and 0.6 more need a time accurate to seconds.

**Same-second ratings also come in movie-ID order.** MovieLens-20M's ratings file lists each user's ratings by movie ID, and `data.py` keeps the file's order for ratings with the same timestamp, as eSASRec's shared split does. So inside a same-second group, the next movie always has a higher ID than the one before: in all 4.1 million such pairs in training, and for the held-out movie of every one of the 20.6% of users in the first row of the table above. The file put them in that order, not the user. Here are one user's last six ratings as the file lists them:

| Timestamp | Movie ID | Movie | In our split |
|-----------|----------|-------|--------------|
| 858275783 | 135 | Down Periscope (1996) | training |
| 858275783 | 628 | Primal Fear (1996) | training |
| 858275783 | 802 | Phenomenon (1996) | training |
| 858275917 | 140 | Up Close and Personal (1996) | training |
| 858275917 | 719 | Multiplicity (1996) | validation |
| 858275917 | 743 | Spy Hard (1996) | test |

Nobody knows which of the last three this user rated last. The file's order makes it the one with the highest ID, for every user, so a model that has just read movie 719 with a gap of 0 seconds can rule out every movie with a lower ID. The models learn exactly that. We scored the release models again with only that order changed (test HR@10, 8 blocks, seed 42; v9 from v0.5.0, the others at commit `2597319`; [the study](https://github.com/eifuentes/nanoSASRec/issues/51) has the script):

| Test HR@10 | v9 | v7 + v9's recipe | v6 (reads no time) |
|------------|----|------------------|--------------------|
| All users, the split as it is | 0.3671 | 0.3675 | 0.3213 |
| Users whose last two ratings share a second (20.6%) | 0.6376 | 0.6358 | 0.5474 |
| The same users, with those two movies swapped | 0.3264 | 0.3092 | 0.4263 |
| Everyone else (79.4%) | 0.2969 | 0.2979 | 0.2627 |
| All users, each user's last same-second group in random order | 0.3224 | 0.3216 | 0.3042 |

Swapping the two movies changes no timestamp and no time gap, yet for the time-aware models those users' hit rate halves, to about the level of everyone else. v6 leans on the order too, less: it can see that the IDs in a batch of ratings rise, but not that the next rating shares their second. These models were trained on the ordered data, so the swap also misleads them, and the drop overstates what the order is worth.

So we trained v9 again on a copy of the split with every same-second group in random order (8 blocks, 100 epochs, seed 42, commit `8a6ef6b`). It scores 0.3516 on test and 0.3814 on validation, against 0.3671 and 0.4047 on the file-order split: the order is worth about 1.5 points of test HR@10 to v9, and 2.3 on validation. For this model the swap changes nothing (0.5371 against 0.5368 for the same-second users), and those users still score far above everyone else (0.3035). That two ratings were saved together is real information; their order in the file is not.

What follows from this:

- **The same-second gain above is partly this order**, not only knowing that two ratings were saved together.
- **Every ML-20M number on a split that keeps file order carries it**, ours and eSASRec's, from v5 on, and the time-aware ones most, because a gap of 0 is what tells the model it is inside such a group.
- **HSTU's own preprocessing doesn't keep the order of ties**, the largest of the reasons its published numbers sit below ours ([BENCHMARKS](BENCHMARKS.md#how-these-compare-with-published-results)).
- **It doesn't favor SASRec's block or HSTU's layer.** v7 + v9's recipe and v9 are level among the same-second users, among everyone else, and with the groups shuffled (within 0.2 points in each). Only the swap separates them: it misleads SASRec's block a little more (0.3092 against 0.3264).

**The lesson is about building datasets: this is an anti-pattern to avoid.** A sort that looked harmless ("by time, ties in file order") gave the model a strong hint about the answer for a fifth of the test users, and nothing in the training curves or the metrics shows it; we found it only by asking why our numbers sat above the paper's. When you build a dataset for a recommender, check what order events with the same timestamp arrive in, where that order comes from, and whether a live system would have it. If it wouldn't, break ties at random, or with something the system really knows. More generally, be suspicious of any input that is more exact at evaluation than it will be when serving, like the same-second gaps above.

We leave the split as it is. There is no right order for ratings saved in the same second: HSTU's preprocessing leaves it arbitrary, eSASRec's keeps the file's, and a shuffle is one more arbitrary choice. Every model here trains and is scored on the same split, so the comparisons between versions, which are what the curriculum is for, hold. Only the absolute numbers, and comparisons with other splits, need the caveat.

## v8: HSTU

### Run

`uv run python train_v8.py --device cuda`

### Takeaway

**Why.** HSTU reports large gains over SASRec. v7 already has its bias, so v8 swaps only SASRec's block for HSTU's layer, to see what the layer itself is worth.

**What is HSTU?** HSTU (Hierarchical Sequential Transduction Unit) is the sequential recommendation block introduced by Zhai et al. (2024) at Meta, who report deploying it in production. `sasrec/model/hstu.py` writes the layer the way the paper's ML-20M results use it:

```
normed      = LayerNorm(x)
U, V, Q, K  = split(SiLU(normed · W))      one projection to 4 x dim, then SiLU
A           = SiLU(Q·Kᵀ + bias) / n        no softmax, no 1/sqrt(d)
y           = x + Linear(Dropout(U ⊙ LayerNorm(A·V)))
```

Three things change from SASRec's block:

1. **SiLU replaces softmax.** Softmax makes the weights sum to 1, so attending more to one item means attending less to the others. SiLU weighs each item on its own, so the model can attend strongly to several at once.
2. **A LayerNorm after attention.** Without softmax the output isn't bounded, so it is normalized before use.
3. **A gate replaces the feed-forward network.** U, computed from the block's input, multiplies the attention output feature by feature. HSTU has no ReZero, and adding one ties (below).

Side by side (dropout left out):

```mermaid
flowchart LR
  subgraph S["SASRec's block (v7): two sublayers"]
    direction TB
    sx["x"] --> sln1["LayerNorm"] --> sattn["softmax attention<br/>softmax(QKᵀ / √head_dim + bias) · V"] --> sg1["× α (ReZero)"] --> sadd1(("+"))
    sx --> sadd1
    sadd1 --> sln2["LayerNorm"] --> sffn["feed-forward<br/>Linear, ReLU, Linear"] --> sg2["× α (ReZero)"] --> sadd2(("+"))
    sadd1 --> sadd2
  end
  subgraph H["HSTU's layer (v8): one"]
    direction TB
    hx["x"] --> hln["LayerNorm"] --> hproj["Linear to 4 × dim, then SiLU"]
    hproj -->|"Q, K, V"| hattn["SiLU attention<br/>SiLU(QKᵀ + bias) / n · V"]
    hattn --> hln2["LayerNorm"] --> hgate(("⊙"))
    hproj -->|"U"| hgate
    hgate --> hout["Linear"] --> hadd(("+"))
    hx --> hadd
  end
```

v8 keeps v7's loss, and its inputs start as v7's do: the same embedding init, the item embeddings × sqrt(d), and the bias tables at std 0.02. Along with the block come HSTU's forward positions, the init of the layer's own weights, and its bias layout (one bias per layer, shared by its heads, where v7 has one per head, shared by all blocks). The tables below test most of these one at a time. Forward against reversed positions isn't tested. v8 counts from each user's oldest item, so unlike v4's case this isn't a relabeling of the reversed table for the roughly 80% of users with fewer than 199 items.

**The details.** v8 follows the setup behind the paper's ML-20M results, including details the paper's text doesn't spell out. Each detail below has a flag that switches it to an alternative. These ablations (validation, 8 blocks, seed 42, commit `227780d`) trained with 512 negatives per user, before the switch to 256, and measured time gaps without a "now"; v8 itself scored 0.3769 at epoch 70.

| Detail | HSTU (v8 default) | Flag | Validation HR@10 | Change (points) |
|--------|--------------------------|------|------------------|--------|
| φ1 | SiLU | `--phi1 swish-layernorm` | 0.3816 | +0.47 |
| LayerNorms | no learned scale or shift | `--norm-affine` | 0.3795 | +0.26 |
| Residual | plain `x + y` | `--residual-gate rezero` | 0.3761 | -0.08 |
| Absolute positions | added | `--no-abs-pos-emb` | 0.3751 | -0.18 |
| Input LayerNorm | the projection reads `LayerNorm(x)` | `--no-input-norm` | diverged | |

Only φ1 (+0.47) and the input LayerNorm (diverged) are beyond the noise between two single runs (about 0.3 points, [Reading the Metrics](#reading-the-metrics)); the other three are ties.

- **φ1.** SwishLayerNorm, `h ⊙ sigmoid(LayerNorm(h))`, a common alternative that normalizes inside the projection, is the best single change here. HSTU doesn't use it on the projection, so v8 keeps SiLU. v9 shows the gain doesn't survive HSTU's training recipe.
- **LayerNorms.** HSTU's have no learned scale or shift. Adding them ties here (+0.26), and v9 shows even that doesn't survive the recipe.
- **Input LayerNorm.** Without it, the projection reads the raw residual stream, the wiring that collapses SASRec at 8 blocks (v5), and the loss turned NaN at epoch 16. A layer without the input LayerNorm does train with another stabilizer; each of these alone is enough (30 epochs, validation HR@10, against 0.3658 for v8):

  | No input LayerNorm, plus | Validation HR@10 at epoch 30 |
  |--------------------------|------------------------------|
  | ReZero | 0.3504 |
  | SwishLayerNorm φ1 | 0.3645 |

  ReZero keeps it stable but learns slower. The SwishLayerNorm φ1 normalizes inside the projection, so it nearly replaces the input LayerNorm.

**Details that made no difference.** Four more details tested the same way tied, so v8 keeps HSTU's version and has no flag for them:

| Switched back to | Validation HR@10 | Change (points) |
|------------------|------------------|--------|
| A bias per head instead of one shared by all heads | 0.3773 | +0.04 |
| No division by n | 0.3762 | -0.07 |
| One bias shared by all layers instead of one per layer | 0.3751 | -0.18 |
| SASRec's dropout (on the attention weights and after the output projection) | 0.3742 | -0.27 |

Dividing by n was expected to do nothing: n is the padded sequence length, a constant, and the LayerNorm after attention undoes a constant scale.

**Heads.** HSTU's ML-20M setup uses 4 heads of 64 dimensions. v8 uses 8 heads of 32, like v5-v7. With 4 heads, v8 scored 0.3668 at epoch 50 against 0.3732 (same older runs as the tables above), behind at every evaluation, though about 15% faster per epoch.

**What stays ours.** v8 ends in a LayerNorm and keeps v7's loss (256 negatives per user, temperature 1). HSTU ends in L2 normalization instead, part of the training recipe that v9 adds. (HSTU trains with AdamW and no weight decay, which is the same as our Adam.)

**Results on ML-20M (8 blocks, dim 256, 8 heads, 100 epochs, seed 42; v7 at commit `eecfed9`, v8 at `b910df8`):** Time gaps are measured from `now_ts`; read these with v7's MovieLens caveats.

| Config | Val HR@10 | Test HR@10 | Test NDCG@10 |
|--------|-----------|------------|--------------|
| v7 (SASRec + relative bias) | 0.3942 | 0.3595 | 0.2158 |
| v8 (HSTU) | 0.3913 | 0.3582 | 0.2154 |

With the same loss and embeddings that start the same way, SASRec's block and HSTU's layer tie: v7 is 0.14 points of HR@10 ahead on test and 0.29 on validation, both inside the noise between two single runs (about 0.33 points), and both NDCG@10 gaps are inside theirs (`compare.py`). So the layer alone doesn't explain HSTU's results. In v0.5.0, v7 was 0.7 points ahead. Most of that came from two things v7 no longer has: its larger init (moving to today's took v7 from 0.3656 to 0.3615) and what it could read through padding (hiding padding took it to 0.3595; [DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)). Each step is a single run, and the second is inside the noise.

## v9: HSTU's Training Recipe

### Run

`uv run python train_v9.py --device cuda`

### Takeaway

**Why.** v8 swapped the layer and kept v7's loss. HSTU's ML-20M results also come with their own way of training, so v9 adds that on its own, to see what it is worth.

**What changed.** v9 is v8's model with the loss settings from HSTU's ML-20M setup (`sasrec/loss.py`; `sample_negatives_per_position` in `sasrec/dataset.py` draws the negatives):

- **L2 normalization.** Output and item embeddings are scaled to unit length, so scores are cosine similarities in [-1, 1] and an item can't score high just by having a large embedding. It replaces the final LayerNorm.
- **Temperature 0.05.** Scores are divided by 0.05 before the softmax, so they span [-20, 20] instead of [-1, 1]. Left in [-1, 1], the true item could win at most about 3% of the softmax against 256 negatives (e / (e + 256 / e)), so the loss could never get near 0.
- **Negatives drawn per position.** Each position gets its own 256 random negatives from the whole catalog, instead of one set per user, shared by all positions and filtered against the user's history.
- **Collision masking.** An unfiltered negative can be the target itself; its score is masked so the model isn't pushed away from the right answer.

The sampler change, for one user (n, m and k are different random draws):

```
Per user (v2-v8)                          Per position (v9)
one set of 256 for every position         a fresh 256 at every position

position    1    2    3   ...  199        position    1       2       3     ...  199
target      B    C    D   ...             target      B       C       D     ...
negatives   └── n1 ... n256, shared ─┘    negatives   n1..    m1..    k1..  ...

shape (batch, 256), filtered              shape (batch, 199, 256), unfiltered
against the user's history                (hence collision masking)
```

With batches of 128, a step draws 32,768 negatives per user and about 6.5 million per position (128 × 199 × 256). The loss looks up only the 3 million or so at positions with a real target (Memory, below).

HSTU's ML-20M setup uses 128 negatives. v9 uses 256, eSASRec's number and the one every version since v2 trains with, which did better (below).

**How many negatives, and does the recipe help?** Validation HR@10 at epoch 50, 8 blocks, seed 42, with the same model code in every run (commits `227780d`, `2ad5293` and `eb9f661`) and time gaps measured without a "now".

| Loss | 128 per position | 256 per position | 512 per position | 512 per user |
|------|------------------|------------------|------------------|--------------|
| v9's recipe (L2, temperature 0.05) | 0.3658 | 0.3752 | 0.3791 | 0.3651 |
| v8's loss (no L2, temperature 1) | 0.3578 | 0.3677 | 0.3751 | 0.3732 |

- **The number of negatives matters most.** 128 to 256 adds about 1 point with either loss. 512 adds a little more with the recipe (0.3791 against 0.3752 at epoch 50, 0.3832 against 0.3773 at epoch 70), but no published ML-20M setup uses 512, so v9 stays at 256.
- **The recipe helps when negatives are drawn per position** (+0.4 to +0.8 points), and hurts with one set per user (-0.8). The recipe and the sampler go together.
- **The temperature matters a lot.** At 0.1 instead of 0.05 (256 per position), validation HR@10 drops from 0.3752 to 0.3372.

**Memory.** Per-position negatives are the biggest tensor in training: 256 item embeddings at every position. The loss looks them up only at positions with a real target, about half of them on ML-20M, which cuts a v9 training step from 19.1 to 12.7 GiB on an A10 ([DETAILS](DETAILS.md#memory-of-per-position-negatives)).

**v8's best details don't carry over.** Under the recipe (128 per position, epoch 70, same older runs as the table), SwishLayerNorm φ1 adds 0.06 points and learned LayerNorm scales cost 0.20, against +0.47 and +0.26 under v8's loss. So v9 keeps HSTU's SiLU and plain LayerNorms.

**Results on ML-20M (8 blocks, dim 256, 8 heads, 100 epochs, seed 42; v8 and v9 at commit `b910df8`, v7 + v9's recipe at `2597319`):** Time gaps are measured from `now_ts`; read these with v7's MovieLens caveats.

| Config | Test HR@10 | Test NDCG@10 |
|--------|------------|--------------|
| v8 (HSTU, v8's loss) | 0.3582 | 0.2154 |
| v9 (+ training recipe) | 0.3671 | 0.2243 |
| v7 + v9's recipe | 0.3675 | 0.2231 |

The recipe adds 0.9 points to HSTU (1.3 on validation: 0.4047 against 0.3913). It isn't specific to HSTU: v7 trained the same way (`--negatives position --temperature 0.05 --l2-norm`) gains 0.8 on test and 1.0 on validation (it keeps its final LayerNorm, which v9 drops), both beyond the noise, and ends level with v9 (0.4040 against 0.4047 on validation). A gap this small needs more than one seed to read, so both ran with seeds 42 to 46 (v9's seeds 42 to 44 in v0.5.0, every other run here at `2597319`):

| 8 blocks, seeds 42 / 43 / 44 / 45 / 46 | Validation HR@10 | Test HR@10 | Test NDCG@10 |
|----------------------------------------|------------------|------------|--------------|
| v9 | 0.4047 / 0.4033 / 0.4049 / 0.4029 / 0.4041 | 0.3671 / 0.3674 / 0.3684 / 0.3671 / 0.3674 | 0.2243 / 0.2241 / 0.2248 / 0.2243 / 0.2244 |
| v7 + v9's recipe | 0.4040 / 0.4045 / 0.4040 / 0.4045 / 0.4058 | 0.3675 / 0.3654 / 0.3672 / 0.3693 / 0.3684 | 0.2231 / 0.2224 / 0.2233 / 0.2247 / 0.2243 |
| Mean, v9 | 0.4040 | 0.3675 | 0.2244 |
| Mean, v7 + v9's recipe | 0.4046 | 0.3676 | 0.2236 |
| Gap of the means, v7 + v9's recipe minus v9 (points) | +0.06 | +0.01 | -0.08 |

Over five seeds each, SASRec's block and HSTU's layer are level under the recipe. The HR@10 gaps are well inside the noise for means of 5 (about 0.22 points, [Reading the Metrics](#reading-the-metrics)). On NDCG@10, HSTU's layer is 0.08 points ahead on test and 0.11 on validation, inside the bar of 0.13, on validation not by much. Seed by seed, `compare.py` calls 19 of the 20 comparisons ties (five seeds, two metrics, validation and test). The exception is validation NDCG@10 at seed 42, where v9 is 0.26 points ahead.

In v0.5.0, SASRec's block was 0.45 points ahead over three seeds. Under the recipe that lead came from what v7 could read through padding, not from its init: on today's init with padding still visible, v7 + v9's recipe scored 0.3732 at seed 42, and with padding hidden it scores 0.3675 ([DETAILS](DETAILS.md#what-v050s-v7-could-read-through-padding)). With padding hidden in both models, the layer makes no difference here.

Drawing negatives per position costs time: about 310s per epoch for v9 against 255s for v8 on an A10, evaluation included.

## v10: Depth

### Run

`bash train_v10.sh cuda`

### Takeaway

**Why.** HSTU's headline claim is that it keeps improving with depth, where SASRec was reported to stop. v5 showed that SASRec does scale once its block is wired as pre-LN, so v10 asks whether HSTU's layer scales any better.

**What changed.** No new code. v10 runs v9 at 4, 8 and 16 blocks, as v5 does for SASRec. HSTU's ML-20M setup uses 4 blocks; the paper's HSTU-large uses 16, with 8 heads of 32 dimensions, the shape v10 uses. A 16-block step peaks at about 18 GiB, so it fits on an A10; 100 epochs took about 15 hours for v9 and 13 for v7 + v9's recipe.

To see whether depth helps HSTU's layer in particular, v7 also runs with v9's recipe at 8 and 16 blocks: `uv run python train_v7.py --device cuda --negatives position --temperature 0.05 --l2-norm`, plus `--blocks 16` for 16.

**Results on ML-20M (dim 256, 8 heads, 100 epochs, seed 42; v5 and v7 + v9's recipe at commit `2597319`, v9 at `b910df8`):** v5 doesn't use time; the other two columns measure time gaps from `now_ts` (v7).

Test HR@10 / NDCG@10:

| Blocks | v5 (SASRec) | v7 + v9's recipe | v9 (HSTU) |
|--------|-------------|----------------|-----------|
| 2 | 0.2849 / 0.1630 | | |
| 4 | 0.3053 / 0.1774 | | 0.3483 / 0.2100 |
| 8 | 0.3201 / 0.1886 | 0.3675 / 0.2231 | 0.3671 / 0.2243 |
| 16 | 0.3274 / 0.1942 | 0.3787 / 0.2320 | 0.3777 / 0.2324 |

- **Depth helps HSTU.** v9 gains 1.9 points from 4 to 8 blocks and 1.1 from 8 to 16 (2.2 and 1.1 on validation), both beyond the noise. At 16 blocks its validation HR@10 had nearly stopped improving after epoch 80 (0.4149, then 0.4152 at epoch 100).
- **Depth helps SASRec's block as much.** v7 + v9's recipe gains 1.1 points from 8 to 16 blocks, as v9 does. At 16 blocks the two are level: 0.10 points of HR@10 apart on test and 0.22 on validation, and 0.04 on NDCG@10 on both, all ties (`compare.py`). With HSTU's bias and loss, SASRec's block matches HSTU's layer at 8 blocks (over five seeds each, v9) and at 16.
- **So HSTU's gains here come from its relative bias, its training recipe and depth, not from its layer.** Each of the three also works on SASRec. This is one dataset, with histories that average 144 items and models of 8 to 13 million parameters. It says nothing about the layer at the sequence lengths and model sizes HSTU was built for.

**HSTU's shape.** At 4 blocks the two shapes tie: 0.3615 for HSTU's 4 heads of 64 dimensions and 0.3588 for 8 heads of 32 (validation HR@10 at epoch 70, before time gaps were measured from "now"). At 8 blocks, 8 heads were 0.6 points ahead (v8).

## Differences

A reference list: the known differences from the code the SASRec authors released with their paper ("the authors' code" below) and, for later versions, from the papers they follow. Each version's section explains the ones that matter to it.

- **Pre-LN block wiring**, `x + sublayer(LayerNorm(x))`. This is the formula in the SASRec paper (Section III-C), but the authors' released code wires it differently, and the difference decides whether depth works (v4 and v5). Pre-LN gradients are well-behaved from the start of training (Xiong et al. ICML 2020), and HSTU and PinnerFormer use it.
- **Weight initialization.** v1-v3 start the way the authors' code does: Glorot (Xavier) uniform for every weight, with the item embeddings multiplied by sqrt(d) going in. The paper doesn't describe an init, and PyTorch's defaults cost v1 more than 8 points of HR@10 (v1). From v4 on, the embedding tables start the way HSTU's do: the item embeddings from a normal with std 0.02, still multiplied by sqrt(d) going in, so SASRec (v4-v7) and HSTU (v8+) start their embeddings alike. v4-v7's linear layers keep v1-v3's Glorot uniform (v4).
- **Smaller details in v1.** v1 reads each user's last 199 items, where the authors' code reads 200. It draws distinct users for a batch and distinct negatives within a sequence, where that code draws both with replacement. Its LayerNorms use PyTorch's epsilon, 1e-5, against 1e-8. The 100 sampled evaluation items leave out the held-out item and, at test, the validation item too. An item that ties the held-out item's score counts as ranked above it. A short history trains one extra position: the padding position just before its first item predicts that item, like a start token (0.7% of targets on ML-1M), where the authors' sampler has no such pair. And it trains 200 epochs, against 201. None of these is expected to move the results, and v1 lands within a point of the paper (v1).
- **Reversed positional embeddings.** The original counts positions forward; v4-v7 count backward from the prediction, after Huang (2025, arxiv: 2504.09596). Because every sequence is left-padded to the same length, the two orders are the same table with its rows relabeled (v4). v8+ count forward from each user's oldest item, as HSTU does, which is a different numbering for every user with fewer than 199 items.
- **Biases and the output projection.** v1-v7 put a bias where the papers' equations write one: in both feed-forward layers, and on none of the attention projections (the Transformer's equations and SASRec's agree). The authors' code and most PyTorch versions also add one on the query, key and value projections, their frameworks' default. v1-v7 also have the Transformer's output projection after attention, which SASRec's one-head equation and the authors' code don't. From v5 on it combines the 8 heads; in v1-v4, with one head, it is redundant. On ML-1M the four layouts score within a point of each other. v8+ follow the setup behind HSTU's ML-20M numbers, with no bias on the projection that makes U, V, Q and K, though the HSTU paper's equation writes one. Adding it ties on ML-20M. So no version has a bias on the projections that feed attention: Q, K and V, or HSTU's U, V, Q and K. [DETAILS](DETAILS.md#biases-and-the-output-projection-in-attention) has both tests.
- **Dropout.** v1-v3 apply dropout where the paper's formula does: on the embeddings and on each sublayer's output. The authors' code puts it on the attention weights and after each of the two feed-forward layers, and none on the attention output. v4-v7 add dropout on the attention weights (v4). v8+ use HSTU's placement: on the embeddings and on each layer's gated output, and none on the attention weights (v8).
- **ReZero with pre-LN.** Bachlechner et al. use ReZero in place of LayerNorm, with one scalar shared by a block's two sublayers. v6 keeps the pre-LN LayerNorms and gives each sublayer its own scalar, 16 for 8 blocks (v6).
- **Negatives.** v1 trains with one negative for each positive, as its paper does. v2 to v10 all train with 256, whatever their own papers used (3,000 in v2's, 128 in HSTU's), so no step from one version to the next also changes the number of negatives (v2).

All of these are intentional choices.

## Appendix: Dense All Action

### Run

`uv run python train_v11.py --device cuda`

### Takeaway

This appendix is a record, not part of the curriculum path: its numbers come from v0.4.0, before time gaps were measured from `now_ts`, and it isn't rerun, so the Run command above no longer reproduces this table.

**Why try it.** PinnerFormer (Pancha et al. 2022) introduced Dense All Action at Pinterest: a position is trained to predict a positive action from the user's next 28 days, not just the next one.

**What changed.** Instead of predicting only the next item, every position predicts the next K items (`--horizon`, default 10): position 3 predicts items 4 through 13. That gives about K times more training targets per sequence without changing the model. It is a simpler variant of PinnerFormer's loss, which trains each position on one action sampled from the following 28 days.

The negatives' `logsumexp` is computed once per position and reused for every future target, so the extra memory is a few (batch, seq_len, seq_len) tensors.

v11 uses v8's model and v8's loss settings (256 negatives per user, temperature 1), so the loss target is the only difference.

**Results on ML-20M (8 blocks, dim 256, 8 heads, 100 epochs, seed 42, full-catalog eval; Dense All Action at commit `1aedc7e`, v8 at `9bb88c6`):**

| Variant | Test HR@10 | Test NDCG@10 |
|---------|------------|--------------|
| v8 (next item only) | **0.3308** | **0.1959** |
| Dense All Action (K=10 horizon) | 0.2476 | 0.1353 |

Dense All Action is 8.3 points behind. Its validation HR@10 stops improving at about 0.27 from epoch 40 on, while v8 reaches 0.3658.

**Why it doesn't work for next-item evaluation.** The likely reason is a mismatch between the loss and the metric (we didn't test other horizons). For a sequence of length 199 with horizon K=10, each position predicts its next 10 items. The next item (the diagonal) is 1 of 10 targets, so only 10% of the gradient signal targets the metric we evaluate on. The other 90% goes to predicting items 2-10 steps ahead.

**What Dense All Action is actually for.** At Pinterest the goal was temporal embedding stability. If the model can predict what the user does over the coming days, not just the next item, then user embeddings computed today are still useful for serving tomorrow. PinnerFormer's evaluation reflects this: it scores an embedding against the user's engagement over the following two weeks, and compares embeddings refreshed once, daily and in real time. That's a different objective from next-item HR@10. In PinnerFormer's own real-time comparison, Dense All Action still beat training on the next action alone (Recall@10 0.264 against 0.251, its Table 2), so the result above is about our simpler variant on MovieLens, not about their loss.

**HSTU's ML-20M results don't use Dense All Action.** The Zhai et al. (2024) ML-20M results (HR@10 0.3252) use standard next-item sampled softmax loss, as our v9 does.
