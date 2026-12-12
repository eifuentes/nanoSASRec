# nanoSASRec Walkthrough

A walkthrough of v1 to v10, plus an appendix on Dense All Action (v11), an earlier experiment kept for context. Each version builds on the one before and has a **Run** command that reproduces it and a **Takeaway**: what changed, the results, and what we learned. v1-v3 also show the full training output. v1-v4 train on MovieLens 1M and run on a laptop; v5-v10 train on MovieLens 20M on one GPU. Set `--device` to `cpu`, `mps` or `cuda` for your hardware.

Results name the commit they ran at. The ones from before v0.4.0 (`9bb88c6`, `227780d`, `eae5178` and a few more) are commits of the pull request that became v0.4.0; `git fetch origin pull/44/head` makes them available.

## Terms

- **BCE** (binary cross-entropy): scores each item as its own yes/no question.
- **Sampled softmax**: the true item competes with a set of random items for probability.
- **gBCE** (generalized BCE, from gSASRec): BCE with the positive's term reweighted to make up for sampling only a few negatives.
- **Pre-LN**: each sublayer reads `LayerNorm(x)` and adds its output back onto `x`. **Post-LN** normalizes after the add instead: `LayerNorm(x + sublayer(x))`.
- **ReZero**: a gate on each residual branch, one learned number that starts at zero, so every block starts switched off.
- **HSTU**: Zhai et al.'s 2024 recommender block, which replaces softmax attention with SiLU attention and a gate.
- **SiLU**: `x * sigmoid(x)`, a smooth ReLU. HSTU uses it in place of softmax and as φ1.
- **φ1**: HSTU's nonlinearity on the projections before attention.
- **Relative bias**: a learned number added to each attention score, read from how far apart two items are, in steps or in time (v7).
- **`now_ts`**: the time a prediction is made, which the time bias measures its gaps back from. The next item's timestamp in training, the time of the request when serving (v7).
- **Negatives per user / per position**: one random set of wrong items shared by every position of a user's sequence, or a fresh set at every position (v9).
- **L2 normalization and temperature**: scaling the output and item embeddings to length 1, so scores are cosine similarities, then dividing scores by a small number (the temperature) to sharpen the softmax (v9).
- **Point**: 0.01 of HR@10 or NDCG@10, so 0.3656 against 0.3247 is 4.1 points.
- **Full-catalog vs sampled evaluation**: ranking the held-out item against every item, or against 100 random ones (see Reading the Metrics).
- **A10**: the 24 GB NVIDIA GPU used for the ML-20M runs, 16 blocks included.

## Differences

Here are known differences from the original SASRec implementation.

- **Pre-LN block wiring**, `x + sublayer(LayerNorm(x))`. This is the formula in the SASRec paper (Section III-C), but the authors' released code wires it differently, and the difference decides whether depth works (v4 and v5). With pre-LN the gradients are well-behaved from the start of training (Xiong et al. ICML 2020), and it is what HSTU and PinnerFormer use.
- **Weight initialization** (v4-v7) uses a normal with `std=1/sqrt(d)` instead of the original's Xavier uniform. v8+ use HSTU's (std 0.02, item embeddings scaled by sqrt(d)).
- **Reversed positional embeddings.** The original counts positions forward; v4-v7 count backward from the prediction position, after Huang (2025, arxiv: 2504.09596), who argues positions should count back from the item being predicted. Because every sequence is left-padded to the same length, those two orders are the same table with its rows relabeled (v4). v8+ count forward from each user's oldest item, as HSTU does, which is a different numbering for every user with fewer than 199 items.
- **Padding.** v1-v7 mask only later positions in attention, so the padding slots before a short history stay visible as keys (they hold a position embedding and no item); the authors' code zeroes them. v8+ mask them, as HSTU does.

These are intentional choices, not bugs. v1-v3 keep PyTorch's default initialization and forward positions; v4-v7 apply both, and v4 explains why.

## Reading the Metrics

**Avg loss (Sampled Softmax, or SSM, v2/v4+):** Each training step, the model sees 1 correct item and N random wrong items (256 in every version) and has to pick the right one. The loss measures how badly it fails at this. If the model has no idea and guesses uniformly across 257 candidates, the probability of guessing right is 1/257 and the loss is -log(1/257) ≈ 5.55. As the model learns, it assigns higher probability to the correct item and the loss drops. The `~X% correct` in the training output is exp(-loss): roughly the probability the model gives the correct item among the 257 candidates.

v2, v4 and v6 write sampled softmax as explicit `exp/sum/log`, which mirrors the equation but breaks for large scores: `exp` overflows, or the probability rounds to 0 and its log is -infinity. v7+ use the stable `logsumexp` form of the same loss (`sasrec/loss.py`).

| Loss | ~P(correct) | What's happening |
|------|-------------|------------------|
| 5.5 | 0.4% | Guessing randomly |
| 3.0 | 5% | Starting to pick up signal |
| 2.0 | 14% | Learning real patterns |
| 1.0 | 37% | Strong preferences |

**Avg loss (BCE, v1/v3):** Instead of picking from a set, the model answers a yes/no question for each item independently: "is this the next item?" A coin flip gives 50/50 on each question, a loss of -log(0.5) ≈ 0.69. v1 adds the positive's and the negative's loss, so its chance level is 2 x 0.69 ≈ 1.39. Anything below that means the model is doing better than chance. Not directly comparable to SSM loss values since they measure different things. v1-v3's first-epoch losses sit far above chance (v2 starts at 17.8), because PyTorch's default init makes the first scores huge; v4's init fixes this. v3 averages the loss over the positive and its 256 negatives, so its chance level is about 0.69 and its values end much smaller (around 0.006).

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

**Validation metrics (during training):** HR@10 and NDCG@10 on the second-to-last item of each user. v1-v3 rank it against 100 sampled negatives, which is fast but inflates the numbers: ranking 1 item out of 101 is much easier than 1 out of 26,744, and sampled metrics can even change which of two models looks better (Krichene & Rendle, KDD 2020). v4+ validate on the full catalog, the same way as test. On ML-20M, validation HR@10 runs 3.3 to 3.8 points above test, probably because the test item is one step further from the training data. The gap is steady across versions, so validation is a trustworthy signal for picking models and checkpoints.

**Test metrics (final benchmark):** HR@10 and NDCG@10 on the last item of each user, given everything before it, measured against the full item catalog. The model ranks the ground truth against every item in the dataset, except items already in the user's history: 3,416 items for ML-1M and 26,744 for ML-20M. This is the number you compare against published papers. v1-v3 report sampled eval only, because they teach loss functions; v4+ report full-catalog test metrics.

**HR@10 (Hit Rate):** Did the ground truth item land in the top 10? Yes = 1, no = 0, averaged across all users.

**NDCG@10 (Normalized Discounted Cumulative Gain):** Not just "did it make the top 10?" but "how high?" A hit at rank r scores 1/log2(r+1): 1.0 at rank 1, 0.63 at rank 2, 0.39 at rank 5 and 0.29 at rank 10. So moving from rank 3 to rank 1 counts far more than moving from rank 10 to rank 8, which matches how people use a list: they click the first few results. An NDCG@10 of 0.22 with HR@10 around 0.37 means that when the ground truth makes the top 10, it lands around rank 2-3 on average.

**Is a gap real, or noise?** Every number in a results table is noisy in two ways. The test users happen to be these users, and other users like them would give a slightly different number. And another seed trains a slightly different model. `compare.py` checks a gap between two finished runs (v6+) in five steps:

1. Rank every user's held-out item with each run's last checkpoint, as training does.
2. For each user, take the difference d between the two runs' HR@10 (1 - 1, 1 - 0, 0 - 1 or 0 - 0). Its mean is exactly the gap in the table. Both runs see the same users, so the many users both get right or both miss cancel out; this is called a paired comparison.
3. **Test-set noise** is the standard error of that mean, std(d) / √n. With `--bootstrap`, resampling the users gives the same interval, as a check.
4. **Training noise** comes from extra seeds of one config: the standard deviation (std) of its HR@10 across seeds (`--seed-std`). Each table row is one run, so a gap between two rows carries the seed noise of both, √2 times that std.
5. We treat the two noises as independent, so their variances add: std of the gap = √(standard error² + 2 x seed std²). A run is ahead when the gap is more than 2 of those, about a 95% interval. Otherwise we call it a tie.

On ML-20M, test-set noise on a gap is about 0.09 points of HR@10 (138,493 users). Over seeds 42-44 of two configs at 8 blocks, v9 and v7 + v9's recipe, the seed std is 0.08 points of HR@10 (the two configs agree) and about the same for NDCG@10, validation and test pooled, and we use it for every config. Together, a gap between two single runs counts when it is more than about 0.3 points of HR@10 or 0.25 of NDCG@10. With k seeds of each config, compare their means: the seed term shrinks to 2 x seed std² / k, which for 3 seeds puts the bar at about 0.22 points of HR@10 and 0.16 of NDCG@10.

Design decisions are judged on validation. Test only describes the gaps a table reports; nothing is picked on it. Two caveats: a seed std from 3 seeds is a rough estimate (the true one could be half or several times as large), and across the dozen or so comparisons in these docs, one could come out "ahead" by chance at 95%. The paired test and its bootstrap check are standard in retrieval and recommendation evaluation, and so is judging a gap against seed noise ([PAPERS](PAPERS.md#is-a-gap-real-noise-in-evaluation)).

## v1: Vanilla SASRec + BCE Loss

### Run

`uv run python train_v1.py --device mps --epochs 200 --eval-every 20`

### Output

```text
Number Users: 6,040
Number Items: 3,416
Dataset Lengths: 6040 6040 6040
Model parameters: 211,500
Estimate batches per epoch: 47
[05:18:09] [Epoch 1/200] Avg loss: 5.1204 | Avg P(pos): 0.5452
[05:18:14] [Epoch 2/200] Avg loss: 3.5803 | Avg P(pos): 0.6073
[05:18:19] [Epoch 3/200] Avg loss: 2.6005 | Avg P(pos): 0.6300
[05:18:24] [Epoch 4/200] Avg loss: 1.9927 | Avg P(pos): 0.6468
[05:18:29] [Epoch 5/200] Avg loss: 1.6545 | Avg P(pos): 0.6535
...
[05:19:56] [Epoch 20/200] Avg loss: 1.0374 | Avg P(pos): 0.6652 | HR@10: 0.4315 NDCG@10: 0.2384
[05:21:27] [Epoch 40/200] Avg loss: 0.9867 | Avg P(pos): 0.6679 | HR@10: 0.4389 NDCG@10: 0.2436
[05:22:48] [Epoch 60/200] Avg loss: 0.9018 | Avg P(pos): 0.7079 | HR@10: 0.5238 NDCG@10: 0.2928
[05:24:01] [Epoch 80/200] Avg loss: 0.8257 | Avg P(pos): 0.7362 | HR@10: 0.5886 NDCG@10: 0.3362
[05:25:10] [Epoch 100/200] Avg loss: 0.7659 | Avg P(pos): 0.7585 | HR@10: 0.6459 NDCG@10: 0.3777
[05:26:14] [Epoch 120/200] Avg loss: 0.7075 | Avg P(pos): 0.7795 | HR@10: 0.6939 NDCG@10: 0.4146
[05:27:15] [Epoch 140/200] Avg loss: 0.6725 | Avg P(pos): 0.7910 | HR@10: 0.7162 NDCG@10: 0.4379
[05:28:15] [Epoch 160/200] Avg loss: 0.6466 | Avg P(pos): 0.7995 | HR@10: 0.7368 NDCG@10: 0.4596
[05:29:13] [Epoch 180/200] Avg loss: 0.6134 | Avg P(pos): 0.8106 | HR@10: 0.7493 NDCG@10: 0.4753
[05:30:09] [Epoch 200/200] Avg loss: 0.5885 | Avg P(pos): 0.8190 | HR@10: 0.7641 NDCG@10: 0.4975
[05:30:18] [Epochs 200] Test metrics: HR@10: 0.7348 NDCG@10: 0.4761

  Prediction demo (user 1):
    Recent history:  Bug's Life, A (1998), Antz (1998), Hunchback of Notre Dame, The (1996), Hercules (1997), Mulan (1998)
    Ground truth:    Pocahontas (1995)
    Model top-10:
       1. Babe (1995)
       2. South Park: Bigger, Longer and Uncut (1999)
       3. Groundhog Day (1993)
       4. American Beauty (1999)
       5. Willy Wonka and the Chocolate Factory (1971)
       6. Muppet Movie, The (1979)
       7. Little Mermaid, The (1989)
       8. Lady and the Tramp (1955)
       9. Lion King, The (1994)
      10. Chicken Run (2000)
```

### Takeaway

**What we built.** A causal Transformer decoder (SASRec) trained with binary cross-entropy loss and 1 negative per positive, evaluated with leave-one-out ranking against 100 random negatives. Each position attends to the items before it and predicts the next one, so a sequence gives one training signal per position, not one per user.

**What the metrics mean.** Validation HR@10 = 0.76 means that for 76% of users, the model ranked the actual next item in the top 10 of 101 candidates. NDCG@10 = 0.50 means that when it did, the item tended to land around position 2, not position 10.

**What's wrong: overconfidence.** BCE treats each item as its own yes/no question, "is this the next item?", and with one negative it only has to tell the true item apart from one random item. That is an easy question, so the model learns to say yes freely. Avg P(pos), averaged over real targets, ends at 0.82: on average the model is 82% sure the true item is next, even though it is one of 3,416 candidates, where a guess would be right about 0.03% of the time (1 in 3,416). Nothing in the loss makes candidates compete with each other, so the model can score many items about as high as the true one. That competition is what v2 adds.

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
[05:30:21] [Epoch 1/200] Avg loss: 17.8311 (~0.0% correct)
[05:30:23] [Epoch 2/200] Avg loss: 11.9883 (~0.0% correct)
[05:30:24] [Epoch 3/200] Avg loss: 9.0960 (~0.0% correct)
[05:30:26] [Epoch 4/200] Avg loss: 7.4636 (~0.1% correct)
[05:30:27] [Epoch 5/200] Avg loss: 6.5637 (~0.1% correct)
...
[05:30:57] [Epoch 20/200] Avg loss: 4.7700 (~0.8% correct) | HR@10: 0.4344 NDCG@10: 0.2396
[05:31:35] [Epoch 40/200] Avg loss: 4.5801 (~1.0% correct) | HR@10: 0.4641 NDCG@10: 0.2547
[05:32:13] [Epoch 60/200] Avg loss: 4.1059 (~1.6% correct) | HR@10: 0.6162 NDCG@10: 0.3663
[05:32:51] [Epoch 80/200] Avg loss: 3.8167 (~2.2% correct) | HR@10: 0.6757 NDCG@10: 0.4225
[05:33:29] [Epoch 100/200] Avg loss: 3.5781 (~2.8% correct) | HR@10: 0.7194 NDCG@10: 0.4709
[05:34:08] [Epoch 120/200] Avg loss: 3.3855 (~3.4% correct) | HR@10: 0.7392 NDCG@10: 0.5017
[05:34:46] [Epoch 140/200] Avg loss: 3.2820 (~3.8% correct) | HR@10: 0.7627 NDCG@10: 0.5235
[05:35:24] [Epoch 160/200] Avg loss: 3.1922 (~4.1% correct) | HR@10: 0.7712 NDCG@10: 0.5407
[05:36:02] [Epoch 180/200] Avg loss: 3.1098 (~4.5% correct) | HR@10: 0.7861 NDCG@10: 0.5605
[05:36:41] [Epoch 200/200] Avg loss: 3.0742 (~4.6% correct) | HR@10: 0.7978 NDCG@10: 0.5665
[05:36:49] [Epochs 200] Test metrics: HR@10: 0.7656 NDCG@10: 0.5447

  Prediction demo (user 1):
    Recent history:  Bug's Life, A (1998), Antz (1998), Hunchback of Notre Dame, The (1996), Hercules (1997), Mulan (1998)
    Ground truth:    Pocahontas (1995)
    Model top-10:
       1. Lion King, The (1994)
       2. Little Mermaid, The (1989)
       3. Lady and the Tramp (1955)
       4. Jungle Book, The (1967)
       5. Peter Pan (1953)
       6. Anastasia (1997)
       7. Rescuers Down Under, The (1990)
       8. Alice in Wonderland (1951)
       9. Sleeping Beauty (1959)
      10. Charlotte's Web (1973)
```

### Takeaway

**What we changed.** Only the loss function. The model is identical to v1: same SelfAttention, same AttentionBlock, same SASRec, except that v1's `predict()` helper is gone, because scoring now happens in the training loop. The changes that matter are in three places: `sample_batch` returns negatives shared by all of a user's positions, shape (batch, num_negs), instead of one per position, shape (batch, seq_len), and draws them with NumPy, with replacement; scoring uses a matmul to score every position against every negative; and BCE is replaced with sampled softmax.

**What sampled softmax does differently.** Instead of a separate yes/no question for each candidate (BCE), sampled softmax asks "which of these 257 items is the correct next one?" The positive competes directly against 256 negatives in one softmax. The probabilities must sum to 1, so the model can't say yes to everything: pushing one item up pushes the others down.

**Why the loss doesn't go to zero.** v2's loss dropped from 17.8 to 3.07 and was still falling slowly. That is expected. A model that spreads probability evenly over the 257 candidates has loss -log(1/257) ≈ 5.55, so 3.07 is well below chance. It can't reach zero, because picking the one true item out of 257 is genuinely uncertain. v1's BCE has no such floor and kept heading toward zero.

**Why NDCG improved more than HR.** v1 already put the ground truth in the top 10 of its 101 candidates for 76% of users; its weakness was where in the top 10. v2's candidates compete for probability, which pushes the ground truth toward ranks 1-3, and that is what NDCG rewards: validation NDCG@10 gains 0.069 against 0.034 for HR@10.

**Why shared negatives work.** Each user's 256 negatives are reused across all 199 positions in their sequence. An unseen item is unseen at every position, so there's no reason to sample different negatives per position. v2 trains no slower than v1 (about 7 minutes against 8 to 12 on a MacBook GPU) while scoring 256x more candidates.

**What's still wrong.** Sampled softmax with 256 negatives is better than BCE with 1, but it only approximates a softmax over the full catalog: each step sees 256/3,415 ≈ 7.5% of the items. Petrov & Macdonald (2023) showed that even sampled softmax is somewhat overconfident: its predicted probabilities run higher than the true ones. v3's gBCE takes a different route: it goes back to BCE and corrects the overconfidence directly, by shrinking the positive term according to how few negatives were sampled.

## v3: Generalized BCE Loss

### Run

`uv run python train_v3.py --device mps --epochs 400 --eval-every 20`

### Output

```text
Number Users: 6,040
Number Items: 3,416
Dataset Lengths: 6040 6040 6040
Model parameters: 211,500
Estimate batches per epoch: 47
[05:36:53] [Epoch 1/400] Avg loss: 2.4040 | Avg P(pos): 0.4723
[05:36:55] [Epoch 2/400] Avg loss: 1.3705 | Avg P(pos): 0.3710
[05:36:57] [Epoch 3/400] Avg loss: 0.7902 | Avg P(pos): 0.2712
[05:36:59] [Epoch 4/400] Avg loss: 0.4670 | Avg P(pos): 0.1986
[05:37:01] [Epoch 5/400] Avg loss: 0.2810 | Avg P(pos): 0.1432
...
[05:37:42] [Epoch 20/400] Avg loss: 0.0090 | Avg P(pos): 0.0054 | HR@10: 0.4311 NDCG@10: 0.2341
[05:38:31] [Epoch 40/400] Avg loss: 0.0082 | Avg P(pos): 0.0055 | HR@10: 0.4381 NDCG@10: 0.2393
[05:39:20] [Epoch 60/400] Avg loss: 0.0082 | Avg P(pos): 0.0056 | HR@10: 0.4397 NDCG@10: 0.2418
[05:40:09] [Epoch 80/400] Avg loss: 0.0081 | Avg P(pos): 0.0060 | HR@10: 0.4427 NDCG@10: 0.2472
[05:40:57] [Epoch 100/400] Avg loss: 0.0079 | Avg P(pos): 0.0078 | HR@10: 0.4930 NDCG@10: 0.2837
[05:41:45] [Epoch 120/400] Avg loss: 0.0077 | Avg P(pos): 0.0111 | HR@10: 0.5584 NDCG@10: 0.3273
[05:42:31] [Epoch 140/400] Avg loss: 0.0075 | Avg P(pos): 0.0153 | HR@10: 0.6081 NDCG@10: 0.3635
[05:43:19] [Epoch 160/400] Avg loss: 0.0073 | Avg P(pos): 0.0187 | HR@10: 0.6382 NDCG@10: 0.3894
[05:44:05] [Epoch 180/400] Avg loss: 0.0071 | Avg P(pos): 0.0223 | HR@10: 0.6609 NDCG@10: 0.4215
[05:44:51] [Epoch 200/400] Avg loss: 0.0070 | Avg P(pos): 0.0256 | HR@10: 0.6929 NDCG@10: 0.4479
[05:45:37] [Epoch 220/400] Avg loss: 0.0069 | Avg P(pos): 0.0298 | HR@10: 0.7099 NDCG@10: 0.4685
[05:46:23] [Epoch 240/400] Avg loss: 0.0068 | Avg P(pos): 0.0335 | HR@10: 0.7228 NDCG@10: 0.4848
[05:47:09] [Epoch 260/400] Avg loss: 0.0067 | Avg P(pos): 0.0365 | HR@10: 0.7409 NDCG@10: 0.5038
[05:47:54] [Epoch 280/400] Avg loss: 0.0066 | Avg P(pos): 0.0399 | HR@10: 0.7523 NDCG@10: 0.5154
[05:48:40] [Epoch 300/400] Avg loss: 0.0065 | Avg P(pos): 0.0415 | HR@10: 0.7583 NDCG@10: 0.5237
[05:49:27] [Epoch 320/400] Avg loss: 0.0065 | Avg P(pos): 0.0430 | HR@10: 0.7626 NDCG@10: 0.5309
[05:50:12] [Epoch 340/400] Avg loss: 0.0064 | Avg P(pos): 0.0471 | HR@10: 0.7720 NDCG@10: 0.5367
[05:50:57] [Epoch 360/400] Avg loss: 0.0064 | Avg P(pos): 0.0476 | HR@10: 0.7786 NDCG@10: 0.5421
[05:51:42] [Epoch 380/400] Avg loss: 0.0063 | Avg P(pos): 0.0497 | HR@10: 0.7760 NDCG@10: 0.5477
[05:52:27] [Epoch 400/400] Avg loss: 0.0063 | Avg P(pos): 0.0501 | HR@10: 0.7800 NDCG@10: 0.5503
[05:52:36] [Epochs 400] Test metrics: HR@10: 0.7579 NDCG@10: 0.5322

  Prediction demo (user 1):
    Recent history:  Bug's Life, A (1998), Antz (1998), Hunchback of Notre Dame, The (1996), Hercules (1997), Mulan (1998)
    Ground truth:    Pocahontas (1995)
    Model top-10:
       1. Lion King, The (1994)
       2. Little Mermaid, The (1989)
       3. Lady and the Tramp (1955)
       4. Jungle Book, The (1967)
       5. Peter Pan (1953)
       6. Fantasia (1940)
       7. Anastasia (1997)
       8. Sleeping Beauty (1959)
       9. Pocahontas (1995) <- hit
      10. 101 Dalmatians (1961)
```

### Takeaway

**What we changed.** Only the loss function, again. The model architecture is identical to v1 and v2, and v3 samples 256 negatives per user the same way v2 does. The diff from v2 is the loss: sampled softmax is replaced with generalized binary cross-entropy (gBCE). gBCE goes back to BCE's independent yes/no question for each item, then corrects BCE's overconfidence with one calibration parameter, `t`.

**What gBCE does differently.** With 256 sampled negatives, the model sees only α = 256/3,415 ≈ 7.5% of the items it should be ranked against. BCE trained this way learns probabilities that are far too high: it has no idea how many other items it never saw. gBCE fixes this by raising the positive's predicted probability to a power β, which is the same as multiplying the positive term by β: `-log(P^β) = β · -log(P)`. β comes from `t` and the sampling rate: `β = α · (t · (1 - 1/α) + 1/α)`. With `t = 0`, β = 1 and gBCE is plain BCE. With `t = 1`, β = α and the correction is complete. The paper's default, `t = 0.75`, gives β ≈ 0.31 here. As in the paper's reference code, the loss is the average of the positive term and the 256 negative terms.

**gBCE needs more epochs.** v1, v2 and v4 train for 200 epochs. v3 trains for 400, because at 200 it is still far from done:

| Loss (ML-1M, 256 negatives) | Epochs | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 |
|-----------------------------|--------|-----------|-------------|------------|--------------|
| v2: sampled softmax | 200 | 0.7978 | 0.5665 | 0.7656 | 0.5447 |
| plain BCE (`t = 0`, β = 1) | 200 | 0.7311 | 0.4842 | 0.6982 | 0.4591 |
| gBCE (`t = 0.75`, β ≈ 0.31) | 200 | 0.6944 | 0.4485 | 0.6704 | 0.4285 |
| **v3: gBCE (`t = 0.75`)** | **400** | **0.7800** | **0.5503** | **0.7579** | **0.5322** |

The 200-epoch rows are separate runs, so they differ slightly from epoch 200 of the 400-epoch output above.

The positive is one term out of 257, so the negatives dominate the early gradient. With either BCE variant, validation HR@10 sits near 0.44 for about 80 epochs, about what ranking by popularity scores (0.43), before the model starts using the sequence. (v4's initialization shortens plateaus like this one.) Shrinking the positive term further with β < 1 slows learning again, so at 200 epochs gBCE is behind plain BCE. Given 400 epochs, gBCE reaches sampled softmax on HR@10 (0.7579 against 0.7656) but stays behind on NDCG@10 (0.5322 against 0.5447). In the prediction demo, v3's top 10 is Disney animation, with the ground truth at rank 9.

**`t` and the number of negatives work together.** α is the fraction of negatives sampled, so the size of the correction depends on both knobs. With all 3,415 negatives, α = 1 and β = 1 for any `t`: there is nothing to correct. With 256 negatives and `t = 0.75`, β ≈ 0.31. With a single negative, β ≈ 0.25. `num_negatives` sets how big the gap is; `t` sets how much of it to close.

**What calibration buys, and what it doesn't.** gBCE's benefit is in the probability values themselves, which matter when you use a score as a probability, for example multiplying P(purchase) by price to estimate revenue. HR@10 and NDCG@10 only look at the order of the scores, so they can't show it. `Avg P(pos)` does move: over real targets at 200 epochs it is 0.026 for gBCE and 0.080 for plain BCE, both with 256 negatives, against 0.82 for v1 with one. More negatives already pull the probabilities down, and gBCE pulls them further. Lower isn't automatically better calibrated, though: calibration compares each probability with how often the item really is next, which the paper measures against the full catalog and this repo doesn't compute.

**Why NDCG trails sampled softmax.** gBCE scores each item on its own, without the competition between candidates that lifted v2's NDCG. If you only care about ranking, sampled softmax is the better and faster choice, which is why v4+ use it.

**What we learned about the loss.** v1-v3 hold the architecture fixed and change only the loss, and on ML-1M the loss alone moves the metrics this much. v1's overconfidence, v2's softmax fix and v3's calibration are all about how the training signal is shaped, not about how attention works. This matches Klenitskiy & Vasilev's 2023 finding that the loss, not attention, held SASRec back. Later versions show the architecture still has room (v6 and v7).

## v4: Implementation Refinements

### Run

`uv run python train_v4.py --device mps`

### Takeaway

**What changed.** Same sampled softmax loss as v2, plus five implementation refinements, full-catalog evaluation and resumable checkpoints. v4 is the last single-file version: v5 runs this same script, and v6+ import a shared `sasrec/` package.

**Results on ML-1M (200 epochs, dim=50, blocks=2, heads=1, seed=42, on a Modal A10 with `--device cuda`, commit `d9774e5`; a run on a Mac with `--device mps` lands within 0.5 points):**

| Metric (full-catalog) | v2 (SSM)* | v4 (SSM + refinements) |
|-----------------------|-----------|------------------------|
| Val HR@10 | 0.2414 | 0.3167 |
| Val NDCG@10 | 0.1311 | 0.1743 |
| Test HR@10 | 0.2303 | 0.2993 |
| Test NDCG@10 | 0.1268 | 0.1707 |

\*`train_v2.py` itself ranks against 100 sampled items. To compare the two on one metric, v2 was trained as is and the same model was then scored with v4's `evaluate` function, which takes it unchanged:

<details>
<summary>The script that produced the v2 column</summary>

```python
# Save as v2_full_catalog.py in the repo root, then run it like train_v2.py: uv run python v2_full_catalog.py --device cuda
import torch

import train_v2
import train_v4


def score_on_full_catalog(user, model, user_train, user_valid, user_test, num_items, max_len, device, titles):
    with torch.no_grad():
        for mode in ("valid", "test"):
            hr, ndcg = train_v4.evaluate(
                model.eval(), user_train, user_valid, user_test, len(user_train), num_items, max_len, device, mode=mode
            )
            print(f"full catalog, {mode}: HR@10 {hr:.4f} NDCG@10 {ndcg:.4f}")


train_v2.demo = score_on_full_catalog  # train_v2.main() calls demo() with the trained model when it finishes
train_v2.main()
```

</details>

The refinements add about 7 points of HR@10: 7.5 on validation and 6.9 on test.

Look at what the kind of evaluation does to one model. Ranked against 101 items, v2's validation HR@10 is 0.79. Ranked against all 3,416 items, the same model's is 0.24. Only the full-catalog number says how often the right movie would make a real top 10.

For reference, Zhai et al. (2024) report SASRec on ML-1M at HR@10 0.2853 and NDCG@10 0.1603 with full-catalog eval. Our v4 is higher (0.2993), but the numbers aren't directly comparable: our ML-1M drops items with fewer than 5 ratings (3,416 items), and theirs keeps the full catalog (3,706 items).

**What the refinements do and why they matter:**

- **Normal weight init with `std=1/sqrt(d)`** is likely the biggest contributor; we didn't ablate the refinements one at a time. (The code calls `trunc_normal_`, but its default cutoffs at ±2 are far outside this range, so nothing is cut; [DETAILS](DETAILS.md#a-stray-weight-in-the-v4-v7-init) covers one corner case.) PyTorch initializes embeddings from N(0,1), so each element has variance 1. The model scores an item by a dot product of its output, which a LayerNorm keeps at about unit scale per feature, with the item's embedding. Over dim=50 that dot product has variance about 50, so the first scores land around ±7 (sqrt(50)), and the sampled softmax starts far from chance. Attention itself is fine: each block normalizes its input before the queries and keys, so the embedding scale never reaches the attention scores. With `std=1/sqrt(d)` the first scores start near unit scale. v2 started at loss 17.8 against 5.55 for guessing; v4 started at 5.4 and passed v2's final full-catalog validation HR@10 (0.24) between epochs 40 and 60 of 200.
- **Reversed positional embeddings** number positions back from the prediction, so index 0 is always the most recent item. Huang (2025, arxiv: 2504.09596) argues positions should count back from the item being predicted, and reversing the window does that for the last position. Here it changes nothing: every sequence is left-padded to the same length, so forward numbering already puts the prediction in a fixed slot, and the two orders are the same table with its rows relabeled. Reversal matters when sequence lengths vary, as with right padding.
- **Attention weight dropout** was missing in v1-v3. Standard Transformer implementations (e.g. tensor2tensor) apply dropout to the attention weights after softmax, not just to the output. One line, standard practice.
- **Two cleanups:** the causal mask is built once as a registered buffer instead of every forward pass, and the feed-forward activation and hidden size are configurable.

**One more detail, kept from v1: how each block is wired.** Every version uses pre-LN blocks. Each sublayer (attention, then the feed-forward network) reads `LayerNorm(x)`, and its output is added back onto `x` itself. That is the formula in the SASRec paper, but the authors' released code ([kang205/SASRec](https://github.com/kang205/SASRec)) wires it differently in two places, shown dotted below.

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

**Why the code and the paper differ.** The authors' attention and feed-forward functions come from an earlier TensorFlow Transformer ([Kyubyong/transformer](https://github.com/kyubyong/transformer)). That Transformer was post-LN: the residual add and the LayerNorm sit inside each function. The SASRec code comments out the inner LayerNorm and normalizes the queries before the call instead. The residual add stayed inside, so it now adds back the normalized queries, and the keys and values, passed in separately, stay unnormalized. That looks like a side effect of moving the LayerNorm rather than a design choice, but the authors haven't said.

Others have noticed the mismatch. [pmixer/SASRec.pytorch#47](https://github.com/pmixer/SASRec.pytorch/issues/47) (2025) points it out, and that port has used standard LayerNorm since; they compared at 2 and 3 blocks, where the wirings are close. Many ports still copy the original wiring, among them RecTools' default SASRec layer and the code behind gSASRec. As far as we found, nobody had tied it to SASRec's collapse with depth, which v5 does.

**The lesson.** v1-v3 proved the loss function matters. v4 shows implementation details matter too: about 7 points of full-catalog HR@10 (0.24 to 0.32 on validation) from changes that didn't touch the loss or model capacity. D'Ercoli et al. (2025), re-implementing SASRec and a successor on one codebase, also suspect implementation details behind gaps between papers.

## v5: Scaling to ML-20M

### Run

`bash train_v5.sh cuda`

This preprocesses ML-20M and runs everything below in one pass, about 23 A10-hours in all. First, three 3-epoch runs at 8 blocks test each wire on its own (about 15 minutes each). Then, at 2, 4, 8 and 16 blocks, it trains the pre-LN block and the authors' block, shallow depths first.

The 100-epoch v5 rows in v6, v10 and the README re-run the pre-LN commands with `--epochs 100`, which resumes each 50-epoch run, e.g. `uv run python train_v4.py --dataset ml-20m --dim 256 --heads 8 --blocks 8 --num-negatives 256 --epochs 100 --eval-every 10 --device cuda`.

### Takeaway

**What changed.** No new code. v5 runs `train_v4.py` at different depths (2, 4, 8, 16 attention blocks) on a much larger dataset, with both block wirings from v4. Two things scale up at once: we jump from ML-1M (6K users, 3.4K items) to ML-20M (138K users, 27K items), and from dim=50 to dim=256 with 8 attention heads. The catalog, embedding size (256), sequence length (200) and batch size (128) match Zhai et al.'s (2024) ML-20M setup.

**Results on ML-20M (50 epochs, dim=256, heads=8, batch=128, seed=42, full-catalog eval, one A10 GPU):**

| Blocks | Params | Test HR@10 | Test NDCG@10 | Time/epoch |
|--------|--------|------------|--------------|------------|
| 2 | 7.7M | 0.2827 | 0.1624 | ~63s |
| 4 | 8.5M | 0.2945 | 0.1711 | ~116s |
| 8 | 10.1M | 0.3068 | 0.1803 | ~213s |
| 16 | 13.2M | 0.3135 | 0.1859 | ~418s |

**Depth pays off, with diminishing returns.** Every step up in depth helps, and going from 2 to 16 blocks improves HR by +10.9% and NDCG by +14.5%. But each doubling costs about 2x the training time for a similar or smaller gain: 16 blocks take 6.6x the time of 2. Validation HR@10 was still rising at epoch 50 for every depth, so these runs are not fully converged; v6 and v10 compare against them at 100 epochs. v6 asks whether we can get more from the depth we already have.

**Depth only pays off with pre-LN wiring.** Two papers report plain SASRec collapsing when it gets deep: Guo et al. (2024) from 4 blocks on ML-20M, and eSASRec (Tikhonovich et al., 2025), whose 8-layer SASRec baseline scores HR@10 0.0465. eSASRec's baseline runs on RecTools' port of the SASRec authors' released code, which is wired differently from ours (see v4). Guo et al. say their SASRec "applies [the residual connection] after layer normalization", which matches the authors' code; their repository has no code, so we can't check the keys and values. Running the same sweep with both wiring flags flipped reproduces the collapse:

| Blocks | Pre-LN (v5) Test HR@10 | Pre-LN NDCG@10 | Authors' code Test HR@10 | Authors' code NDCG@10 |
|--------|------------|--------------|------------|--------------|
| 2 | 0.2827 | 0.1624 | 0.2880 | 0.1655 |
| 4 | 0.2945 | 0.1711 | 0.2968 | 0.1722 |
| 8 | 0.3068 | 0.1803 | **0.0447** | **0.0210** |
| 16 | 0.3135 | 0.1859 | **0.0418** | **0.0201** |

At 2 blocks the authors' wiring is slightly ahead, at 4 they tie, and from 8 blocks it stops improving early. Its training loss sits at about 3.07 from the third epoch to the last, below chance (5.55) but far above pre-LN's 1.62 after 3 epochs. Validation tells the same story. Its 8-block HR@10 (0.0447) lands next to eSASRec's 0.0465, so eSASRec's collapse very likely comes from the block wiring, not from SASRec itself. Guo et al. describe the same wiring, but without their code we can't confirm it for theirs ([the investigation](https://github.com/eifuentes/nanoSASRec/issues/32)).

**Either change alone is enough to collapse.** Because the collapse shows from the first epoch, 3 epochs at 8 blocks are enough to test each change on its own:

| 8 blocks, after 3 epochs | Training loss | Val HR@10 |
|--------------------------|---------------|-----------|
| Pre-LN | 1.62 | 0.1981 |
| Residual from `LayerNorm(x)` only (`--attention-block-residual-from normed`) | 3.09 | 0.0454 |
| Keys and values from `x` only (`--attention-block-kv-from input`) | 3.09 | 0.0436 |

These are one seed each. The gaps, about 0.20 against 0.045, are far beyond the seed-to-seed spread. Guo et al. see the collapse from 4 blocks; we see a tie at 4. They don't state the loss their SASRec trains with, so we can't say whether the loss explains that difference. Their "Llama-style" fix moves the residual back onto `x` and recovers part of the lost accuracy (HR@10 0.138 at 8 blocks against 0.033), which fits the keys-and-values change collapsing on its own here, but without their code we can't confirm it. v6 shows a fix that works on either wiring.

## v6: Gated Residuals

### Run

`uv run python data.py --dataset ml-20m` once, if v5 hasn't already, then `uv run python train_v6.py --device cuda`

### Takeaway

v6 is the first version to import the shared `sasrec/` package. The package keeps only the pre-LN wiring, the one that scales in v5; v4's wiring flags stay in `train_v4.py`. From v6 on, matrix multiplies on CUDA run in TF32, as in HSTU's ML-20M setup ([DETAILS](DETAILS.md#tf32)); `--no-tf32` turns it off.

**The problem with stacking blocks.** Each attention block transforms the input and adds its result back to a residual stream that flows through the whole model. With 2 blocks, this works fine. With 8, you have 8 randomly initialized transformations all adding noise to the stream before any of them have learned anything useful. The original item embeddings get buried. Training eventually sorts this out, but early epochs are wasted fighting through noise.

**ReZero's fix is simple.** Scale each sublayer's output (attention and feed-forward) by its own learnable scalar, initialized to zero. At the start of training, every block is zeroed out, so the residual stream is just clean item embeddings flowing through. As training progresses, each scalar grows from zero, gradually turning on blocks as they learn something worth adding. The model decides for itself how much each block should contribute and when. Total cost: 16 extra parameters for 8 blocks.

**Results on ML-20M (dim=256, heads=8, 100 epochs, seed=42, full-catalog eval; commit `9bb88c6`):**

| Config | Blocks | Params | Test HR@10 | Test NDCG@10 |
|--------|--------|--------|------------|--------------|
| v5 | 2 | 7.7M | 0.2888 | 0.1640 |
| v5 | 8 | 10.1M | 0.3164 | 0.1847 |
| v5 | 16 | 13.2M | 0.3251 | 0.1928 |
| v6 (ReZero) | 8 | 10.1M | **0.3247** | **0.1922** |

ReZero at 8 blocks matches plain SASRec at 16 blocks (0.3247 against 0.3251; validation 0.3590 against 0.3594), with 3.2M fewer parameters and less than half the time per epoch (181s against 418s; TF32 accounts for part of that, since v5 at 8 blocks takes 213s). 16 scalar parameters buy as much as doubling the depth.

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

**Two kinds of gate.** ReZero's gate is a fixed number per sublayer, the same for every input; SkipInit and LayerScale are close relatives ([PAPERS](PAPERS.md#depth-scaling-and-residual-stabilization)). LiGR, which eSASRec uses, computes its gate from the input: `x + σ(W·x) ⊙ F(LayerNorm(x))`, a learned value per feature and per position. It starts near 0.5, so it halves each sublayer's output instead of switching it off.

`train_v6.py --residual-gate` picks the gate: `none` (v5's block) or `rezero` (the default). A LiGR gate isn't implemented ([the issue that tracks it](https://github.com/eifuentes/nanoSASRec/issues/42)); the LiGR preprint itself was withdrawn by its authors in 2026 ([PAPERS](PAPERS.md#depth-scaling-and-residual-stabilization)).

**What each block does before any training.** Here is how far each of the 8 blocks moves the stream at initialization, as a multiple of the stream's own size (0 means the block passes its input through unchanged):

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
print([round(m, 2) for m in moved])  # [8.69, 1.42, 0.87, 0.6, 0.55, 0.44, 0.42, 0.42]
```

| 8 blocks, at initialization | Block 1 | Block 2 | Block 4 | Block 8 | After training |
|-----------------------------|---------|---------|---------|---------|----------------|
| Pre-LN, no gate (v5) | 8.69 | 1.42 | 0.60 | 0.42 | trains |
| Pre-LN + ReZero (v6) | 0 | 0 | 0 | 0 | trains |
| Authors' code, no gate | 13.25 | 0.79 | 0.87 | 1.02 | collapses |
| Authors' code + ReZero | 10.38* | 0 | 0 | 0 | trains (3-epoch check) |

The first row is the snippet's output. The second comes from setting `residual_gate="rezero"`. The authors'-code rows were measured the same way on an earlier version of this code that had both the wiring flags and ReZero ([the same investigation as in v5](https://github.com/eifuentes/nanoSASRec/issues/32)). The shared package now keeps only the pre-LN wiring, so the snippet can't rebuild them.

\*The authors' block starts by normalizing the small item embeddings, which scales them up without changing their direction.

Plain pre-LN is not a pass-through: its first block outweighs the item embeddings almost 9 to 1. These are the buried embeddings described above. Pre-LN still trains, because its residual stream is a plain sum that nothing re-normalizes, and each later block's share of it shrinks. The authors' block keeps moving the stream by about its full size at every block. With ReZero, every block starts as a pass-through on either wiring, and ReZero gets the authors' block past the first epochs too. In a one-off run at 8 blocks (from that investigation, with 512 negatives, where chance is 6.24), its loss after 3 epochs is 1.88 with ReZero, the same as v6, against 3.74 without. These numbers describe the start of training only; we haven't measured why the authors' block then stays stuck.

## v7: Relative Position & Time Bias

### Run

`uv run python train_v7.py --device cuda`

### Takeaway

**Why.** Absolute position embeddings say which slot an item sits in, not how long ago it happened. A relative bias lets attention depend on both how many steps back an item is and how much time has passed.

**What changed.** v7 keeps v6's SASRec block and adds a learned number to every attention score, read from how far apart the two items are: in steps, and in time. This is the bias HSTU uses, tried here on SASRec first, so that v8 is mostly a change of block.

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

**Time gaps are measured from "now".** A recommendation is made at some moment, and how long the user has been away matters: 10 seconds after their last rating they are mid-session, 3 weeks later they are starting fresh. So each position measures its time gaps back from the moment it predicts, not from its own item. Position `i` predicts item `i+1`, so its gap to item `j` is `ts[i+1] - ts[j]`, as in HSTU. The model reads one more timestamp than items: each item's time, then `now_ts`, the time the last position predicts at.

```
items:       Alien     Heat      Fargo
timestamps:  7:00:00   7:00:40   7:01:10   now_ts
"now" for:             Alien     Heat      Fargo
```

In training, each position's "now" is the next item's timestamp, so a batch's timestamps are simply those of the whole sequence. In a live system, `now_ts` is the time of the request. MovieLens has no request log, so evaluation passes the held-out item's own timestamp. That is more exact than a live system gets: it knows when the request arrived, not when the user will act on the answer.

**What "now" is worth, and how much of that is MovieLens.** Before this became the only mode, we trained v9 (HSTU) and v7 with v9's recipe both ways at 8 blocks: without a "now" (gaps from each position's own item, `ts[i] - ts[j]`) and with it. Then we grouped users by how long after their last input item they rated the held-out one ([this issue](https://github.com/eifuentes/nanoSASRec/issues/45) has every table). Test HR@10 for v9:

| Time since the last item | Users | Without "now" | With "now" | Gain (points) |
|--------------------------|-------|---------------|------------|---------------|
| same second | 20.6% | 0.5795 | 0.6373 | +5.8 |
| 1 second to 1 hour | 69.9% | 0.3032 | 0.3123 | +0.9 |
| over 1 hour | 9.5% | 0.1023 | 0.1995 | +9.7 |
| all users | 100% | 0.3411 | 0.3685 | +2.7 |

v7 with v9's recipe gains about the same, 2.8 points: 0.3452 to 0.3733. On validation, v9 goes from 0.3787 to 0.4051 and v7 with the recipe from 0.3813 to 0.4096. These are earlier runs than the release rows in v9's table (0.3671 and 0.3713, same settings and seed); the 0.1 to 0.2 points between them are run-to-run noise.

- **Users who come back after an hour or more gain the most.** Their hit rate about doubles, and a live system gets this too, because it knows how long the user has been away. They are 1 in 10 users here and add 0.9 of the 2.7 points.
- **Same-second ratings are a MovieLens quirk.** In ML-20M, 31% of ratings share an exact second with another rating by the same user, and 8.6% sit in groups of five or more, so the site must have saved them together. A gap of 0 tells the model the held-out item was saved with the last one. No request can happen between the two, so a live system never sees this case. It adds 1.2 points.
- **In between, the gain is small and needs an accurate time.** We scored the same models again with `now_ts` moved 1 minute earlier (never before the last input item). Over all users the gain shrank from 2.7 points to 0.3 on test (0.3441, against 0.3411 with no "now"), and on validation it fell below the model with no "now" (0.3669 against 0.3787). For gaps over a day, a time 1 hour early cost nothing. Gaps are bucketed on a log scale, so what matters is the error relative to the gap.

Two lessons for your own data. Train on the time you will have when serving: log the request time and use it as `now_ts`, because a model trained on exact times and given a slightly wrong one did no better than a model with no "now" at all. And read our time-aware numbers (v7 onward) with this in mind: of the 2.7 points "now" adds on the MovieLens test set, 1.2 come from same-second ratings and 0.6 more need a time accurate to seconds.

**Same-second ratings also come in movie-ID order.** MovieLens-20M's ratings file lists each user's ratings by movie ID, and `data.py` keeps the file's order for ratings with the same timestamp, as eSASRec's shared split does. So inside a same-second group, the next movie always has a higher ID than the one before it: in all 4.1 million such pairs in training, and for the held-out movie of every one of the 20.6% of users in the first row of the table above. Nothing the user did put them in that order; the file did. Here are one user's last six ratings as the file lists them:

| Timestamp | Movie ID | Movie | In our split |
|-----------|----------|-------|--------------|
| 858275783 | 135 | Down Periscope (1996) | training |
| 858275783 | 628 | Primal Fear (1996) | training |
| 858275783 | 802 | Phenomenon (1996) | training |
| 858275917 | 140 | Up Close and Personal (1996) | training |
| 858275917 | 719 | Multiplicity (1996) | validation |
| 858275917 | 743 | Spy Hard (1996) | test |

Nobody knows which of the last three this user rated last. The file's order makes it the one with the highest ID, for this user and every other, so a model that has just read movie 719 with a gap of 0 seconds can rule out every movie with a lower ID. The models learn exactly that. We scored the release models again with only that order changed (test HR@10, 8 blocks, seed 42; [the study](https://github.com/eifuentes/nanoSASRec/issues/51)):

| Test HR@10 | v9 | v7 + v9's recipe | v6 (reads no time) |
|------------|----|------------------|--------------------|
| All users, the split as it is | 0.3671 | 0.3713 | 0.3247 |
| Users whose last two ratings share a second (20.6%) | 0.6376 | 0.6349 | 0.5551 |
| The same users, with those two movies swapped | 0.3264 | 0.3235 | 0.4359 |
| Everyone else (79.4%) | 0.2969 | 0.3030 | 0.2650 |
| All users, each user's last same-second group in random order | 0.3224 | 0.3273 | 0.3074 |

Swapping the two movies changes no timestamp and no time gap, yet for the time-aware models those users' hit rate halves, to about the level of everyone else. v6 leans on the order too, less: it can see that the IDs in a batch of ratings rise, but not that the next rating shares their second. These models were trained on the ordered data, so the swap also misleads them, and the drop overstates what the order is worth.

So we trained v9 again on a copy of the split with every same-second group in random order (8 blocks, 100 epochs, seed 42, commit `8a6ef6b`). It scores 0.3516 on test and 0.3814 on validation, against 0.3671 and 0.4047 on the file-order split: the order is worth about 1.5 points of test HR@10 to v9, and 2.3 on validation. For this model the swap changes nothing (0.5371 against 0.5368 for the same-second users), and those users still score far above everyone else (0.3035): that two ratings were saved together is real information, their order in the file was not.

What follows from this:

- **The same-second gain above is partly this order**, not only knowing that two ratings were saved together.
- **Every ML-20M number on a split that keeps file order carries it**, ours and eSASRec's, from v5 on, and the time-aware ones most, because a gap of 0 is what tells the model it is inside such a group.
- **HSTU's own preprocessing doesn't keep the order of ties**, which is the largest of the reasons its published numbers sit below ours ([README](README.md#how-these-compare-with-published-results)).
- **SASRec's lead over HSTU doesn't come from it.** v7 with the recipe is ahead of v9 among everyone else (0.6 points) and with the groups shuffled (0.5), and level with it among the same-second users.

**The lesson is about building datasets, and it is an anti-pattern to avoid in your own.** A sort that looked harmless ("by time, ties in file order") gave the model a strong hint about the answer for a fifth of the test users, and nothing in the training curves or the metrics shows it; we found it only by asking why our numbers sat above the paper's. When you build a dataset for a recommender, check what order events with the same timestamp arrive in, where that order comes from, and whether a live system would have it. If it wouldn't, break ties at random, or with something the system really knows. More generally, be suspicious of any input that is more exact at evaluation than it will be when serving; the same-second gaps above are the same kind of problem.

We leave the split as it is. There is no right order for ratings saved in the same second: HSTU's preprocessing leaves it arbitrary, eSASRec's keeps the file's, and a shuffle is one more arbitrary choice. Every model in this curriculum trains and is scored on the same split, so the comparisons between versions, which are what the curriculum is for, hold. Only the absolute numbers, and comparisons with numbers from other splits, need the caveat.

**What each piece of the bias is worth.** v7 without one piece at a time (8 blocks, 100 epochs, seed 42, commit `b910df8`):

| Config | Validation HR@10 | Validation NDCG@10 | Test HR@10 |
|--------|------------------|--------------------|------------|
| v7: position bias, time bias and absolute positions | **0.3996** | **0.2373** | **0.3656** |
| No time bias (`--rel-time-bias none`) | 0.3640 | 0.2120 | 0.3303 |
| No position bias (`--rel-pos-bias none`) | 0.3977 | 0.2362 | 0.3639 |
| No absolute positions (`--no-abs-pos-emb`) | 0.3973 | 0.2351 | 0.3616 |

- **Time does nearly all the work.** Without the time bias, v7 loses 3.6 points of validation HR@10. Without the position bias it loses 0.19, and without absolute positions 0.23: both ties. On test, dropping absolute positions costs 0.40, beyond the noise, but nothing is picked on test. Guo et al. (2024) also find time matters more than position.
- **v7 keeps all three**, as HSTU does, so that v8 changes the layer and little else. The position bias costs 1,592 parameters and the absolute positions 50,944.

An earlier round of these runs (commit `227780d`, before time gaps were measured from "now", validation at epoch 70) compared bucket layouts: T5's (Raffel et al. 2020; in the causal form its implementation uses, 16 exact buckets, then 16 log-spaced) and HSTU's tie within 0.15 points, for both distances and time gaps, so v7 uses HSTU's.

**Results on ML-20M (8 blocks, dim 256, heads 8, 100 epochs, seed 42; v6 at commit `9bb88c6`, v7 at `b910df8`):**

| Config | Test HR@10 | Test NDCG@10 |
|--------|------------|--------------|
| v6 (ReZero) | 0.3247 | 0.1922 |
| v7 (+ relative bias) | **0.3656** | **0.2202** |

The bias adds 4.1 points of test HR@10 (4.1 on validation too: 0.3996 against 0.3590), for 2,624 parameters and about 25% more time per epoch (224s against 181s). A few thousand parameters that say when things happened are worth far more than doubling the depth was in v5. Without a "now", in v0.4.0, the same bias added 1.3 points; read the difference with the two MovieLens caveats above, same-second ratings and their movie-ID order.

## v8: HSTU

### Run

`uv run python train_v8.py --device cuda`

### Takeaway

**What is HSTU?** HSTU (Hierarchical Sequential Transduction Unit) is the sequential recommendation block introduced by Zhai et al. (2024) at Meta, who report deploying it in production. v8 writes the layer the way the paper's ML-20M results use it, in `sasrec/model/hstu.py`:

```
normed      = LayerNorm(x)
U, V, Q, K  = split(SiLU(normed · W))      one projection to 4 x dim, then SiLU
A           = SiLU(Q·Kᵀ + bias) / n        no softmax, no 1/sqrt(d)
y           = x + Linear(Dropout(U ⊙ LayerNorm(A·V)))
```

Three things change from SASRec's block:

1. **SiLU replaces softmax.** Softmax makes the weights sum to 1, so attending more to one item means attending less to the others. SiLU weighs each item on its own, so the model can attend strongly to several at once.
2. **A LayerNorm after attention.** Without softmax the output isn't bounded, so it is normalized before use.
3. **A gate replaces the feed-forward network.** U, computed from the block's input, multiplies the attention output feature by feature. Because U already gates the block, HSTU has no ReZero.

v8 keeps v7's loss. Along with the block come HSTU's input (item embeddings × sqrt(d), forward positions), init and bias layout (one bias per layer, shared by its heads, where v7 has one per head, shared by all blocks). HSTU also masks padding slots in attention, which v1-v7 leave visible as keys. The tables below test most of these one at a time; forward against reversed positions isn't tested. v8 counts from each user's oldest item, so unlike v4's case this isn't a relabeling of the reversed table for the roughly 80% of users with fewer than 199 items.

**The details.** v8 follows the setup behind the paper's ML-20M results, including details the paper's text doesn't spell out. Each detail below has a flag that switches it to an alternative. These ablations (validation, 8 blocks, seed 42, commit `227780d`) trained with 512 negatives per user, before the switch to 256, and measured time gaps without a "now"; v8 itself scored 0.3769 at epoch 70.

| Detail | HSTU (v8 default) | Flag | Validation HR@10 | Change |
|--------|--------------------------|------|------------------|--------|
| φ1 | SiLU | `--phi1 swish-layernorm` | 0.3816 | +0.47 |
| LayerNorms | no learned scale or shift | `--norm-affine` | 0.3795 | +0.26 |
| Residual | plain `x + y` | `--residual-gate rezero` | 0.3761 | -0.08 |
| Absolute positions | added | `--no-abs-pos-emb` | 0.3751 | -0.18 |
| Init | std 0.02, item embeddings x sqrt(dim) | `--init sasrec` | 0.3640 at epoch 50 | -0.92 |
| Input LayerNorm | the projection reads `LayerNorm(x)` | `--no-input-norm` | diverged | |

Only φ1 (+0.47), the init (-0.92) and the input LayerNorm (diverged) are beyond the noise between two single runs (about 0.3 points, [Reading the Metrics](#reading-the-metrics)); the other three are ties.

- **φ1.** SwishLayerNorm, `h ⊙ sigmoid(LayerNorm(h))`, a common alternative that normalizes inside the projection, is the best single change here. HSTU doesn't use it on the projection, so v8 keeps SiLU. v9 shows the gain doesn't survive HSTU's training recipe.
- **LayerNorms.** HSTU's have no learned scale or shift. Adding them ties here (+0.26), and v9 shows even that doesn't survive the recipe.
- **Init.** HSTU's std 0.02 is much smaller than SASRec's 1/sqrt(256) = 0.0625. Scaling the item embeddings by sqrt(dim) brings them back to about 0.28 per feature, large next to each block's first output. SASRec's init without that scale is clearly worse (the gap was clear at epoch 50, so this run wasn't extended).
- **Input LayerNorm.** Without it, the projection reads the raw residual stream, the wiring that collapses SASRec at 8 blocks (v5). Here the loss turned NaN at epoch 16. A layer without the input LayerNorm does train if it has another stabilizer, and each of these alone is enough (30 epochs, validation HR@10, against 0.3658 for v8):

  | No input LayerNorm, plus | Validation HR@10 at epoch 30 |
  |--------------------------|------------------------------|
  | ReZero | 0.3504 |
  | SwishLayerNorm φ1 | 0.3645 |

  ReZero keeps it stable but learns slower. The SwishLayerNorm φ1 normalizes inside the projection, so it nearly replaces the input LayerNorm.

**Details that made no difference.** Four more details were tested the same way and tied, so v8 keeps HSTU's version and has no flag for them:

| Switched back to | Validation HR@10 | Change |
|------------------|------------------|--------|
| A bias per head instead of one shared by all heads | 0.3773 | +0.04 |
| No division by n | 0.3762 | -0.07 |
| One bias shared by all layers instead of one per layer | 0.3751 | -0.18 |
| SASRec's dropout (on the attention weights and after the output projection) | 0.3742 | -0.27 |

Dividing by n was expected to do nothing: n is the padded sequence length, a constant, and the LayerNorm after attention undoes a constant scale.

**Heads.** HSTU's ML-20M setup uses 4 heads of 64 dimensions. v8 uses 8 heads of 32, like v5-v7. With 4 heads, v8 scored 0.3668 at epoch 50 against 0.3732 (same older runs as the tables above), behind at every evaluation, though about 15% faster per epoch.

**What stays ours.** v8 ends in a LayerNorm and keeps v7's loss (256 negatives per user, temperature 1). HSTU ends in L2 normalization instead, part of the training recipe that v9 adds.

HSTU trains with AdamW and no weight decay, which is the same as our Adam.

**Results on ML-20M (8 blocks, dim 256, heads 8, 100 epochs, seed 42; commit `b910df8`):** Time gaps are measured from `now_ts`; read these with v7's MovieLens caveats.

| Config | Test HR@10 | Test NDCG@10 |
|--------|------------|--------------|
| v7 (SASRec + relative bias) | **0.3656** | **0.2202** |
| v8 (HSTU) | 0.3582 | 0.2154 |

With the same loss, HSTU's layer is 0.7 points behind SASRec's block on test and 0.8 on validation (0.3913 against 0.3996), beyond the noise. On its own, the layer doesn't explain HSTU's results.

## v9: HSTU's Training Recipe

### Run

`uv run python train_v9.py --device cuda`

### Takeaway

**What changed.** v9 is v8's model with the loss settings from HSTU's ML-20M setup:

- **L2 normalization.** Output and item embeddings are scaled to unit length, so scores are cosine similarities in [-1, 1] and an item can't score high just by having a large embedding. It replaces the final LayerNorm.
- **Temperature 0.05.** Scores are divided by 0.05 before the softmax, so they span [-20, 20] instead of [-1, 1].
- **Negatives drawn per position.** Each position gets its own 256 random negatives from the whole catalog, instead of one set per user, shared by all positions and filtered against the user's history.
- **Collision masking.** An unfiltered negative can be the target itself; its score is masked so the model isn't pushed away from the right answer.

HSTU's ML-20M setup uses 128 negatives. v9 uses 256, eSASRec's number, which did better (below).

**How many negatives, and does the recipe help?** Validation HR@10 at epoch 50, 8 blocks, seed 42. The model code is the same in every run (commits `227780d`, `2ad5293` and `eb9f661`), and time gaps are measured without a "now".

| Loss | 128 per position | 256 per position | 512 per position | 512 per user |
|------|------------------|------------------|------------------|--------------|
| v9's recipe (L2, temperature 0.05) | 0.3658 | 0.3752 | 0.3791 | 0.3651 |
| v8's loss (no L2, temperature 1) | 0.3578 | 0.3677 | 0.3751 | 0.3732 |

- **The number of negatives matters most.** 128 to 256 adds about 1 point with either loss. 512 adds a little more with the recipe (0.3791 against 0.3752 at epoch 50, 0.3832 against 0.3773 at epoch 70), but no published ML-20M setup uses 512, so v9 stays at 256.
- **The recipe helps when negatives are drawn per position** (+0.4 to +0.8 points), and hurts with one set per user (-0.8). So the recipe and the sampler go together.
- **The temperature matters a lot.** At 0.1 instead of 0.05 (256 per position), validation HR@10 drops from 0.3752 to 0.3372.

**Memory.** Per-position negatives are the biggest tensor in training: 256 item embeddings at every position. The loss looks them up only at positions with a real target, about half of them on ML-20M, which cuts a v9 training step from 19.1 to 12.7 GiB on an A10 ([DETAILS](DETAILS.md#memory-of-per-position-negatives)).

**v8's best details don't carry over.** Under the recipe (128 per position, epoch 70, same older runs as the table), SwishLayerNorm φ1 adds 0.06 points and learned LayerNorm scales cost 0.20, against +0.47 and +0.26 under v8's loss. So v9 keeps HSTU's SiLU and plain LayerNorms.

**Results on ML-20M (8 blocks, dim 256, heads 8, 100 epochs, seed 42; commit `b910df8`):** Time gaps are measured from `now_ts`; read these with v7's MovieLens caveats.

| Config | Test HR@10 | Test NDCG@10 |
|--------|------------|--------------|
| v8 (HSTU, v8's loss) | 0.3582 | 0.2154 |
| v9 (+ training recipe) | 0.3671 | 0.2243 |
| v7 + v9's recipe | **0.3713** | **0.2259** |

The recipe adds 0.9 points to HSTU (1.3 on validation: 0.4047 against 0.3913). It isn't specific to HSTU: v7 trained the same way (`--negatives position --temperature 0.05 --l2-norm`) gains 0.6 on test and 0.8 on validation over v7 (it keeps its final LayerNorm, which v9 drops), and ends 0.4 points ahead of v9 on test and 0.3 on validation (0.4080 against 0.4047). That is close to the noise for single runs, so both ran with seeds 43 and 44 too:

| 8 blocks, seeds 42 / 43 / 44 | Validation HR@10 | Test HR@10 | Test NDCG@10 |
|------------------------------|------------------|------------|--------------|
| v9 | 0.4047 / 0.4033 / 0.4049 | 0.3671 / 0.3674 / 0.3684 | 0.2243 / 0.2241 / 0.2248 |
| v7 + v9's recipe | 0.4080 / 0.4082 / 0.4096 | 0.3713 / 0.3726 / 0.3726 | 0.2259 / 0.2282 / 0.2279 |
| Gap of the means (points) | +0.43 | +0.45 | +0.29 |

Over three seeds each, SASRec's block with the recipe is ahead of HSTU's, slightly but beyond the noise (for means of 3 a gap counts above about 0.22 points of HR@10 and 0.16 of NDCG@10; the validation NDCG@10 gap, +0.22, clears it too). Drawing negatives per position costs time: about 310s per epoch for v9 against 255s for v8 on an A10, evaluation included.

## v10: Depth

### Run

`bash train_v10.sh cuda`

### Takeaway

v10 runs v9 at 4, 8 and 16 blocks, the way v5 does for SASRec. HSTU's ML-20M setup uses 4 blocks; the paper's HSTU-large uses 16, with 8 heads of 32 dimensions, the shape v10 uses. A 16-block step peaks at about 18 GiB, so it fits on an A10; 100 epochs took about 15 hours for v9 and 13 for v7 with the recipe.

To see whether depth helps HSTU's layer in particular, v7 also runs with v9's recipe at 8 and 16 blocks: `uv run python train_v7.py --device cuda --negatives position --temperature 0.05 --l2-norm`, adding `--blocks 16` for 16.

**Results on ML-20M (dim 256, heads 8, 100 epochs, seed 42; v5 at commit `9bb88c6`, the others at `b910df8`):** v5 doesn't use time; the other two columns measure time gaps from `now_ts` (v7).

Test HR@10 / NDCG@10:

| Blocks | v5 (SASRec) | v7 + v9's recipe | v9 (HSTU) |
|--------|-------------|----------------|-----------|
| 2 | 0.2888 / 0.1640 | | |
| 4 | 0.3053 / 0.1756 | | 0.3483 / 0.2100 |
| 8 | 0.3164 / 0.1847 | **0.3713 / 0.2259** | 0.3671 / 0.2243 |
| 16 | 0.3251 / 0.1928 | **0.3833 / 0.2353** | 0.3777 / 0.2324 |

- **Depth helps HSTU.** v9 gains 1.9 points from 4 to 8 blocks and 1.1 from 8 to 16 (2.2 and 1.1 on validation), both beyond the noise. At 16 blocks its validation HR@10 had nearly stopped improving after epoch 80 (0.4149, then 0.4152 at epoch 100).
- **SASRec stays slightly ahead.** With HSTU's bias and loss, SASRec's block is slightly ahead of HSTU at 8 blocks (over three seeds each, v9) and at 16: 0.6 points of HR@10 on test and on validation (0.4212 against 0.4152). On NDCG@10 it is ahead on test (0.29 points) and ties on validation (0.24).
- **So HSTU's gains here come from its relative bias, its training recipe and depth, not from its layer.** Each of the three also works on SASRec.

**HSTU's shape.** At 4 blocks, HSTU's 4 heads of 64 dimensions edged 8 heads of 32 (validation HR@10 0.3615 against 0.3588 at epoch 70, before time gaps were measured from "now"), a tie under the noise. At 8 blocks, 8 heads were clearly ahead (v8).

## Appendix: Dense All Action

### Run

`uv run python train_v11.py --device cuda`

### Takeaway

This appendix is a record, not part of the curriculum path: its numbers come from v0.4.0, before time gaps were measured from `now_ts`, and it isn't rerun, so the Run command above no longer reproduces this table.

**Why try it.** PinnerFormer (Pancha et al. 2022) introduced Dense All Action at Pinterest: a position is trained to predict a positive action from the user's next 28 days, not just the next one. The variant here trains each position on its next several items at once, which gives more training signal per sequence.

**What changed.** Instead of each position predicting only the next item, every position predicts the next K items (`--horizon`, default 10). Position 3 predicts items 4 through 13. That gives about K times more training targets per sequence without changing the model.

The negatives' `logsumexp` is computed once per position and reused for every future target, so the extra memory is a few (batch, seq_len, seq_len) tensors.

v11 uses v8's model and v8's loss settings (256 negatives per user, temperature 1), so the loss target is the only difference.

**Results on ML-20M (8 blocks, dim 256, heads 8, 100 epochs, seed 42, full-catalog eval; commit `1aedc7e`):**

| Variant | Test HR@10 | Test NDCG@10 |
|---------|------------|--------------|
| v8 (next item only) | **0.3308** | **0.1959** |
| Dense All Action (K=10 horizon) | 0.2476 | 0.1353 |

Dense All Action is 8.3 points behind. Its validation HR@10 stops improving at about 0.27 from epoch 40 on, while v8 reaches 0.3658.

**Why it doesn't work for next-item evaluation.** For a sequence of length 199 with horizon K=10, each position predicts its next 10 items. The next-item prediction (the diagonal) is 1 out of 10 targets, so only 10% of the gradient signal targets the metric we actually evaluate on. The other 90% optimizes for predicting items 2-10 steps ahead.

**What Dense All Action is actually for.** At Pinterest the goal was temporal embedding stability. If the model can predict not just the next item but what the user does over the coming days, then user embeddings computed today are still useful for serving recommendations tomorrow. The evaluation in PinnerFormer reflects this: it scores an embedding against the user's engagement over the following two weeks, and compares embeddings refreshed once, daily and in real time. That's a different objective than next-item HR@10.

**HSTU's ML-20M results don't use Dense All Action.** The Zhai et al. (2024) ML-20M results (HR@10 0.3252) use standard next-item sampled softmax loss, the same as our v9.
