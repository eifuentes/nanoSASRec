# The SASRec Research Lineage

Almost every design decision in this repo traces back to a paper, and CURRICULUM's [Differences](CURRICULUM.md#differences) lists where the code departs from one. This page maps the code to that research and to the earlier papers it builds on.

The story: SASRec replaces RNNs with Transformers, BERT4Rec challenges it and the community splits, the loss function turns out to be the real problem, papers argue SASRec fails to scale with depth (in this repo, that traces back to the block wiring in its released code), PinnerFormer bridges to production, HSTU carries the line into trillion-parameter scale, and eSASRec shows that SASRec with the right loss and layers is competitive with HSTU.

## Dataset

- **Harper & Konstan, ACM TiiS 2015** (doi: 10.1145/2827872): "The MovieLens Datasets: History and Context." The citation GroupLens asks for when using MovieLens 1M and 20M.

## Foundation (2016-2019)

- **Hidasi et al., ICLR 2016** (1511.06939): GRU4Rec. The first RNN for session-based recommendation, and the baseline SASRec was built to replace.
- **Vaswani et al., NeurIPS 2017** (1706.03762): "Attention Is All You Need." The Transformer architecture. SASRec adapts the decoder-only (causal) variant.
- **Kang & McAuley, ICDM 2018** (1808.09781): **SASRec.** Causal self-attention over item sequences for next-item prediction, trained with BCE and 1 negative sample. The architecture this whole repo is built around; v1 reproduces its ML-1M result (HR@10 0.82 and NDCG@10 0.59 against 100 sampled items). The paper's block formula is pre-LN, `x + Dropout(g(LayerNorm(x)))`, but the authors' released code is wired differently, and that wiring collapses at 8+ blocks on ML-20M (CURRICULUM v4 and v5).
- **Sun et al., CIKM 2019** (1904.06690): **BERT4Rec.** Bidirectional attention with masked-item prediction (Cloze objective). Claimed to beat SASRec, setting up the debate resolved below.

## The SASRec vs. BERT4Rec debate (2019-2022)

- **Petrov & Macdonald, RecSys 2022** (2207.07483): BERT4Rec replicability study. Reviewed 370 citing papers and found the results inconsistent: BERT4Rec wins only 64% of comparisons. Conclusion: BERT4Rec is SOTA *if trained long enough*; some papers compared against underfitted versions of it. This repo uses its ML-1M preprocessing (5-core filtering, leave-one-out).

## The loss function is the real problem

Two groups independently reached the same conclusion in the same year: SASRec underperforms because of its loss function, not its architecture.

- **Jean et al., ACL-IJCNLP 2015** (1412.2007): The original sampled softmax, for large-vocabulary neural machine translation. The "Dross" paper adapts it to recommendation.
- **Klenitskiy & Vasilev, RecSys 2023** (2309.07602): "Turning Dross Into Gold Loss." Shows that SASRec trained with cross-entropy loss (full or sampled softmax) beats BERT4Rec on four of five datasets while training faster.
- **Petrov & Macdonald, RecSys 2023** (2308.07192): **gSASRec** (**Best Full Paper Award**). Defines overconfidence formally: BCE + negative sampling pushes predicted probabilities toward 1.0. Proposes gBCE loss, which raises the positive's predicted probability to a power β < 1 set by a calibration parameter t and the negative sampling rate. It recommends t between 0.75 and 0.9 with 128-256 negatives, and finds that with 256 negatives on ML-1M, BCE, gBCE and sampled softmax score alike. v3 follows the authors' official PyTorch port (github.com/asash/gSASRec-pytorch) and sees the same; v1 and v3 land on the paper's full-catalog numbers for SASRec and gSASRec (CURRICULUM v3 and v4). The journal version (ACM TORS 2025, doi:10.1145/3699521) adds a calibration-error analysis.
- **Zhai et al., KDD 2023** (2306.04039): "Revisiting Neural Retrieval on Accelerators." Proposes retrieval with a learned mixture-of-logits similarity; its dot-product baselines are trained with sampled softmax on L2-normalized embeddings. Same first author as HSTU. The Zhai et al. (2024) SASRec benchmark uses this loss.

## Implementation details

- **Huang, arXiv 2025** (2504.09596; the second version, accepted to ICDM 2026's BlueSky track, is retitled "… Beyond the LLM Paradigm"): "Revisiting Self-Attentive Sequential Recommendation." A position paper arguing that SASRec's positions should count back from the item being predicted, which needs each prefix of a history to be its own training example; the first version also notes that a padding embedding not initialized to zero acts like a bias. v4 reverses the position index of a fixed window, which gives that alignment for the last position only.
- **D'Ercoli et al., arXiv 2025** (2506.14692): Re-implements BSARec and SASRec on one codebase (EasyRec). BSARec stays ahead (3.7-5.7% on ML-1M, 10.3-14.3% on Foursquare-NYC) but scores slightly below the original paper, which the authors suggest may come from implementation details. Recommends building on native PyTorch components.
- **Glorot & Bengio, AISTATS 2010** (PMLR 9:249-256): "Understanding the difficulty of training deep feedforward neural networks." Glorot (or Xavier) initialization: weights drawn with variance 2 / (rows + columns). It is TensorFlow's default, so the SASRec authors' code starts from it, though the paper doesn't say so. v1-v3 use it for every weight, and v4-v7 for their linear layers; with PyTorch's defaults, v1 falls 9 points of HR@10 short of the paper (CURRICULUM v1).
- **Kingma & Ba, ICLR 2015** (1412.6980): Adam, the optimizer every version here uses. A weight's step is at most about the learning rate, however large its gradient, which is why an embedding table that starts large is slow to learn (DETAILS, "Why embedding tables start small").
- **Xiong et al., ICML 2020** (2002.04745): "On Layer Normalization in the Transformer Architecture." The general Pre-LN vs Post-LN analysis: with Pre-LN the gradients are well-behaved at initialization, so training needs no warm-up.
- **pmixer/SASRec.pytorch, May 2025** ([#47](https://github.com/pmixer/SASRec.pytorch/issues/47), [results](https://github.com/Tiny-Snow/SASRec.pytorch/blob/main/Result_Norm.md)): Points out that SASRec's released code doesn't match the paper's pre-LN formula, and compares the original wiring with standard pre-LN and post-LN at 2 and 3 blocks, where the differences are small.

## Depth scaling and residual stabilization

- **Peng et al., arXiv 2022 and ACM TKDD 2024** (2209.07997; 2311.07742, doi: 10.1145/3676560): argue that a deeper SASRec doesn't improve. Attention spreads toward uniform in early blocks and item representations grow more alike with depth (over-smoothing), so SASRec's best depth is 1 to 3 blocks and it does poorly on MovieLens beyond that. Our pre-LN v5 sweep keeps improving to 16 blocks.
- **Bachlechner et al., UAI 2021** (2003.04887): **ReZero.** Learnable residual scaling initialized to zero, so each block starts as the identity and gradually turns on. v6 uses it so that a deep stack starts as a pass-through at any depth; on v1.0.0's init it ties v5 on accuracy at 8 blocks.
- **De & Smith, NeurIPS 2020** (2002.10444): SkipInit. The same idea for ResNets: a scalar on each residual branch that starts at zero.
- **Touvron et al., ICCV 2021** (2103.17239): CaiT's LayerScale. One learned scale per channel on each residual branch, starting small rather than at zero.
- **Borisyuk et al. (LinkedIn), arXiv 2025** (2502.03417; the authors withdrew the preprint in February 2026, citing discrepancies in its claims, and the earlier versions remain readable): "From Features to Transformers." Its LiGR layer gates the residual branch with `σ(W·x)`, computed from the input. eSASRec uses that gate; this repo doesn't implement it ([the issue that tracks it](https://github.com/eifuentes/nanoSASRec/issues/42)).

## Evaluation methodology

- **Krichene & Rendle, KDD 2020** (doi: 10.1145/3394486.3403226): "On Sampled Metrics for Item Recommendation." Sampled metrics (100 negatives) are biased and can reverse model rankings. Use full-catalog evaluation when feasible.
- **Rendle, Zhang & Koren, 2019** (1905.01395): "On the Difficulty of Evaluating Baselines: A Study on Recommender Systems." On MovieLens 10M, carefully tuned plain matrix factorization beats the newer methods' reported results. It's why this repo gets implementation details right before claiming improvements.
- **Tikhonovich et al., RecSys 2025** (2508.06450): eSASRec's shared benchmark split, which our ML-20M protocol follows. See [eSASRec](#esasrec-2025) below.

## Is a gap real? Noise in evaluation

`compare.py` and CURRICULUM's "Is a gap real, or noise?" follow these.

- **Smucker, Allan & Carterette, CIKM 2007** (doi: 10.1145/1321440.1321528): "A Comparison of Statistical Significance Tests for Information Retrieval Evaluation." On paired per-query differences between two systems, the paired t-test, the bootstrap and the randomization test agree in practice. It's why `compare.py` uses the paired standard error and keeps the bootstrap as a check.
- **Ihemelandu & Ekstrand, SIGIR 2023** (2305.02461): "Inference at Scale: Significance Testing for Large Search and Recommendation Experiments." The same tests on top-N recommendation with thousands of users, MovieLens included. With that many users almost any gap is statistically significant, so its size has to be judged too.
- **Reimers & Gurevych, EMNLP 2017** (1707.09861): "Reporting Score Distributions Makes a Difference." Changing only the random seed moves results enough to reorder models, so one run per model can't rank them. It's why a gap here also has to clear the seed-to-seed noise.
- **Bouthillier et al., MLSys 2021** (2103.03098): "Accounting for Variance in Machine Learning Benchmarks." Measures the separate sources of noise in a benchmark (data sampling, initialization, data order) and recommends judging a gap against them. It notes the sources don't simply add up; adding the two variances, as `compare.py` does, is our simplification.

## The bridge to HSTU

- **Li, Wang & McAuley, WSDM 2020** (doi: 10.1145/3336191.3371786): **TiSASRec.** "Time Interval Aware Self-Attention for Sequential Recommendation." Models absolute positions and the time intervals between interactions, not just item order. v7's time bias draws from this idea.
- **Raffel et al., JMLR 2020** (1910.10683): **T5.** Its relative position bias groups distances into 32 buckets whose ranges grow logarithmically; for a causal model its implementation uses 16 exact buckets, then 16 log-spaced. CURRICULUM v7 compares this layout with HSTU's for both position and time; on ML-20M they tie.
- **Pancha et al., KDD 2022** (2205.04507): **PinnerFormer.** Pinterest's industrial SASRec-style model, with pre-LN residuals and sampled softmax. Introduces the "dense all action" loss: at sampled positions, predict one randomly chosen positive action from the user's next 28 days, not just the next item. The appendix `train_v11.py` tries a simpler variant, where every position predicts its next K items.
- **Guo, Wang et al., arXiv 2024** (2412.00714): "Scaling New Frontiers." Compares HSTU, Llama, GPT, and SASRec by varying depth, and reports SASRec collapsing from 4 blocks on ML-20M. Llama-style residuals and relative attention bias partly restore scaling. Their SASRec applies the residual "after layer normalization", like the authors' code; CURRICULUM v5 compares their results with ours.
- **Zhai et al., ICML 2024** (2402.17152): **HSTU / Generative Recommenders.** "Actions Speak Louder than Words." The north star.
  - **What it is.** Replaces softmax attention with SiLU, adds a relative attention bias (position + timestamp) and U(X) gating, and reports power-law scaling up to trillion-parameter models.
  - **Beyond the layer.** M-FALCON, an inference algorithm, scores many candidate items in one pass by computing the user's history once. Stochastic Length trains long histories on a sampled subsequence (weighting recent items more worked best), tested up to 8,192 items. ML-20M sequences average 144 items, so it may not matter here, and this repo doesn't use it.
  - **What v8 and v9 take from its ML-20M setup.** v8's layer: φ1 is SiLU on one combined projection of the LayerNorm-ed input. v9's recipe: 128 negatives per position (v9 uses 256), L2-normalized embeddings and temperature 0.05.
  - **Its time bias measures gaps from the item being predicted**, `ts[i+1] - ts[j]`. The paper only says the bias buckets time differences; measuring from the predicted item, and passing the held-out item's timestamp at evaluation, come from its released code. v7+ do the same and call that time `now_ts` ([CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias) measures what it adds on MovieLens).
  - **The validation item.** Its released code has no validation split: it trains on everything but the test item, while nanoSASRec never trains on the validation item ([BENCHMARKS](BENCHMARKS.md#how-these-compare-with-published-results)).
  - **Its split.** Its preprocessing sorts by timestamp without keeping the order of ties, so its ML-20M split orders ratings that share a second differently from ours (see [eSASRec](#esasrec-2025) and [CURRICULUM v7](CURRICULUM.md#v7-relative-position--time-bias)).
  - **Code:** [generative-recommenders](https://github.com/meta-recsys/generative-recommenders).
- **Ye, Guo et al., WWW 2025 (Companion)** (2502.03036): **FuXi-α.** Builds on HSTU with an Adaptive Multi-channel Self-attention layer, which models semantic, temporal and positional information in separate channels, and a Multi-stage Feed-Forward Network whose second stage is a SwiGLU feed-forward. It supplies two of the re-run rows in the published results in BENCHMARKS.

## eSASRec (2025)

- **Tikhonovich et al., RecSys 2025** (2508.06450): **eSASRec.** "Enhancing Transformer-based Recommendations in a Modular Fashion." Asks whether separate improvements to SASRec add up, and finds one strong combination: SASRec's shifted-sequence training objective, sampled softmax loss, and LiGR Transformer layers (pre-LN, with a learned sigmoid gate on each residual branch; for the feed-forward, which the LiGR paper doesn't specify, eSASRec uses SwiGLU). That is close to the path this repo takes from v2 to v6, with LiGR's gate where v6 uses ReZero. The changes are simple and need no extra features such as timestamps, so the authors propose it as an easy, strong baseline. In a preliminary study it beats ActionPiece by 23% NDCG@10 on Amazon Beauty. In their production-like evaluation it sits on the accuracy-coverage Pareto frontier with HSTU but doesn't beat it.
- **Its benchmark.** The paper re-runs HSTU and FuXi-α with their original code on one shared split. The benchmark's README notes that those two codebases reorder interactions with tied timestamps, "a 25% change in the test set" on MovieLens (it doesn't say which MovieLens; on ML-20M at most 20.6% of test items can differ: the users whose last two ratings share a second). eSASRec's own models hold each user's validation item out of training and, in the leave-one-out runs these numbers come from, keep the checkpoint with the best validation Recall@10. Our ML-20M split matches theirs, and the published-results table in BENCHMARKS takes these numbers and eSASRec's own from the [transformer_benchmark](https://github.com/blondered/transformer_benchmark) README; the code of the HSTU and FuXi-α re-runs is no longer public. Its 8-layer SASRec baseline runs on a port of the SASRec authors' code and collapses (CURRICULUM v5).
