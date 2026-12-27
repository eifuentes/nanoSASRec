"""
train_v9.py - HSTU's training recipe

v8's model, trained the way HSTU trains it on ML-20M (sasrec/loss.py):
    - L2-normalize the outputs and the item embeddings, so scores are cosine similarities.
      This replaces v8's final LayerNorm, as in HSTU.
    - Temperature 0.05: divide the logits by it, spreading cosine scores over [-20, 20]
    - 256 negatives drawn fresh at every position from the whole catalog, not one set per
      user that skips the user's history. HSTU and eSASRec both draw per position.
      Zhai et al. (KDD 2023, ICML 2024) use 128 on ML-1M and ML-20M; eSASRec uses 256,
      which did better here (CURRICULUM v9).
    - Collision masking: a negative that happens to be the target is masked out of the
      softmax. With per-position negatives this actually happens.
CURRICULUM v9 tests the number of negatives, per-user against per-position, and the temperature.

--phi1 and --norm-affine, v8's two best details, stay as flags; CURRICULUM v9 shows they don't
help under this recipe. v8's other layer flags keep HSTU's defaults.

Run: `uv run python train_v9.py --device cuda`

References:
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU architecture and training setup
    - Zhai et al., KDD 2023 (arxiv: 2306.04039) - Sampled softmax with L2 norm and temperature
    - Klenitskiy & Vasilev, RecSys 2023 (arxiv: 2309.07602) - Sampled Softmax loss
    - Tikhonovich et al., RecSys 2025 (arxiv: 2508.06450) - eSASRec, 256 negatives per position
"""

import argparse
import math
import random
from datetime import datetime, timezone

import torch
from torch.optim import Adam

from sasrec import check_args, checkpoint, get_git_sha, set_seed, set_tf32
from sasrec.dataset import load_data, load_item_titles, sample_batch, sample_negatives_per_position, trainable_users
from sasrec.evaluate import demo, evaluate
from sasrec.loss import sampled_softmax_loss
from sasrec.model import HSTU

# Possible datasets for training
DATASETS = ("ml-1m", "ml-20m")


def main():
    """Train v9 with the command-line settings, validate every --eval-every epochs, then report test
    metrics once and run the demo. A split without validation or test items skips that step (data.py
    --split), and re-running the same command resumes from the latest checkpoint.
    """
    parser = argparse.ArgumentParser(description="nanoSASRec train v9")
    parser.add_argument("--dataset", type=str, default="ml-20m", choices=DATASETS, help="Dataset to use")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--batch-size", type=int, default=128, help="Number of examples per batch")
    parser.add_argument(
        "--max-len",
        type=int,
        default=200,
        help="Items kept per user: the model reads the last max_len - 1 and predicts the next",
    )
    parser.add_argument(
        "--min-train-items",
        type=int,
        default=2,
        help="Train only on users with at least this many training items. 2 gives one input and one target, "
        "the fewest that teaches anything; every MovieLens user has more",
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--dim", type=int, default=256, help="Embedding dimension size")
    parser.add_argument("--blocks", type=int, default=8, help="Number of attention blocks")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument(
        "--norm-affine",
        action="store_true",
        help="Give the layer's LayerNorms a learned scale and shift (HSTU's have none)",
    )
    parser.add_argument(
        "--phi1",
        type=str,
        default="silu",
        choices=["silu", "swish-layernorm"],
        help="silu: HSTU's φ1. swish-layernorm: h * sigmoid(LayerNorm(h)), which normalizes inside the projection",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for optimizer during training")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for training")
    parser.add_argument(
        "--negatives",
        type=str,
        default="position",
        choices=["user", "position"],
        help="How negatives are drawn (sasrec/dataset.py). user: one set per user, reused at every position, "
        "skipping the user's history. position: a fresh set at every position from the whole catalog",
    )
    parser.add_argument("--num-negatives", type=int, default=256, help="Number of negatives to sample for training")
    parser.add_argument(
        "--temperature", type=float, default=0.05, help="Divide the logits by this before the softmax. HSTU uses 0.05"
    )
    parser.add_argument(
        "--l2-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="L2-normalize outputs and item embeddings, so scores are cosine similarities. Also drops v8's final "
        "LayerNorm, as HSTU does",
    )
    parser.add_argument("--topk", type=int, default=10, help="Cutoff for HR@K and NDCG@K")
    parser.add_argument("--eval-every", type=int, default=10, help="Evaluate every N epochs")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run computation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use TF32 matrix multiplies on CUDA, as HSTU's ML-20M setup does (DETAILS.md)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Exact run-to-run results on the same GPU model, about 20%% slower (see DETAILS.md)",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints", help="Root directory for resumable checkpoints"
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=5, help="Save a checkpoint every N epochs (0 to disable)"
    )
    args = parser.parse_args()
    check_args(parser, args)  # stop here on a flag outside its range
    print(f"\n{'=' * 60}")
    print(f"  {parser.description} (git: {get_git_sha()})")
    print(f"{'=' * 60}")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print(f"{'=' * 60}\n")

    # set seed across python, numpy, and torch
    set_seed(args.seed, deterministic=args.deterministic)
    set_tf32(args.tf32)

    # Determine device
    device = torch.device(args.device)
    if torch.cuda.is_available() and args.device == "cpu":
        print("WARNING: CUDA is available but running on CPU. Use --device cuda for faster training.")

    # Load pre-processed dataset with train, validation, test splits
    (
        user_train,
        user_valid,
        user_test,
        num_users,
        num_items,
        item_id_map,
        user_train_ts,
        user_valid_ts,
        user_test_ts,
        split,
    ) = load_data(args.data_dir, args.dataset)
    # HSTU's time bias reads timestamps, which data.py writes for both MovieLens datasets
    assert user_train_ts, "no timestamps in this split: re-run data.py to write them"
    # data.py --split names what is held out (train-valid-test, the default, holds out both)
    has_valid, has_test = "valid" in split, "test" in split
    # users with enough training items to sample (all of them on MovieLens)
    train_users = trainable_users(user_train, args.min_train_items)
    if args.batch_size > len(train_users):  # a batch is that many distinct users
        parser.error(
            f"--batch-size {args.batch_size} is more than the {len(train_users):,} users to draw a batch from "
            f"(those with at least {args.min_train_items} training items, --min-train-items)"
        )
    # load titles for future demos
    titles = load_item_titles(args.data_dir, args.dataset, item_id_map)

    # Init HSTU model with hyperparams
    model = HSTU(
        num_items=num_items,
        max_seq_len=args.max_len,
        dropout_rate=args.dropout,
        embedding_dim=args.dim,
        num_blocks=args.blocks,
        num_heads=args.heads,
        norm_affine=args.norm_affine,
        phi1=args.phi1,
        # with L2 normalization the output is normalized anyway, so no final LayerNorm (as in HSTU)
        final_norm=not args.l2_norm,
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    model = model.to(device)

    # create and setup Adam optimizer
    # betas=(0.9, 0.98) from Vaswani et al. (2017), PyTorch default is (0.9, 0.999)
    optimizer = Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    # an "epoch" is len(train_users) // batch_size batches of randomly drawn users: about one pass, not each
    # user exactly once
    batches_per_epoch = len(train_users) // args.batch_size
    print("Estimate batches per epoch:", batches_per_epoch)

    # Resume from this run's latest checkpoint, if there is one (e.g. after Modal preempts the container).
    # Same arguments -> same run directory, so re-running the same command continues where it left off.
    run_checkpoint_dir = checkpoint.run_dir(args.checkpoint_dir, parser, args, split)
    # each checkpoint records which data it was trained on, so a run never continues one trained on other data
    data_id = checkpoint.data_id(args.data_dir, args.dataset, split)
    start_epoch = checkpoint.resume(run_checkpoint_dir, model, optimizer, args, data_id)

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        # enter train mode for model to update model params
        model.train()
        # sum the loss over the epoch's batches, to log its average at the end
        epoch_loss = 0.0
        # iterate over batches per epoch and update model parameters given loss
        for batch_idx in range(batches_per_epoch):
            # Zero out the last loop's gradient accumulations
            optimizer.zero_grad()

            # One batch: each row is one sampled user. input_seq and pos_seq are (batch_size, max_len - 1);
            # pos_seq is input_seq shifted by one, so column t holds the item position t should predict.
            # With --negatives user, neg_seq is (batch_size, num_negs): one set of negatives per user.
            input_seq, pos_seq, neg_seq, timestamps = sample_batch(
                user_train,
                users=train_users,
                num_items=num_items,
                max_len=args.max_len,
                batch_size=args.batch_size,
                num_negs=args.num_negatives if args.negatives == "user" else 0,
                timestamps=user_train_ts or None,  # the assert above made sure there are timestamps
            )

            # Convert numpy int64 arrays to torch LongTensors
            input_seq = torch.as_tensor(input_seq).to(device)  # (batch_size, seq_len)
            pos_seq = torch.as_tensor(pos_seq).to(device)  # (batch_size, seq_len)
            # (batch_size, num_negs); it has 0 columns with --negatives position, which draws them below
            neg_seq = torch.as_tensor(neg_seq).to(device)
            if timestamps is not None:
                # (batch_size, seq_len + 1): each input's time, then the last target's. For every
                # position, the next column is "now": the time of the item it predicts (bias.py)
                timestamps = torch.as_tensor(timestamps).to(device)

            # Run the model: one output embedding per position, its guess at the next item
            output_embedding_seq = model.forward(
                input_seq, timestamps=timestamps
            )  # (batch_size, seq_len, embedding_dim)
            # Negatives: one set per user from sample_batch, or a fresh set at every position
            if args.negatives == "position":
                # (batch_size, seq_len, num_negs)
                neg_seq = sample_negatives_per_position(pos_seq, num_items, args.num_negatives)

            # Calculate Sampled Softmax (SSM) loss, see sasrec/loss.py
            # Loss: -log( exp(score_pos) / (exp(score_pos) + sum(exp(score_neg))) )
            # Positions whose target is padding are left out of the average.
            ssml = sampled_softmax_loss(
                output_embedding_seq,
                pos_seq,
                neg_seq,
                model.item_embedding_table,
                temperature=args.temperature,
                l2_norm=args.l2_norm,
            )
            # Conduct backwards propagation and update parameters
            ssml.backward()
            optimizer.step()
            # add this batch's loss to the epoch total
            epoch_loss += ssml.item()

        # log loss and periodically do evaluation
        if has_valid and ((epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs):
            # perform evaluation for HR@K and NDCG@K
            model.eval()
            with torch.no_grad():
                hr, ndcg = evaluate(
                    model=model,
                    user_train=user_train,
                    user_valid=user_valid,
                    user_test=user_test,
                    num_users=num_users,
                    num_items=num_items,
                    max_len=args.max_len,
                    device=device,
                    mode="valid",
                    topk=args.topk,
                    user_train_ts=user_train_ts,
                    user_valid_ts=user_valid_ts,
                    user_test_ts=user_test_ts,
                    l2_norm=args.l2_norm,
                )
            # log metrics and loss so far
            avg_loss = epoch_loss / batches_per_epoch
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {avg_loss:.4f} (~{math.exp(-avg_loss):.1%} correct) | "
                f"HR@{args.topk}: {hr:.4f} NDCG@{args.topk}: {ndcg:.4f}"
            )
        else:
            # log loss so far
            avg_loss = epoch_loss / batches_per_epoch
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {avg_loss:.4f} (~{math.exp(-avg_loss):.1%} correct)"
            )

        # save everything needed to resume from here, including the RNG states
        if args.checkpoint_every and ((epoch + 1) % args.checkpoint_every == 0 or (epoch + 1) == args.epochs):
            checkpoint.save(run_checkpoint_dir, epoch + 1, model, optimizer, args, data_id)

    # with data.py --split train there is no test set: the last epoch's weights are the model
    if not has_test:
        if not args.checkpoint_every:  # --checkpoint-every 0 saved nothing during training; keep the final model
            checkpoint.save(run_checkpoint_dir, args.epochs, model, optimizer, args, data_id)
        print(f"No test items in this split, so no test metrics. Last checkpoint: {run_checkpoint_dir}")
        return

    # test set evaluation
    model.eval()
    with torch.no_grad():
        test_hr, test_ndcg = evaluate(
            model,
            user_train,
            user_valid,
            user_test,
            num_users,
            num_items,
            args.max_len,
            device,
            mode="test",
            topk=args.topk,
            user_train_ts=user_train_ts,
            user_valid_ts=user_valid_ts,
            user_test_ts=user_test_ts,
            l2_norm=args.l2_norm,
        )
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(
        f"[{ts}] [Epochs {args.epochs}] Test metrics: HR@{args.topk}: {test_hr:.4f} NDCG@{args.topk}: {test_ndcg:.4f}"
    )

    # Run playful demo to showcase predictions
    if titles:
        # find a user with decent history
        eligible_users = [u for u in range(1, num_users + 1) if len(user_train[u]) >= 20]
        demo_user = random.choice(eligible_users) if eligible_users else None
        # run demo
        if demo_user:
            demo(
                demo_user,
                model,
                user_train,
                user_valid,
                user_test,
                num_items,
                args.max_len,
                device,
                titles,
                user_train_ts=user_train_ts,
                user_valid_ts=user_valid_ts,
                user_test_ts=user_test_ts,
                l2_norm=args.l2_norm,
            )


if __name__ == "__main__":
    main()
