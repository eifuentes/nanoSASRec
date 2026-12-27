"""
train_v11.py - HSTU with a Dense All Action loss (appendix)

Changes the training signal: instead of each position predicting only the
next item, every position predicts the next K items (--horizon, default 10).
This gives denser supervision per sequence without changing the model.

A simpler variant of PinnerFormer's dense all action loss (Pancha et al., KDD 2022), which
predicts one randomly chosen action from the user's next 28 days.

Built on v8: same model and loss settings (256 negatives per user, temperature 1, no L2), so
the target is the only change. Evaluation is unchanged too: the last position predicts the
next item. Only 1 of the K targets is the next item, which is what HR@10 measures; CURRICULUM's
appendix finds Dense All Action 8.3 points behind v8 on it (measured at v0.4.0, before time gaps
were measured from now_ts, and not rerun).

Run: `uv run python train_v11.py --device cuda`

References:
    - Pancha et al., KDD 2022 (arxiv: 2205.04507) - PinnerFormer, Dense All Action loss
    - Zhai et al., ICML 2024 (arxiv: 2402.17152) - HSTU architecture
    - Klenitskiy & Vasilev, RecSys 2023 (arxiv: 2309.07602) - Sampled Softmax loss
"""

import argparse
import random
from datetime import datetime, timezone

import torch
from torch.optim import Adam

from sasrec import check_args, checkpoint, get_git_sha, set_seed, set_tf32
from sasrec.dataset import load_data, load_item_titles, sample_batch, trainable_users
from sasrec.evaluate import demo, evaluate
from sasrec.model import HSTU

# Possible datasets for training
DATASETS = ("ml-1m", "ml-20m")


def main():
    """Train v11 with the command-line settings, validate every --eval-every epochs, then report test
    metrics once and run the demo. A split without validation or test items skips that step (data.py
    --split), and re-running the same command resumes from the latest checkpoint.
    """
    parser = argparse.ArgumentParser(description="nanoSASRec train v11")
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
    parser.add_argument(
        "--horizon", type=int, default=10, help="K: how many of the next items each position is trained to predict"
    )
    parser.add_argument("--dim", type=int, default=256, help="Embedding dimension size")
    parser.add_argument("--blocks", type=int, default=8, help="Number of attention blocks")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for optimizer during training")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs for training")
    parser.add_argument("--num-negatives", type=int, default=256, help="Number of negatives to sample for training")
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

    # Which targets each position is trained on (the same for every batch). Row i is a position, column
    # j a target. pos_seq is already shifted by one, so column i is position i's own next item.
    seq_len = args.max_len - 1  # the model reads max_len - 1 positions
    # triu(diagonal=0) is True where j >= i: the next item and everything after it
    future_target_mask = torch.triu(
        torch.ones(seq_len, seq_len, device=device), diagonal=0
    ).bool()  # (seq_len, seq_len)
    # triu(diagonal=K) is True where j >= i + K, past the horizon (--horizon). Removing those leaves the
    # next K targets of each position
    future_target_mask &= ~torch.triu(
        torch.ones(seq_len, seq_len, device=device), diagonal=args.horizon
    ).bool()  # (seq_len, seq_len)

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
            # neg_seq is (batch_size, num_negs): one set of negatives per user, shared by every position.
            input_seq, pos_seq, neg_seq, timestamps = sample_batch(
                user_train,
                users=train_users,
                num_items=num_items,
                max_len=args.max_len,
                batch_size=args.batch_size,
                num_negs=args.num_negatives,
                timestamps=user_train_ts or None,  # the assert above made sure there are timestamps
            )

            # Convert numpy int64 arrays to torch LongTensors
            input_seq = torch.as_tensor(input_seq).to(device)  # (batch_size, seq_len)
            pos_seq = torch.as_tensor(pos_seq).to(device)  # (batch_size, seq_len)
            neg_seq = torch.as_tensor(neg_seq).to(device)  # (batch_size, num_negs)
            if timestamps is not None:
                # (batch_size, seq_len + 1): each input's time, then the last target's. For every
                # position, the next column is "now": the time of the item it predicts (bias.py)
                timestamps = torch.as_tensor(timestamps).to(device)

            # Determine embeddings for input, positive and negative sequences
            output_embedding_seq = model.forward(
                input_seq, timestamps=timestamps
            )  # (batch_size, seq_len, embedding_dim)
            pos_embedding_seq = model.item_embedding_table(pos_seq)  # (batch_size, seq_len, embedding_dim)
            neg_embedding_seq = model.item_embedding_table(neg_seq)  # (batch_size, num_negs, embedding_dim)

            # Dense All Action loss (PinnerFormer, Pancha et al. 2022), on v8's HSTU model
            # Instead of each position predicting only its next item,
            # every position predicts the next K items (--horizon).
            #
            # v1-v10 loss (1 target per position):
            #   the position that has read A, B, C -> predicts D
            #
            # v11 loss (the next K targets per position, K=4 here):
            #   the position that has read A, B, C -> predicts D, E, F, G
            #
            # This gives more gradient signal per sequence.

            # Score every output position against every target position
            # entry [i][j] = "how well does position i predict target j?"
            dense_pos_logits = torch.matmul(
                output_embedding_seq, pos_embedding_seq.transpose(1, 2)
            )  # (batch_size, seq_len, seq_len)

            # Score every output position against the shared negatives
            neg_logits_seq = torch.matmul(
                output_embedding_seq, neg_embedding_seq.transpose(1, 2)
            )  # (batch_size, seq_len, num_negs)

            # Sampled Softmax loss for each (position i, target j) pair: logsumexp(pos, negs) - pos
            # The negatives are shared by every target of a position, so their logsumexp is computed
            # once per position and then combined with each target's score.
            neg_lse = torch.logsumexp(neg_logits_seq, dim=-1)  # (batch_size, seq_len)
            neg_lse_expanded = neg_lse.unsqueeze(-1).expand_as(dense_pos_logits)  # a view, no copy yet
            pos_neg_logits = torch.stack(
                [dense_pos_logits, neg_lse_expanded], dim=-1
            )  # (batch_size, seq_len, seq_len, 2)
            loss = torch.logsumexp(pos_neg_logits, dim=-1) - dense_pos_logits  # (batch_size, seq_len, seq_len)

            # Masking: not every [i][j] entry is a valid training signal.
            #
            # For a 5-position sequence with pos_seq = [0, A, B, C, D] (rows are pos_seq positions, from 0):
            #
            #   target j ->   0    A    B    C    D
            #   position 0  [ .    .    .    .    .  ]   (0 = padding, all masked)
            #   position 1  [ .    ✓    ✓    ✓    ✓  ]   (predicts A, B, C, D)
            #   position 2  [ .    .    ✓    ✓    ✓  ]   (predicts B, C, D)
            #   position 3  [ .    .    .    ✓    ✓  ]   (predicts C, D)
            #   position 4  [ .    .    .    .    ✓  ]   (predicts D only)
            #
            # Three rules: (1) j >= i, within the horizon (future targets only)
            #              (2) pos_seq[i] != 0 (position i has a real next item, as in v1-v10)
            #              (3) pos_seq[j] != 0 (target j is not padding)
            row_valid = (pos_seq != 0).unsqueeze(dim=2)  # (batch_size, seq_len, 1)
            target_valid = (pos_seq != 0).unsqueeze(dim=1)  # (batch_size, 1, seq_len)
            valid_mask = future_target_mask & row_valid & target_valid  # (batch_size, seq_len, seq_len)

            # Calculate loss for valid loss values
            loss = loss * valid_mask
            ssml = loss.sum() / valid_mask.sum()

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
                )
            # log metrics and loss so far
            avg_loss = epoch_loss / batches_per_epoch
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(
                f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] "
                f"Avg loss: {avg_loss:.4f} | "
                f"HR@{args.topk}: {hr:.4f} NDCG@{args.topk}: {ndcg:.4f}"
            )
        else:
            # log loss so far
            avg_loss = epoch_loss / batches_per_epoch
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(f"[{ts}] [Epoch {epoch + 1}/{args.epochs}] Avg loss: {avg_loss:.4f}")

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
            )


if __name__ == "__main__":
    main()
