"""
train_v6.py - SASRec + gated residuals (ReZero)

Adds a gate on each residual branch, so a deep stack is safe to start. Every block adds its
output onto a running sum, the residual stream, and before training that output is noise. The
gate is ReZero: one learned scalar per sublayer (attention, feed-forward) that starts at 0, so
every block starts as a pass-through and the model learns how much of each block to add.
On ML-20M it ties v5 on accuracy at 8 blocks; what it buys is a model that starts the same way
at any depth (CURRICULUM v6). --residual-gate none turns it off, which is v5's block.

v6 is the first version to import the shared sasrec/ package; v1-v4 are single files. Two other
things change from v5: CUDA matrix multiplies run in TF32 (--no-tf32 turns it off), and only the
pre-LN block wiring is kept.

Run: `uv run python train_v6.py --device cuda`

References:
    - Kang & McAuley, ICDM 2018 (arxiv: 1808.09781) - SASRec architecture
    - Bachlechner et al., UAI 2021 (arxiv: 2003.04887) - ReZero residual scaling
    - Guo et al., 2024 (arxiv: 2412.00714) - Scaling New Frontiers, depth scaling analysis
    - Klenitskiy & Vasilev, RecSys 2023 (arxiv: 2309.07602) - Sampled Softmax loss
"""

import argparse
import math
import random
from datetime import datetime, timezone

import torch
from torch.optim import Adam

from sasrec import check_args, checkpoint, get_git_sha, set_seed, set_tf32
from sasrec.dataset import load_data, load_item_titles, sample_batch, trainable_users
from sasrec.evaluate import demo, evaluate
from sasrec.model import SASRec

# Possible datasets for training
DATASETS = ("ml-1m", "ml-20m")


def main():
    """Train v6 with the command-line settings, validate every --eval-every epochs, then report test
    metrics once and run the demo. A split without validation or test items skips that step (data.py
    --split), and re-running the same command resumes from the latest checkpoint.
    """
    parser = argparse.ArgumentParser(description="nanoSASRec train v6")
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
    parser.add_argument(
        "--ffn-dim", type=int, default=None, help="feed-forward network hidden dimension size (default: embedding dim)"
    )
    parser.add_argument(
        "--ffn-activation", type=str, default="relu", choices=["relu", "gelu"], help="feed-forward network activation"
    )
    parser.add_argument("--blocks", type=int, default=8, help="Number of attention blocks")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument(
        "--residual-gate",
        type=str,
        default="rezero",
        choices=["none", "rezero"],
        help="What scales each sublayer's output before the residual add (CURRICULUM v6). none: plain pre-LN as "
        "in v5. rezero: one learned scalar per sublayer, starting at 0",
    )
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
    set_seed(args.seed)
    set_tf32(args.tf32)

    # Determine device
    device = torch.device(args.device)
    if torch.cuda.is_available() and args.device == "cpu":
        print("WARNING: CUDA is available but running on CPU. Use --device cuda for faster training.")

    # Load pre-processed dataset with train, validation, test splits
    user_train, user_valid, user_test, num_users, num_items, item_id_map, _, _, _, split = load_data(
        args.data_dir, args.dataset
    )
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

    # Init SASRec model with hyperparams
    model = SASRec(
        num_items=num_items,
        max_seq_len=args.max_len,
        dropout_rate=args.dropout,
        embedding_dim=args.dim,
        num_blocks=args.blocks,
        num_heads=args.heads,
        ffn_dim=args.ffn_dim,
        ffn_activation=args.ffn_activation,
        residual_gate=args.residual_gate,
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
            # neg_seq is (batch_size, num_negs): one set of negatives per user, shared by every position.
            input_seq, pos_seq, neg_seq, _ = sample_batch(
                user_train,
                users=train_users,
                num_items=num_items,
                max_len=args.max_len,
                batch_size=args.batch_size,
                num_negs=args.num_negatives,
            )

            # Convert numpy int64 arrays to torch LongTensors
            input_seq = torch.as_tensor(input_seq).to(device)  # (batch_size, seq_len)
            pos_seq = torch.as_tensor(pos_seq).to(device)  # (batch_size, seq_len)
            neg_seq = torch.as_tensor(neg_seq).to(device)  # (batch_size, num_negs)

            # Determine embeddings for input, positive and negative sequences
            output_embedding_seq = model.forward(input_seq)  # (batch_size, seq_len, embedding_dim)
            pos_embedding_seq = model.item_embedding_table(pos_seq)  # (batch_size, seq_len, embedding_dim)
            neg_embedding_seq = model.item_embedding_table(neg_seq)  # (batch_size, num_negs, embedding_dim)

            # Score the candidates (the scores are also called logits). For the positive, multiply each
            # position's output by its own target's embedding and sum over the embedding dimension: one
            # score per position.
            pos_logits_seq = torch.multiply(output_embedding_seq, pos_embedding_seq).sum(
                dim=-1
            )  # (batch_size, seq_len)
            # For the negatives, every position is scored against every one of the user's negatives. The
            # output is (batch_size, seq_len, dim) and the negatives are (batch_size, num_negs, dim), so
            # transpose(1, 2) turns the negatives into (batch_size, dim, num_negs) and the matmul gives
            # one score for each (position, negative) pair.
            neg_logits_seq = torch.matmul(
                output_embedding_seq, neg_embedding_seq.transpose(1, 2)
            )  # (batch_size, seq_len, num_negs)

            # Calculate Sampled Softmax (SSM) loss
            # Loss: -log( exp(score_pos) / (exp(score_pos) + sum(exp(score_neg))) )
            # NOTE: the version used below is numerically unstable: exp(x) overflows float32 above
            # about 88 (inf / inf gives NaN), and a probability below about 1e-45 rounds to 0, whose
            # log is -inf. It is kept here so the loss stays v5's and the gate is the only change to
            # the model; v7 moves to the stable logsumexp form in sasrec/loss.py.
            neg_seq_logits_exp_sum = neg_logits_seq.exp().sum(dim=-1)  # (batch_size, seq_len)
            pos_seq_logits_exp = pos_logits_seq.exp()  # (batch_size, seq_len)
            loss = -torch.log(
                pos_seq_logits_exp / (pos_seq_logits_exp + neg_seq_logits_exp_sum)
            )  # (batch_size, seq_len)
            # Below would be the more stable version than above but not as easy to read
            # -----
            # stack positive and negatives together: (batch_size, seq_len, 1 + num_negs)
            # logits_seq = torch.cat([pos_logits_seq.unsqueeze(dim=-1), neg_logits_seq], dim=-1)
            # logsumexp across candidates, then subtract the positive score
            # loss = torch.logsumexp(logits_seq, dim=-1) - pos_logits_seq
            # -----

            # Apply mask to remove positions that have padding values as positive targets
            # which are invalid targets and add noise to the loss signal
            # Example:
            # original (padded):  [0, 0, 0, A, B, C]
            #             input:  [0, 0, 0, A, B]     (padded[:-1])
            #            target:  [0, 0, A, B, C]     (padded[1:])
            mask = pos_seq != 0  # True where the target is a real item, False where it is padding (0)
            loss = loss * mask
            # preserves averaging with variable padded sequences over only valid positions
            ssml = loss.sum() / mask.sum()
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
            demo(demo_user, model, user_train, user_valid, user_test, num_items, args.max_len, device, titles)


if __name__ == "__main__":
    main()
