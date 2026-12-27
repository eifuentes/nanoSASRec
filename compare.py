"""
compare.py - is one finished run ahead of another, or is the gap noise?

A results table shows one number per run, but each number is noisy in two ways:

    test-set noise   the users happened to be these users. Other users like them would give a
                     slightly different HR@10, and so a slightly different gap.
    training noise   another seed (initialization, sampled users and negatives) gives a slightly
                     different model. Only extra seeds can measure this.

The method, for runs A and B (v6+ scripts) on the same data:

    1. Rank every user's held-out item with each run's last checkpoint, as training does.
    2. Per user, the difference d = metric_A - metric_B. Both runs see the same users, so a user
       both get right or both miss gives d = 0. The mean of d is exactly the gap in the table.
    3. Test-set noise: the standard error of that mean, std(d) / sqrt(n). This is the paired
       t-test; with --bootstrap, resampling the users gives the same interval (a check).
    4. Training noise: --seed-std is the std of one config's metric over seeds. Each row in a
       table is one run, so a gap between two rows carries the seed noise of both: sqrt(2) x std.
    5. Treating the two as independent, their variances add: std of the gap = sqrt(se^2 + 2 x seed^2).
       A run is "ahead" when the gap is more than 2 of those (about a 95% interval); otherwise
       the two "tie".

A checkpoint stores weights, not the code that reads them. When a change makes the same weights
compute something else, the model's weights_version moves to the release with that change, and a
run saved before it is refused here: compare it with the code that trained it (DETAILS.md, Checkpoints).
A checkpoint also records the data it was trained on, and a run trained on other data than the data
on disk is refused too. A final fit on `data.py --split train`, for one, has seen the test items.

Use validation for design decisions (which flags to keep) and test only to describe the gaps a
table reports, never to pick anything.

Run (point it at two run directories that sasrec/checkpoint.py made):
    uv run python compare.py checkpoints/train_v9-ml-20m-seed42-1a2b3c4d \\
        checkpoints/train_v7-ml-20m-seed42-5e6f7a8b --seed-std 0.10 0.06 --device cuda
(0.10 and 0.06 are the seed stds of HR@10 and NDCG@10 measured on ML-20M, in points; CURRICULUM.md,
"Reading the Metrics")
or on Modal, where the checkpoint volume is mounted at checkpoints/:
    uv run modal run --detach remote.py --cmd "python -u compare.py RUN_A RUN_B --dataset ml-20m"
"""

import argparse
import glob
import math
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from sasrec import checkpoint, get_git_sha, set_tf32
from sasrec.dataset import load_data
from sasrec.evaluate import hit_and_ndcg, rank_held_out
from sasrec.model import HSTU, SASRec

METRICS = ("HR", "NDCG")
STDS = 2  # a gap counts when it is more than 2 standard deviations of its noise from zero
Z_95 = 1.96  # about 95% of a normal variable lies within 1.96 standard deviations (bootstrap check)


def build_model(script: str, args: argparse.Namespace, num_items: int) -> torch.nn.Module:
    """The model the training script builds, from the arguments saved in its checkpoint."""
    shared = dict(
        num_items=num_items,
        max_seq_len=args.max_len,
        dropout_rate=args.dropout,
        embedding_dim=args.dim,
        num_blocks=args.blocks,
        num_heads=args.heads,
    )
    if script in ("train_v6", "train_v7"):
        shared.update(ffn_dim=args.ffn_dim, ffn_activation=args.ffn_activation, residual_gate=args.residual_gate)
    if script == "train_v6":
        return SASRec(**shared)
    if script == "train_v7":
        bias = dict(abs_pos_emb=args.abs_pos_emb, rel_pos_bias=args.rel_pos_bias, rel_time_bias=args.rel_time_bias)
        return SASRec(**shared, **bias)
    if script == "train_v8":
        return HSTU(
            **shared,
            rel_pos_bias=args.rel_pos_bias,
            rel_time_bias=args.rel_time_bias,
            abs_pos_emb=args.abs_pos_emb,
            input_norm=args.input_norm,
            residual_gate=args.residual_gate,
            norm_affine=args.norm_affine,
            phi1=args.phi1,
        )
    if script == "train_v9":
        return HSTU(**shared, norm_affine=args.norm_affine, phi1=args.phi1, final_norm=not args.l2_norm)
    if script == "train_v11":
        return HSTU(**shared)
    raise ValueError(f"compare.py reads runs of train_v6.py to train_v9.py and train_v11.py, not {script}")


def load_run(
    run_dir: str, num_items: int, device: torch.device, data: dict
) -> Tuple[torch.nn.Module, argparse.Namespace, str]:
    """A run's model at its last checkpoint, its saved arguments, and the script that trained it.

    `data` is checkpoint.data_id() of the data the run is about to be scored on.
    """
    paths = sorted(glob.glob(os.path.join(run_dir, "epoch_*.pt")))
    assert paths, f"no checkpoint in {run_dir}"
    # weights_only=False: the checkpoint also holds RNG states (sasrec/checkpoint.py), and we wrote it
    state = torch.load(paths[-1], map_location="cpu", weights_only=False)
    args = argparse.Namespace(**state["args"])
    script = os.path.basename(os.path.normpath(run_dir)).split("-")[0]  # e.g. train_v9-ml-20m-seed42-...
    model = build_model(script, args, num_items)
    # weights saved under another weights_version would load without error and score wrong
    checkpoint.check_weights_version(paths[-1], state, model)
    # a run trained on other data would be scored on items it never saw, or on test items it trained on
    checkpoint.check_data(paths[-1], state, data)
    model.load_state_dict(state["model"])
    print(f"Loaded {paths[-1]} ({state['epoch']} epochs)")
    return model.to(device).eval(), args, script


def paired_gap(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """The gap mean(a) - mean(b) over the same users, and its standard error from test-set noise."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def bootstrap_interval(a: Sequence[float], b: Sequence[float], resamples: int, seed: int = 0) -> Tuple[float, float]:
    """95% interval of the gap from resampling users with replacement (a check on paired_gap)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    gaps = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(resamples)]
    low, high = np.percentile(gaps, [2.5, 97.5])
    return float(low), float(high)


def verdict(gap: float, test_se: float, seed_std: float) -> Tuple[float, str]:
    """The std of a gap between two single runs, and "A ahead", "B ahead" or "tie" at STDS of them."""
    total = math.sqrt(test_se**2 + 2 * seed_std**2)
    if abs(gap) <= STDS * total:
        return total, "tie"
    return total, "A ahead" if gap > 0 else "B ahead"


def main():
    parser = argparse.ArgumentParser(description="nanoSASRec compare two finished runs")
    parser.add_argument("run_a", type=str, help="Run directory, e.g. checkpoints/train_v9-ml-20m-seed42-1a2b3c4d")
    parser.add_argument("run_b", type=str, help="Run directory to compare it with")
    parser.add_argument("--dataset", type=str, default="ml-20m", help="Dataset both runs trained on")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--topk", type=int, default=10, help="K in HR@K and NDCG@K")
    parser.add_argument(
        "--seed-std",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("HR", "NDCG"),
        help="Std of HR@K and NDCG@K over seeds, in points. 0 counts test-set noise only",
    )
    parser.add_argument("--bootstrap", type=int, default=0, help="Also resample users this many times, as a check")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run computation")
    args = parser.parse_args()
    print(f"  {parser.description} (git: {get_git_sha()})")
    device = torch.device(args.device)

    user_train, user_valid, user_test, num_users, num_items, _, train_ts, valid_ts, test_ts, split = load_data(
        args.data_dir, args.dataset
    )
    modes = [mode for mode in ("valid", "test") if mode in split]
    data_id = checkpoint.data_id(args.data_dir, args.dataset, split)

    # per[run][mode] = (HR, NDCG) per user, in the same user order for both runs
    per: List[Dict[str, Tuple[List[float], List[float]]]] = []
    for run_dir in (args.run_a, args.run_b):
        model, run_args, script = load_run(run_dir, num_items, device, data_id)
        set_tf32(run_args.tf32)  # evaluate as the run's script did
        # v6 has no time bias, so its script evaluates without timestamps
        times = (
            {} if script == "train_v6" else dict(user_train_ts=train_ts, user_valid_ts=valid_ts, user_test_ts=test_ts)
        )
        per.append({})
        for mode in modes:
            with torch.no_grad():
                ranks = rank_held_out(
                    model,
                    user_train,
                    user_valid,
                    user_test,
                    num_users,
                    num_items,
                    run_args.max_len,
                    device,
                    mode=mode,
                    l2_norm=getattr(run_args, "l2_norm", False),
                    **times,
                )
            per[-1][mode] = tuple(map(list, zip(*(hit_and_ndcg(ranks[user], args.topk) for user in sorted(ranks)))))

    # Everything below is printed in points (x100), as in the docs
    print(f"\nA: {args.run_a}\nB: {args.run_b}")
    for mode in modes:
        print(f"\n{'Validation' if mode == 'valid' else 'Test'} ({len(per[0][mode][0]):,} users)")
        print(f"  {'':<8} {'A':>7} {'B':>7} {'A - B':>7} {'test SE':>8} {'seed':>6} {'gap std':>8}  gap +- 2 std    ")
        for i, metric in enumerate(METRICS):
            a, b = per[0][mode][i], per[1][mode][i]
            gap, test_se = paired_gap(a, b)
            seed_std = args.seed_std[i] / 100
            total, call = verdict(gap, test_se, seed_std)
            low, high = gap - STDS * total, gap + STDS * total  # leaves out 0 exactly when a run is ahead
            row = f"  {metric + '@' + str(args.topk):<8} {100 * np.mean(a):7.2f} {100 * np.mean(b):7.2f} {100 * gap:+7.2f}"
            row += f" {100 * test_se:8.2f} {100 * seed_std:6.2f} {100 * total:8.2f}  [{100 * low:+.2f}, {100 * high:+.2f}]  {call}"
            print(row)
            if args.bootstrap:
                # 95% interval from test-set noise only, by the formula and by resampling users:
                # they should agree
                low, high = gap - Z_95 * test_se, gap + Z_95 * test_se
                boot_low, boot_high = bootstrap_interval(a, b, args.bootstrap)
                print(
                    f"  {'':<8} 95% interval, test-set noise only: formula [{100 * low:+.2f}, {100 * high:+.2f}],",
                    end=" ",
                )
                print(f"bootstrap [{100 * boot_low:+.2f}, {100 * boot_high:+.2f}]")
    if not any(args.seed_std):
        print("\nWith --seed-std 0 0 only test-set noise counts; pass the std over seeds to add training noise.")


if __name__ == "__main__":
    main()
