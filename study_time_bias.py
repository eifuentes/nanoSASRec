"""
study_time_bias.py - why does measuring time gaps from the predicted item help so much?

With --time-bias-from next (train_v7.py, train_v9.py), each position measures its time gaps from
the item it predicts, not from its own item. At evaluation the last position then reads the
held-out item's own timestamp: the model is told the exact second the user rated the movie it
has to guess. On ML-20M that adds 2.7 points of HR@10. This script asks two questions of four
finished 8-block runs (HSTU, and SASRec with HSTU's bias and recipe, each trained both ways):

    1. Where does the gain come from? Users are grouped by the time between their last input
       item and the held-out item, and own is compared with next group by group.
    2. How much survives a less exact time? A live system knows when the request arrived, not
       when the user will act on the answer. The next models are scored again with the time at
       the last position moved earlier, by 1 minute up to 1 day, never before the last input item.

Nothing is trained: it loads each run's last checkpoint, so train the four runs in RUNS first.

Run: `uv run modal run --detach remote.py --cmd "python -u study_time_bias.py --dataset ml-20m"`
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import torch

from sasrec import get_git_sha, set_tf32
from sasrec.dataset import load_data
from sasrec.evaluate import hit_rate_and_ndcg, rank_held_out
from sasrec.model import HSTU, SASRec

# label -> the run's directory under --checkpoint-dir, as sasrec/checkpoint.py names it, with
# {dataset} filled in. "recipe" is v9's: --negatives position --temperature 0.05 --l2-norm.
RUNS = {
    "HSTU, own": "train_v9-{dataset}-seed42-44136fa3",  # train_v9.py
    "HSTU, next": "train_v9-{dataset}-seed42-1e0bc8b8",  # train_v9.py --time-bias-from next
    "SASRec + recipe, own": "train_v7-{dataset}-seed42-6e55d545",  # train_v7.py + recipe
    "SASRec + recipe, next": "train_v7-{dataset}-seed42-12ea665f",  # the same, --time-bias-from next
}

MINUTE, HOUR, DAY = 60, 3600, 86400
# question 1: groups of the gap between the last input item and the held-out item, as
# (label, upper bound in seconds, exclusive)
GAP_GROUPS = [
    ("same second", 1),
    ("under 1 minute", MINUTE),
    ("1 minute to 1 hour", HOUR),
    ("1 hour to 1 day", DAY),
    ("1 to 30 days", 30 * DAY),
    ("over 30 days", float("inf")),
]
# question 2: how many seconds before the held-out item's time the request is said to arrive
SHIFTS = [("1 minute", MINUTE), ("10 minutes", 10 * MINUTE), ("1 hour", HOUR), ("1 day", DAY)]


def load_run(run_dir: str, num_items: int, device: torch.device) -> Tuple[torch.nn.Module, argparse.Namespace]:
    """Rebuild a run's model from the arguments saved in its last checkpoint, as its script does."""
    paths = sorted(glob.glob(os.path.join(run_dir, "epoch_*.pt")))
    assert paths, f"no checkpoint in {run_dir}: train that run first"
    # weights_only=False: the checkpoint also holds RNG states (sasrec/checkpoint.py), and we wrote it
    state = torch.load(paths[-1], map_location="cpu", weights_only=False)
    # a run from before --time-bias-from existed measured gaps from each position's own item
    args = argparse.Namespace(**{"time_bias_from": "own", **state["args"]})
    shared = dict(
        num_items=num_items,
        max_seq_len=args.max_len,
        dropout_rate=args.dropout,
        embedding_dim=args.dim,
        num_blocks=args.blocks,
        num_heads=args.heads,
    )
    if os.path.basename(run_dir).startswith("train_v9"):
        model = HSTU(**shared, norm_affine=args.norm_affine, phi1=args.phi1, final_norm=not args.l2_norm)
    else:
        model = SASRec(
            **shared,
            ffn_dim=args.ffn_dim,
            ffn_activation=args.ffn_activation,
            residual_gate=args.residual_gate,
            abs_pos_emb=args.abs_pos_emb,
            rel_pos_bias=args.rel_pos_bias,
            rel_time_bias=args.rel_time_bias,
        )
    model.load_state_dict(state["model"])
    print(f"Loaded {paths[-1]} ({state['epoch']} epochs, time_bias_from={args.time_bias_from})")
    return model.to(device).eval(), args


def group_of(gap: float) -> str:
    """The GAP_GROUPS label a gap in seconds falls in."""
    return next(label for label, upper in GAP_GROUPS if gap < upper)


def hr(ranks: Dict[int, int], users: List[int], topk: int) -> float:
    """HR@K over `users` only."""
    return hit_rate_and_ndcg((ranks[user] for user in users), topk)[0]


def main():
    parser = argparse.ArgumentParser(description="nanoSASRec time bias study")
    parser.add_argument("--dataset", type=str, default="ml-20m", help="Dataset the runs in RUNS were trained on")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Where the runs' checkpoints are")
    parser.add_argument("--topk", type=int, default=10, help="Cutoff for HR@K")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run computation")
    parser.add_argument(
        "--out", type=str, default="checkpoints/study_time_bias.json", help="Also save every user's rank here"
    )
    args = parser.parse_args()
    print(f"{parser.description} (git: {get_git_sha()})")
    device = torch.device(args.device)

    user_train, user_valid, user_test, num_users, num_items, _, train_ts, valid_ts, test_ts, _ = load_data(
        args.data_dir, args.dataset
    )

    # Per user: the last item the model reads and the item it has to rank, as timestamps.
    # Validation reads the training items; test reads them plus the validation item.
    last_input_ts = {
        "valid": {user: train_ts[user][-1] for user in user_valid if user_valid[user]},
        "test": {user: valid_ts[user][0] for user in user_test if user_test[user]},
    }
    held_out_ts = {
        "valid": {user: valid_ts[user][0] for user in last_input_ts["valid"]},
        "test": {user: test_ts[user][0] for user in last_input_ts["test"]},
    }
    modes = ("valid", "test")
    gaps = {
        mode: {user: held_out_ts[mode][user] - last_input_ts[mode][user] for user in held_out_ts[mode]}
        for mode in modes
    }

    # ranks[run label][mode][request time] = {user: rank of the held-out item}. The request time is
    # "exact" (the held-out item's own timestamp), one of SHIFTS earlier, or "last input" (gap 0).
    ranks: Dict[str, Dict[str, Dict[str, Dict[int, int]]]] = {}
    for label, run_name in RUNS.items():
        run_dir = os.path.join(args.checkpoint_dir, run_name.format(dataset=args.dataset))
        model, run_args = load_run(run_dir, num_items, device)
        set_tf32(run_args.tf32)

        def rank(mode: str, request_ts: Optional[Dict[int, int]] = None) -> Dict[int, int]:
            with torch.no_grad():
                return rank_held_out(
                    model,
                    user_train,
                    user_valid,
                    user_test,
                    num_users,
                    num_items,
                    run_args.max_len,
                    device,
                    mode=mode,
                    user_train_ts=train_ts,
                    user_valid_ts=valid_ts,
                    l2_norm=run_args.l2_norm,
                    user_test_ts=test_ts,
                    time_bias_from=run_args.time_bias_from,
                    request_ts=request_ts,
                )

        ranks[label] = {}
        for mode in modes:
            ranks[label][mode] = {"exact": rank(mode)}
            hr_at, ndcg_at = hit_rate_and_ndcg(ranks[label][mode]["exact"].values(), args.topk)
            print(f"  {label} ({mode}): HR@{args.topk}: {hr_at:.4f} NDCG@{args.topk}: {ndcg_at:.4f}")
            if run_args.time_bias_from != "next":
                continue  # an own model never reads the request time
            for shift_label, shift in SHIFTS:
                # the request can't arrive before the last item the user is known to have rated
                request_ts = {
                    user: max(held_out_ts[mode][user] - shift, last_input_ts[mode][user]) for user in gaps[mode]
                }
                ranks[label][mode][shift_label] = rank(mode, request_ts)
            ranks[label][mode]["last input"] = rank(mode, last_input_ts[mode])

    # How far apart are consecutive ratings? Every training gap, in the same groups.
    train_gap_counts = dict.fromkeys((label for label, _ in GAP_GROUPS), 0)
    for timestamps in train_ts.values():
        for earlier, later in zip(timestamps, timestamps[1:]):
            train_gap_counts[group_of(later - earlier)] += 1
    num_train_gaps = sum(train_gap_counts.values())

    for mode in modes:
        users_in = {
            label: [user for user, gap in gaps[mode].items() if group_of(gap) == label] for label, _ in GAP_GROUPS
        }
        num_ranked = len(gaps[mode])

        print(f"\n## 1. HR@{args.topk} by the gap between the last input item and the held-out item ({mode})\n")
        print(
            "| gap | training gaps | users | HSTU, own | HSTU, next | gain | SASRec + recipe, own | SASRec + recipe, next | gain |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for group, users in list(users_in.items()) + [("all users", list(gaps[mode]))]:
            cells = [group]
            cells.append(f"{train_gap_counts[group] / num_train_gaps:.1%}" if group in train_gap_counts else "100%")
            cells.append(f"{len(users):,} ({len(users) / num_ranked:.1%})")
            for arch in ("HSTU", "SASRec + recipe"):
                if not users:
                    cells += ["-", "-", "-"]
                    continue
                own = hr(ranks[f"{arch}, own"][mode]["exact"], users, args.topk)
                nxt = hr(ranks[f"{arch}, next"][mode]["exact"], users, args.topk)
                cells += [f"{own:.4f}", f"{nxt:.4f}", f"{100 * (nxt - own):+.1f}"]
            print("| " + " | ".join(cells) + " |")

        print(f"\n## 2. HR@{args.topk} of the next models when the request arrives earlier ({mode})\n")
        print(
            "| time given at the last position | users moved to the last input item's time | HSTU, next | SASRec + recipe, next |"
        )
        print("|---|---|---|---|")
        everyone = list(gaps[mode])
        rows = [("the held-out item's own time (as trained)", "exact", 0.0)]
        rows += [
            (f"{shift_label} earlier", shift_label, sum(gap <= shift for gap in gaps[mode].values()) / num_ranked)
            for shift_label, shift in SHIFTS
        ]
        rows += [("the last input item's time", "last input", 1.0)]
        for row_label, key, moved in rows:
            cells = [
                hr(ranks[f"{arch}, next"][mode][key], everyone, args.topk) for arch in ("HSTU", "SASRec + recipe")
            ]
            print(f"| {row_label} | {moved:.1%} | " + " | ".join(f"{cell:.4f}" for cell in cells) + " |")
        own_cells = [
            hr(ranks[f"{arch}, own"][mode]["exact"], everyone, args.topk) for arch in ("HSTU", "SASRec + recipe")
        ]
        print(
            "| (own models, which read no request time) | - | "
            + " | ".join(f"{cell:.4f}" for cell in own_cells)
            + " |"
        )

    # Save the gaps and every rank, so the tables can be regrouped without scoring again
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"git": get_git_sha(), "runs": RUNS, "gaps": gaps, "ranks": ranks}, f)
    print(f"\nSaved every user's gap and rank to {args.out}")


if __name__ == "__main__":
    main()
