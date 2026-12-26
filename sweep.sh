#!/usr/bin/env bash
# sweep.sh - Launch the runs behind the README's results table and CURRICULUM's results tables on Modal
# (ML-20M, and v4 on ML-1M). Older ablations that cite their own commit, v1-v3 and the v11 appendix aren't here.
#
# Usage: bash sweep.sh                # launch every run
#        bash sweep.sh --new          # only v4-v7, whose init changed in 1.0.0; v8-v10 carry over from v0.5.0
#        bash sweep.sh --dry-run      # print the numbered list instead of launching
#        bash sweep.sh --from 2       # start at run 2 (1-based), e.g. after launching run 1 by hand as a warm-up
#
# The flags combine, e.g. 'bash sweep.sh --new --dry-run'.
set -euo pipefail

NEW_ONLY=false
DRY_RUN=false
START=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --new) NEW_ONLY=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --from)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "--from needs a run number, 1 or more" >&2; exit 1; }
            START=$(( $2 - 1 )); shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done

# Every run writes to one checkpoint folder per release, so a rerun after a code change can't resume
# a run from older code (DETAILS.md, Checkpoints). checkpoints/0.5.0 holds the 0.5.0 runs.
CKPT="--checkpoint-dir checkpoints/1.0.0"
V5_BASE="python -u train_v4.py --dataset ml-20m --dim 256 --heads 8 --batch-size 128 --num-negatives 256"
V5="$V5_BASE $CKPT"
# The 3-epoch runs get their own folder: the run folder ignores --epochs, so they would otherwise share
# one with the 100-epoch 8-block run
V5_SHORT="$V5_BASE --blocks 8 --epochs 3 --eval-every 3 --checkpoint-dir checkpoints/1.0.0/v5-3-epochs"
V5_AUTHORS="--attention-block-residual-from normed --attention-block-kv-from input"
V9_LOSS="--negatives position --temperature 0.05 --l2-norm"

# New in 1.0.0, seed 42 unless noted: every run of v4-v7, whose embeddings start from a new init.
# Run 1 takes about 15 minutes. Launch it alone first, to check that the code trains and to fill the
# data volume: copy its command from 'bash sweep.sh --new --dry-run' into
# 'uv run modal run --detach remote.py --cmd "..."', then run 'bash sweep.sh --new --from 2'.
# After run 1 the longest runs go first, so they start earliest.
NEW=(
    # v5 (train_v5.sh), which wire collapses the SASRec authors' block (the block in the code released
    # with the paper): pre-LN for 3 epochs at 8 blocks
    "$V5_SHORT"
    # 16 blocks: v7 with v9's recipe (CURRICULUM v10), and v5's deepest pair
    "python -u train_v7.py --dataset ml-20m --blocks 16 $V9_LOSS $CKPT"
    "$V5 --blocks 16 --epochs 100 --eval-every 10"
    "$V5 --blocks 16 --epochs 100 --eval-every 10 $V5_AUTHORS"
    # v7 with v9's recipe at 8 blocks. Seeds 43 to 46 measure the seed-to-seed noise that compare.py's
    # --seed-std takes, and settle the comparison with v9 on the mean of 5 seeds (CURRICULUM, Reading the Metrics)
    "python -u train_v7.py --dataset ml-20m $V9_LOSS $CKPT"
    "python -u train_v7.py --dataset ml-20m $V9_LOSS --seed 43 $CKPT"
    "python -u train_v7.py --dataset ml-20m $V9_LOSS --seed 44 $CKPT"
    "python -u train_v7.py --dataset ml-20m $V9_LOSS --seed 45 $CKPT"
    "python -u train_v7.py --dataset ml-20m $V9_LOSS --seed 46 $CKPT"
    # v7, and what each piece of its bias is worth (CURRICULUM v7)
    "python -u train_v7.py --dataset ml-20m $CKPT"
    "python -u train_v7.py --dataset ml-20m --rel-time-bias none $CKPT"
    "python -u train_v7.py --dataset ml-20m --rel-pos-bias none $CKPT"
    "python -u train_v7.py --dataset ml-20m --no-abs-pos-emb $CKPT"
    # v6
    "python -u train_v6.py --dataset ml-20m $CKPT"
    # v5 (train_v5.sh): depth for both wirings at 8, 4 and 2 blocks
    "$V5 --blocks 8 --epochs 100 --eval-every 10"
    "$V5 --blocks 8 --epochs 100 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 4 --epochs 100 --eval-every 10"
    "$V5 --blocks 4 --epochs 100 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 2 --epochs 100 --eval-every 10"
    "$V5 --blocks 2 --epochs 100 --eval-every 10 $V5_AUTHORS"
    # v5: each of the authors' two wires on its own, 3 epochs at 8 blocks
    "$V5_SHORT --attention-block-residual-from normed"
    "$V5_SHORT --attention-block-kv-from input"
    # v4: the ML-1M baseline in CURRICULUM v4 (that table's v1-v3 rows come from the script printed there)
    "python -u train_v4.py --dataset ml-1m $CKPT"
)

# Carried over from v0.5.0, seed 42 unless noted. v8-v10 run HSTU's layer, which starts and trains
# exactly as it did in v0.5.0, so these weren't rerun for 1.0.0: their results come from the v0.5.0
# runs, whose checkpoints are in checkpoints/0.5.0. Seeds 45 and 46 of v9 are new in 1.0.0, for the
# mean of 5 seeds, and are in checkpoints/1.0.0. Launched from here, every run in this file trains
# from scratch into checkpoints/1.0.0, unless that folder already holds a run of the same command:
# then it resumes it, and a finished one only loads its last checkpoint and scores it.
CARRIED=(
    # v10: HSTU at 16 and 4 blocks
    "python -u train_v9.py --dataset ml-20m --blocks 16 $CKPT"
    "python -u train_v9.py --dataset ml-20m --blocks 4 $CKPT"
    # v8 and v9 at 8 blocks, and seeds 43 to 46 of v9 for the mean of 5 seeds
    "python -u train_v8.py --dataset ml-20m $CKPT"
    "python -u train_v9.py --dataset ml-20m $CKPT"
    "python -u train_v9.py --dataset ml-20m --seed 43 $CKPT"
    "python -u train_v9.py --dataset ml-20m --seed 44 $CKPT"
    "python -u train_v9.py --dataset ml-20m --seed 45 $CKPT"
    "python -u train_v9.py --dataset ml-20m --seed 46 $CKPT"
)

COMMANDS=("${NEW[@]}")
if [[ "$NEW_ONLY" == false ]]; then
    COMMANDS+=("${CARRIED[@]}")
fi

if [[ "$DRY_RUN" == true ]]; then
    for i in "${!COMMANDS[@]}"; do
        (( i >= START )) && echo "$(( i + 1 )). ${COMMANDS[$i]}"
    done
    exit 0
fi

LOG_DIR="logs/sweep"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/sweep_$(date +%Y%m%d_%H%M%S).log"
echo "Sweep launched at $(date)" | tee "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Each run goes to remote.py's default GPU, an A10 (24 GB), which fits every run here
for cmd in "${COMMANDS[@]:START}"; do
    echo "Launching: $cmd" | tee -a "$LOG_FILE"
    uv run modal run --detach remote.py --cmd "$cmd" 2>&1 | tee -a "$LOG_FILE"
    echo "---" | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "All runs launched. Check Modal dashboard for results." | tee -a "$LOG_FILE"
echo "Log saved to $LOG_FILE"
