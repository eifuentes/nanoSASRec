#!/usr/bin/env bash
# sweep.sh - Launch the runs behind the README benchmark table and CURRICULUM's results tables on Modal
# (ML-20M, and v4 on ML-1M). Older ablations that cite their own commit, v1-v3 and the v11 appendix aren't here.
#
# Usage: bash sweep.sh                # launch every run
#        bash sweep.sh --new          # only the runs added in v0.5.0; the rest carry over from v0.4.0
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
        --from) START=$(( ${2:?--from needs a run number} - 1 )); shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done

# Every run writes to one checkpoint folder per release, so a rerun after a code change can't resume
# a run from older code (DETAILS.md, Checkpoints). This release is v0.5.0; its folder is named v1.0.0
# because that was the planned version when the runs started, and renaming it would orphan their checkpoints.
CKPT="--checkpoint-dir checkpoints/v1.0.0"
V5_BASE="python -u train_v4.py --dataset ml-20m --dim 256 --heads 8 --batch-size 128 --num-negatives 256"
V5="$V5_BASE $CKPT"
# The 3-epoch runs get their own folder: the run folder ignores --epochs, so they would otherwise share
# one with the 100-epoch 8-block run
V5_SHORT="$V5_BASE --blocks 8 --epochs 3 --eval-every 3 --checkpoint-dir checkpoints/v1.0.0/v5-3-epochs"
V5_AUTHORS="--attention-block-residual-from normed --attention-block-kv-from input"
V9_LOSS="--negatives position --temperature 0.05 --l2-norm"

# Added in v0.5.0, seed 42 unless noted. v7+ read now_ts (CURRICULUM v7), so all their runs are new;
# v4 on ML-1M was rerun for the release too.
# The longest runs go first, so they start earliest. Launch run 1 alone first and let it finish
# preprocessing (it fills the data volume): copy its command from 'bash sweep.sh --new --dry-run'
# into 'uv run modal run --detach remote.py --cmd "..."', then run 'bash sweep.sh --new --from 2'.
NEW=(
    # v10: 16 blocks
    "python -u train_v9.py --dataset ml-20m --blocks 16 $CKPT"
    "python -u train_v7.py --dataset ml-20m --blocks 16 $V9_LOSS $CKPT"
    # v7-v9 at 8 blocks
    "python -u train_v7.py --dataset ml-20m $CKPT"
    "python -u train_v8.py --dataset ml-20m $CKPT"
    "python -u train_v9.py --dataset ml-20m $CKPT"
    "python -u train_v7.py --dataset ml-20m $V9_LOSS $CKPT"
    # v10: 4 blocks
    "python -u train_v9.py --dataset ml-20m --blocks 4 $CKPT"
    # CURRICULUM v7: what each piece of the bias is worth
    "python -u train_v7.py --dataset ml-20m --rel-time-bias none $CKPT"
    "python -u train_v7.py --dataset ml-20m --rel-pos-bias none $CKPT"
    "python -u train_v7.py --dataset ml-20m --no-abs-pos-emb $CKPT"
    # Seeds 43 and 44 of the closest 8-block pair measure the seed-to-seed noise that compare.py's
    # --seed-std takes, and settle that pair on the mean of 3 seeds (CURRICULUM, Reading the Metrics)
    "python -u train_v7.py --dataset ml-20m $V9_LOSS --seed 43 $CKPT"
    "python -u train_v7.py --dataset ml-20m $V9_LOSS --seed 44 $CKPT"
    "python -u train_v9.py --dataset ml-20m --seed 43 $CKPT"
    "python -u train_v9.py --dataset ml-20m --seed 44 $CKPT"
    # v4: the ML-1M baseline in CURRICULUM v4 (that table's v1-v3 rows come from the script printed there)
    "python -u train_v4.py --dataset ml-1m $CKPT"
)

# Carried over from v0.4.0, seed 42. v5 and v6 don't use time, and their code gives the same results
# as at the v0.4.0 runs' commit, so these weren't rerun for v0.5.0.
CARRIED=(
    "python -u train_v6.py --dataset ml-20m $CKPT"
    # v5 (train_v5.sh): depth for both wirings, then which wire collapses the authors' block.
    # pre-LN goes straight to 100 epochs here; its 50-epoch test numbers in CURRICULUM v5 come
    # from train_v5.sh
    "$V5 --blocks 16 --epochs 100 --eval-every 10"
    "$V5 --blocks 8 --epochs 100 --eval-every 10"
    "$V5 --blocks 4 --epochs 100 --eval-every 10"
    "$V5 --blocks 2 --epochs 100 --eval-every 10"
    "$V5 --blocks 16 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 8 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 4 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 2 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5_SHORT"
    "$V5_SHORT --attention-block-residual-from normed"
    "$V5_SHORT --attention-block-kv-from input"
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
