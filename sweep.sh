#!/usr/bin/env bash
# sweep.sh - Launch the ML-20M benchmark runs (and v4 on ML-1M) on Modal
#
# Usage: bash sweep.sh            # launch every run
#        bash sweep.sh --from 2   # start at run 2 (1-based), e.g. after launching run 1 alone as a warm-up
set -euo pipefail

LOG_DIR="logs/sweep"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/sweep_$(date +%Y%m%d_%H%M%S).log"
echo "Sweep launched at $(date)" | tee "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

V5="python -u train_v4.py --dataset ml-20m --dim 256 --heads 8 --batch-size 128 --num-negatives 256"
V5_SHORT="--blocks 8 --epochs 3 --eval-every 3 --checkpoint-dir checkpoints/v5-3-epochs"
V5_AUTHORS="--attention-block-residual-from normed --attention-block-kv-from input"
V9_LOSS="--negatives position --temperature 0.05 --l2-norm"

# Each run goes to Modal's default GPU, an A10 (24 GB), unless it starts with "<gpu>|".
declare -a COMMANDS=(
    # The longest runs go first, so they start earliest. Launch this one alone first and let it
    # finish preprocessing (it fills the data volume), then run 'bash sweep.sh --from 2'.
    "python -u train_v9.py --dataset ml-20m"
    # v10's 16 blocks, and v7 at 16 blocks with v9's loss. The README's numbers ran on an A100 80GB
    # ("A100-80GB|..."), before the loss skipped padded positions; they now fit on an A10.
    "python -u train_v9.py --dataset ml-20m --blocks 16"
    "python -u train_v7.py --dataset ml-20m --blocks 16 $V9_LOSS"
    # v6-v8, and v10's 4 blocks, 100 epochs each
    "python -u train_v6.py --dataset ml-20m"
    "python -u train_v7.py --dataset ml-20m"
    "python -u train_v8.py --dataset ml-20m"
    "python -u train_v9.py --dataset ml-20m --blocks 4"
    # v9/v10's comparison: v7 trained with v9's loss
    "python -u train_v7.py --dataset ml-20m $V9_LOSS"
    # Appendix: v8 with the Dense All Action loss
    "python -u train_v11.py --dataset ml-20m"
    # v5 (train_v5.sh): which wire collapses the authors' block, then depth for both wirings.
    # The README's 100-epoch rows re-run the pre-LN commands with --epochs 100 once they finish.
    "$V5 $V5_SHORT"
    "$V5 $V5_SHORT --attention-block-residual-from normed"
    "$V5 $V5_SHORT --attention-block-kv-from input"
    "$V5 --blocks 16 --epochs 50 --eval-every 10"
    "$V5 --blocks 16 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 8 --epochs 50 --eval-every 10"
    "$V5 --blocks 8 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 4 --epochs 50 --eval-every 10"
    "$V5 --blocks 4 --epochs 50 --eval-every 10 $V5_AUTHORS"
    "$V5 --blocks 2 --epochs 50 --eval-every 10"
    "$V5 --blocks 2 --epochs 50 --eval-every 10 $V5_AUTHORS"
    # v4: ML-1M baseline
    "python -u train_v4.py --dataset ml-1m"
)

START=0
if [[ "${1:-}" == "--from" ]]; then
    START=$(( ${2:?--from needs a run number} - 1 ))
fi

for entry in "${COMMANDS[@]:START}"; do
    gpu="A10"
    cmd="$entry"
    if [[ "$entry" == *"|"* ]]; then
        gpu="${entry%%|*}"
        cmd="${entry#*|}"
    fi
    echo "Launching on $gpu: $cmd" | tee -a "$LOG_FILE"
    REMOTE_GPU_TYPE="$gpu" uv run modal run --detach remote.py --cmd "$cmd" 2>&1 | tee -a "$LOG_FILE"
    echo "---" | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "All runs launched. Check Modal dashboard for results." | tee -a "$LOG_FILE"
echo "Log saved to $LOG_FILE"