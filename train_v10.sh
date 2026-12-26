#!/usr/bin/env bash
# train_v10.sh - Does HSTU keep improving with depth?
#
# HSTU's headline claim is that it scales. This runs train_v9.py (the HSTU layer with HSTU's
# training recipe) at 4, 8 and 16 blocks on ML-20M, 100 epochs each, shallow runs first.
# 16 blocks with 8 heads of 32 dimensions is the shape of HSTU-large (Zhai et al. 2024). v5 sweeps
# SASRec the same way, and CURRICULUM v10 compares the two. CURRICULUM v10 also compares
# train_v7.py --negatives position --temperature 0.05 --l2-norm at 8 and 16 blocks (sweep.sh
# runs those).
#
# 16 blocks peak at about 18 GiB of GPU memory, so the sweep fits on a 24 GB A10 (CURRICULUM v10).
#
# Usage: bash train_v10.sh [device]
# Example: bash train_v10.sh cuda
set -euo pipefail

DEVICE="${1:-cpu}"
DATASET="ml-20m"
EPOCHS=100
EVAL_EVERY=10
SEED=42
LOG_DIR="logs/v10"

mkdir -p "$LOG_DIR"

echo "============================================================="
echo "  v10: HSTU depth scaling on $DATASET"
echo "  Device: $DEVICE | Epochs: $EPOCHS | Seed: $SEED"
echo "============================================================="

# Step 0: Download and preprocess
echo ""
echo "[Step 0] Preprocessing $DATASET..."
uv run python -u data.py --dataset "$DATASET"

# Step 1: depth scaling. Everything else is train_v9.py's defaults. tee -a appends: run again after
# an interruption, each run resumes from its last checkpoint, and the earlier epochs stay in the log.
for BLOCKS in 4 8 16; do
    LOG_FILE="$LOG_DIR/${DATASET}_blocks${BLOCKS}.log"
    echo ""
    echo "============================================================"
    echo "  Training $BLOCKS blocks"
    echo "  Logging to: $LOG_FILE"
    echo "============================================================"
    uv run python -u train_v9.py \
        --dataset "$DATASET" \
        --device "$DEVICE" \
        --blocks "$BLOCKS" \
        --epochs "$EPOCHS" \
        --eval-every "$EVAL_EVERY" \
        --seed "$SEED" \
        2>&1 | tee -a "$LOG_FILE"
done

echo ""
echo "========================================================================="
echo "  Done! Logs saved to $LOG_DIR/"
echo "  Compare final metrics across depths, and with v5's SASRec sweep."
echo "========================================================================="
