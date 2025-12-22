#!/bin/bash
# MeterMind - Run Training on Modal
# Usage: ./scripts/train.sh [experiment_name] [max_steps]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Default parameters
EXPERIMENT_NAME=${1:-"experiment_$(date +%Y%m%d_%H%M%S)"}
MAX_STEPS=${2:-285}  # 1 epoch by default

echo "=============================================="
echo "MeterMind - Training on Modal"
echo "=============================================="
echo "Experiment: $EXPERIMENT_NAME"
echo "Max steps: $MAX_STEPS"
echo ""

cd "$PROJECT_DIR"

# Training presets
case "$MAX_STEPS" in
    50)
        echo "Running: Quick test (50 steps)"
        ;;
    285)
        echo "Running: 1 epoch training"
        ;;
    570)
        echo "Running: 2 epoch training"
        ;;
    855)
        echo "Running: 3 epoch training (full)"
        ;;
    *)
        echo "Running: Custom ($MAX_STEPS steps)"
        ;;
esac

echo ""

# Run training
modal run src/training/modal_finetune.py \
    --name "$EXPERIMENT_NAME" \
    --max-steps "$MAX_STEPS" \
    --lr 2e-4 \
    --r 8 \
    --alpha 16

echo ""
echo "=============================================="
echo "Training complete!"
echo "=============================================="
echo "Experiment: $EXPERIMENT_NAME"
echo ""
echo "View results:"
echo "  modal run src/training/modal_finetune.py --list-exp"
