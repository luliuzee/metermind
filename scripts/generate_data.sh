#!/bin/bash
# MeterMind - Generate Synthetic Gauge Data
# Usage: ./scripts/generate_data.sh [images_per_type]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Default: 200 images per gauge type (600 total)
IMAGES_PER_TYPE=${1:-200}
OUTPUT_DIR="$PROJECT_DIR/data/synthetic"

echo "=============================================="
echo "MeterMind - Synthetic Data Generation"
echo "=============================================="
echo "Output: $OUTPUT_DIR"
echo "Images per type: $IMAGES_PER_TYPE"
echo ""

# Activate conda environment if available
if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate paddle_ocr 2>/dev/null || true
fi

# Generate synthetic images
echo "[1/2] Generating synthetic gauge images..."
python "$PROJECT_DIR/src/generation/generate.py" \
    --output "$OUTPUT_DIR" \
    --per-type "$IMAGES_PER_TYPE" \
    --seed 42

# Prepare training splits
echo ""
echo "[2/2] Preparing training/validation splits..."
python "$PROJECT_DIR/src/training/prepare_data.py" \
    --val-ratio 0.05

echo ""
echo "=============================================="
echo "Data generation complete!"
echo "=============================================="
echo "  Images: $OUTPUT_DIR/images/"
echo "  Annotations: $OUTPUT_DIR/annotations.json"
echo "  Train set: $OUTPUT_DIR/train.json"
echo "  Val set: $OUTPUT_DIR/val.json"
