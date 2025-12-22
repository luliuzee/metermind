#!/bin/bash
# MeterMind - Upload Data to Modal Volume
# Usage: ./scripts/upload_to_modal.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=============================================="
echo "MeterMind - Upload to Modal Volume"
echo "=============================================="

cd "$PROJECT_DIR"

# Upload using Modal script
modal run src/training/modal_finetune.py --upload

echo ""
echo "=============================================="
echo "Upload complete!"
echo "=============================================="
echo "Verify with: modal volume ls synthetic-gauge-data /synthetic"
