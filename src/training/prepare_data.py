#!/usr/bin/env python
"""
Prepare Synthetic Gauge Data for ERNIE Fine-tuning

Converts annotations.json to train.json and val.json in the format
expected by the Modal training script.

Usage:
    python prepare_synthetic_training.py
    python prepare_synthetic_training.py --val-ratio 0.1  # 10% validation
"""

import json
import random
from pathlib import Path
from collections import defaultdict
from typing import List, Dict

# Configuration
DATA_DIR = Path("/workspace/SpeedoMeter/data/synthetic")
SEED = 42
VAL_RATIO = 0.05  # 5% for validation (30 samples)

# Prompt templates by gauge type
PROMPTS = {
    "standard_pressure": [
        "What numerical value is the needle pointing to?",
        "What is the pressure reading on this gauge?",
        "Read the value shown on this pressure gauge.",
    ],
    "glycerin_filled": [
        "What numerical value is the needle pointing to?",
        "What is the pressure reading on this gauge?",
        "Read the value shown on this pressure gauge.",
    ],
    "bimetal_thermo": [
        "What numerical value is the needle pointing to?",
        "What is the temperature reading on this thermometer?",
        "Read the value shown on this temperature gauge.",
    ],
}

# Generic prompts (used most of the time for consistency)
GENERIC_PROMPT = "What numerical value is the needle pointing to?"


def create_training_sample(annotation: Dict, use_generic: bool = True) -> Dict:
    """Convert a single annotation to training format."""

    gauge_type = annotation["gauge_type"]
    reading = annotation["reading"]
    unit = annotation["unit"]
    filename = annotation["filename"]

    # Choose prompt
    if use_generic:
        prompt = GENERIC_PROMPT
    else:
        prompt = random.choice(PROMPTS.get(gauge_type, [GENERIC_PROMPT]))

    # Simple numeric response (easier to parse)
    response = str(reading)

    # Build sample in expected format
    sample = {
        "question_id": f"synthetic_{filename.replace('.png', '')}",
        "image_path": f"images/{filename}",
        "image_type": gauge_type,
        "gauge_type": gauge_type,
        "split": "synthetic",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image",
                        "image_path": f"images/{filename}"
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": response
                    }
                ]
            }
        ],
        # Ground truth for evaluation
        "ground_truth": {
            "value": reading,
            "unit": unit
        },
        # Evaluation config (for MSE/MAE calculation)
        "evaluator": "numeric_matching",
        "evaluator_kwargs": json.dumps({
            "value": reading,
            "tolerance": 5,  # Within ±5 is considered correct
            "scale_max": annotation["scale_max"]
        })
    }

    return sample


def stratified_split(annotations: List[Dict], val_ratio: float, seed: int) -> tuple:
    """Split annotations into train/val with stratification by gauge type."""

    random.seed(seed)

    # Group by gauge type
    by_type = defaultdict(list)
    for ann in annotations:
        by_type[ann["gauge_type"]].append(ann)

    train_samples = []
    val_samples = []

    for gauge_type, type_annotations in by_type.items():
        # Shuffle within type
        random.shuffle(type_annotations)

        # Calculate split point
        n_val = max(1, int(len(type_annotations) * val_ratio))

        # Split
        val_samples.extend(type_annotations[:n_val])
        train_samples.extend(type_annotations[n_val:])

    # Shuffle final lists
    random.shuffle(train_samples)
    random.shuffle(val_samples)

    return train_samples, val_samples


def main(val_ratio: float = VAL_RATIO):
    """Main function to prepare training data."""

    print("=" * 60)
    print("Preparing Synthetic Gauge Training Data")
    print("=" * 60)

    # Load annotations
    annotations_file = DATA_DIR / "annotations.json"
    with open(annotations_file) as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} annotations from {annotations_file}")

    # Show distribution
    print("\nGauge type distribution:")
    by_type = defaultdict(int)
    for ann in annotations:
        by_type[ann["gauge_type"]] += 1
    for gt, count in sorted(by_type.items()):
        print(f"  {gt}: {count}")

    # Stratified split
    train_anns, val_anns = stratified_split(annotations, val_ratio, SEED)

    print(f"\nSplit: {len(train_anns)} train, {len(val_anns)} val ({val_ratio:.0%} validation)")

    # Convert to training format
    print("\nConverting to training format...")

    train_samples = [create_training_sample(ann) for ann in train_anns]
    val_samples = [create_training_sample(ann) for ann in val_anns]

    # Save
    train_file = DATA_DIR / "train.json"
    val_file = DATA_DIR / "val.json"

    with open(train_file, "w") as f:
        json.dump(train_samples, f, indent=2)

    with open(val_file, "w") as f:
        json.dump(val_samples, f, indent=2)

    print(f"\nSaved:")
    print(f"  Train: {train_file} ({len(train_samples)} samples)")
    print(f"  Val: {val_file} ({len(val_samples)} samples)")

    # Print sample
    print("\nSample training entry:")
    sample = train_samples[0]
    print(f"  Question ID: {sample['question_id']}")
    print(f"  Image: {sample['image_path']}")
    print(f"  Gauge type: {sample['gauge_type']}")
    print(f"  Prompt: {sample['messages'][0]['content'][0]['text']}")
    print(f"  Response: {sample['messages'][1]['content'][0]['text']}")
    print(f"  Ground truth: {sample['ground_truth']}")

    # Validation split distribution
    print("\nValidation set distribution:")
    val_by_type = defaultdict(int)
    for s in val_samples:
        val_by_type[s["gauge_type"]] += 1
    for gt, count in sorted(val_by_type.items()):
        print(f"  {gt}: {count}")

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare synthetic data for training")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO,
                        help=f"Validation set ratio (default: {VAL_RATIO})")

    args = parser.parse_args()
    main(val_ratio=args.val_ratio)
