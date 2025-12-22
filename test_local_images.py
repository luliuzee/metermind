#!/usr/bin/env python3
"""Test MeterMind endpoint with local gauge images."""

import base64
import json
import time
import requests
from pathlib import Path

ENDPOINT_URL = "https://zero-vision--metermind-simple-gaugereader-predict.modal.run"
DATA_DIR = Path("/workspace/SpeedoMeter/data/synthetic")

def load_annotations():
    """Load ground truth annotations."""
    with open(DATA_DIR / "annotations.json") as f:
        return {a["filename"]: a["reading"] for a in json.load(f)}

def test_image(image_path: Path, ground_truth: float) -> dict:
    """Test a single image."""
    # Read and encode image
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    start = time.time()
    try:
        resp = requests.post(
            ENDPOINT_URL,
            json={"image": image_b64},
            headers={"Content-Type": "application/json"},
            timeout=300,
        )
        elapsed = time.time() - start
        result = resp.json()

        predicted = result.get("reading")
        error = abs(predicted - ground_truth) if predicted is not None else None

        return {
            "image": image_path.name,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "error": error,
            "latency": elapsed,
            "raw": result,
        }
    except Exception as e:
        return {
            "image": image_path.name,
            "ground_truth": ground_truth,
            "error": str(e),
            "latency": time.time() - start,
        }

def main():
    print("=" * 60)
    print("MeterMind Local Image Test")
    print("=" * 60)
    print(f"Endpoint: {ENDPOINT_URL}")
    print()

    annotations = load_annotations()
    images_dir = DATA_DIR / "images"

    # Select 5 diverse images
    test_files = [
        "standard_pressure_001.png",  # 70 PSI
        "standard_pressure_050.png",  # Different reading
        "temperature_001.png",        # Temperature gauge
        "oil_pressure_001.png",       # Oil pressure
        "vacuum_001.png",             # Vacuum gauge
    ]

    print("Testing 5 images (first request may take 1-2 min for cold start)...")
    print()

    results = []
    for filename in test_files:
        path = images_dir / filename
        if not path.exists():
            print(f"  Skipping {filename} (not found)")
            continue

        gt = annotations.get(filename, 0)
        print(f"Testing: {filename} (ground truth: {gt})")

        result = test_image(path, gt)
        results.append(result)

        if result.get("predicted") is not None:
            raw = result.get("raw", {}).get("raw_response", "")
            print(f"  Predicted: {result['predicted']}, Error: {result['error']:.1f}, Time: {result['latency']:.1f}s")
            print(f"  Raw response: '{raw}'")
        else:
            print(f"  ERROR: {result.get('raw', result)}")
            print(f"  Time: {result['latency']:.1f}s")
        print()

    # Summary
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    valid = [r for r in results if r.get("predicted") is not None]
    if valid:
        avg_error = sum(r["error"] for r in valid) / len(valid)
        avg_latency = sum(r["latency"] for r in valid) / len(valid)
        print(f"Successful predictions: {len(valid)}/{len(results)}")
        print(f"Average error: {avg_error:.2f}")
        print(f"Average latency: {avg_latency:.2f}s")
    else:
        print("No successful predictions")

if __name__ == "__main__":
    main()
