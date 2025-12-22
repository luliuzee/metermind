#!/usr/bin/env python3
"""Test the deployed MeterMind endpoint with sample images."""

import base64
import json
import time
import requests
from pathlib import Path

# Endpoint URL
ENDPOINT_URL = "https://zero-vision--metermind-gauge-reader-metermindendpoint-predict.modal.run"
HEALTH_URL = "https://zero-vision--metermind-gauge-reader-metermindendpoint-health.modal.run"

# Test images from validation set
TEST_CASES = [
    {"image": "bimetal_thermo_196.png", "ground_truth": 53, "type": "bimetal_thermo"},
    {"image": "standard_pressure_194.png", "ground_truth": 23, "type": "standard_pressure"},
    {"image": "glycerin_filled_166.png", "ground_truth": 5, "type": "glycerin_filled"},
    {"image": "standard_pressure_067.png", "ground_truth": 64, "type": "standard_pressure"},
    {"image": "bimetal_thermo_128.png", "ground_truth": 126, "type": "bimetal_thermo"},
]

DATA_DIR = Path("/workspace/SpeedoMeter/MeterMind/data/synthetic/images")


def test_health():
    """Test health endpoint."""
    print("Testing health endpoint...")
    start = time.time()
    try:
        resp = requests.get(HEALTH_URL, timeout=120)
        elapsed = time.time() - start
        print(f"  Response ({elapsed:.2f}s): {resp.json()}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_prediction(image_name: str, ground_truth: int, gauge_type: str):
    """Test prediction for a single image."""
    image_path = DATA_DIR / image_name

    if not image_path.exists():
        print(f"  Image not found: {image_path}")
        return None

    # Read and encode image
    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")

    # Make request
    start = time.time()
    try:
        resp = requests.post(
            ENDPOINT_URL,
            json={"image_base64": image_base64},
            headers={"Content-Type": "application/json"},
            timeout=300,  # 5 min timeout for cold start
        )
        elapsed = time.time() - start

        result = resp.json()
        predicted = result.get("reading")
        error = abs(predicted - ground_truth) if predicted is not None else None

        status = "✓" if error is not None and error <= 1 else "✗" if error is not None else "?"

        print(f"  {status} {gauge_type}: GT={ground_truth}, Pred={predicted}, Error={error}, Time={elapsed:.2f}s")

        return {
            "image": image_name,
            "gauge_type": gauge_type,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "error": error,
            "time": elapsed,
            "raw_response": result.get("raw_response"),
        }
    except Exception as e:
        elapsed = time.time() - start
        print(f"  ✗ Error after {elapsed:.2f}s: {e}")
        return None


def main():
    print("=" * 60)
    print("MeterMind Endpoint Test")
    print("=" * 60)
    print(f"Endpoint: {ENDPOINT_URL}")
    print()

    # Test health first
    if not test_health():
        print("\nHealth check failed. Endpoint may be starting up...")

    print()
    print("Testing predictions (first request may take 1-2 min for cold start)...")
    print("-" * 60)

    results = []
    total_time = 0

    for i, case in enumerate(TEST_CASES):
        print(f"\n[{i+1}/{len(TEST_CASES)}] {case['image']}")
        result = test_prediction(case["image"], case["ground_truth"], case["type"])
        if result:
            results.append(result)
            total_time += result["time"]

    # Summary
    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    if results:
        errors = [r["error"] for r in results if r["error"] is not None]
        times = [r["time"] for r in results]

        within_1 = sum(1 for e in errors if e <= 1)
        avg_error = sum(errors) / len(errors) if errors else 0
        avg_time = sum(times) / len(times) if times else 0

        print(f"Total requests: {len(results)}")
        print(f"Within ±1: {within_1}/{len(errors)} ({100*within_1/len(errors):.0f}%)")
        print(f"Average error: {avg_error:.2f}")
        print(f"Average response time: {avg_time:.2f}s")
        print(f"Total time: {total_time:.2f}s")
    else:
        print("No successful predictions")


if __name__ == "__main__":
    main()
