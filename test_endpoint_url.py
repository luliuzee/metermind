#!/usr/bin/env python3
"""Test the deployed MeterMind endpoint with public gauge images."""

import json
import time
import requests

# Endpoint URLs
ENDPOINT_URL = "https://zero-vision--metermind-gauge-reader-metermindendpoint-predict.modal.run"
HEALTH_URL = "https://zero-vision--metermind-gauge-reader-metermindendpoint-health.modal.run"

# Public gauge images for testing
TEST_IMAGES = [
    "https://images.unsplash.com/photo-1611532736597-de2d4265fba3?w=400",  # pressure gauge
    "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8d/Manometer.jpg/220px-Manometer.jpg",  # manometer
]

def test_health():
    """Test health endpoint."""
    print("Testing health endpoint (may take 1-2 min for cold start)...")
    start = time.time()
    try:
        resp = requests.get(HEALTH_URL, timeout=300)
        elapsed = time.time() - start
        print(f"  Health check: {resp.json()} ({elapsed:.2f}s)")
        return True
    except Exception as e:
        print(f"  Error after {time.time()-start:.2f}s: {e}")
        return False


def test_prediction(image_url: str):
    """Test prediction for a single image URL."""
    print(f"\nTesting: {image_url[:60]}...")
    
    start = time.time()
    try:
        resp = requests.post(
            ENDPOINT_URL,
            json={"image_url": image_url},
            headers={"Content-Type": "application/json"},
            timeout=300,
        )
        elapsed = time.time() - start

        result = resp.json()
        print(f"  Response ({elapsed:.2f}s):")
        print(f"    Status: {result.get('status')}")
        print(f"    Reading: {result.get('reading')}")
        print(f"    Raw: {result.get('raw_response')}")
        
        if result.get('status') == 'error':
            print(f"    Error: {result.get('message')}")
        
        return result, elapsed
    except Exception as e:
        elapsed = time.time() - start
        print(f"  Error after {elapsed:.2f}s: {e}")
        return None, elapsed


def main():
    print("=" * 60)
    print("MeterMind Endpoint Test")
    print("=" * 60)
    print(f"Endpoint: {ENDPOINT_URL}")
    print()

    # Test health first (this will trigger cold start)
    test_health()

    # Test predictions
    print()
    print("Testing predictions...")
    
    for url in TEST_IMAGES:
        test_prediction(url)

    print()
    print("=" * 60)
    print("Test complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
