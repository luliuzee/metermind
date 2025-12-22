#!/usr/bin/env python
"""
Synthetic Gauge Evaluation Script
Evaluates vision model accuracy on synthetic gauge images.
Focuses on numerical reading accuracy with MSE/MAE metrics.

Usage:
    conda activate paddle_ocr
    python eval_synthetic.py --limit 10   # test run
    python eval_synthetic.py              # full run
"""

import json
import base64
import re
import time
import math
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass, asdict
from tqdm import tqdm
from openai import OpenAI

# ============== Configuration ==============
import os

# API Configuration - set via environment variables
API_KEY = os.environ.get("NOVITA_API_KEY", "")
BASE_URL = os.environ.get("NOVITA_BASE_URL", "https://api.novita.ai/openai")
DEFAULT_MODEL = "baidu/ernie-4.5-vl-28b-a3b"

# Data paths - relative to project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_DIR = PROJECT_ROOT / "results" / "baseline"

MAX_TOKENS = 200
TEMPERATURE = 0.1
REQUEST_DELAY = 2.5
MAX_RETRIES = 5
RETRY_DELAY = 5.0


# ============== Data Classes ==============
@dataclass
class EvalResult:
    """Result for a single image evaluation"""
    filename: str
    gauge_type: str
    ground_truth: int
    predicted_value: Optional[float]
    raw_response: str
    parse_success: bool
    absolute_error: Optional[float]
    squared_error: Optional[float]
    error: Optional[str] = None


# ============== API Client ==============
def create_client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key=API_KEY)


def encode_image_base64(image_path: Path) -> str:
    """Encode image to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_prompt() -> str:
    """Build generic prompt for gauge reading."""
    return """Look at this gauge/meter image. What numerical value is the needle pointing to?

Reply with ONLY a single number. No units, no text, just the number.

Example responses: 75 or 120 or 45.5"""


def call_api(client: OpenAI, image_path: Path, model: str) -> str:
    """Call the vision API with image and prompt, with retry logic."""
    image_b64 = encode_image_base64(image_path)

    ext = image_path.suffix.lower()
    media_type = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"

    prompt = build_prompt()

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise measurement reading assistant. Analyze gauge images and extract the numerical reading shown."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{image_b64}"
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                stream=False
            )
            return response.choices[0].message.content

        except Exception as e:
            last_error = e
            error_str = str(e).lower()
            if "429" in str(e) or "rate" in error_str or "400" in str(e):
                wait_time = RETRY_DELAY * (2 ** attempt)
                time.sleep(wait_time)
            else:
                raise

    raise last_error


def parse_response(raw_response: str) -> Optional[float]:
    """Parse the model's response to extract numerical value."""

    # Clean response
    text = raw_response.strip()

    # Method 1: Direct number (expected case)
    try:
        return float(text)
    except ValueError:
        pass

    # Method 2: Number with possible text around it
    # Look for the first clean number (integer or decimal)
    number_patterns = [
        r'^(\d+\.?\d*)$',           # Just a number
        r'^(\d+\.?\d*)\s',          # Number at start
        r'\s(\d+\.?\d*)$',          # Number at end
        r'(\d+\.?\d*)',             # Any number
    ]

    for pattern in number_patterns:
        match = re.search(pattern, text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue

    # Method 3: JSON format (fallback)
    try:
        json_match = re.search(r'\{[^{}]*\}', text)
        if json_match:
            data = json.loads(json_match.group())
            if "value" in data:
                return float(data["value"])
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    return None


def evaluate_sample(client: OpenAI, annotation: dict, images_dir: Path, model: str) -> EvalResult:
    """Evaluate a single sample."""
    filename = annotation["filename"]
    image_path = images_dir / filename
    ground_truth = annotation["reading"]
    gauge_type = annotation["gauge_type"]

    try:
        raw_response = call_api(client, image_path, model)
        predicted = parse_response(raw_response)

        if predicted is not None:
            abs_error = abs(predicted - ground_truth)
            sq_error = (predicted - ground_truth) ** 2
            parse_success = True
        else:
            abs_error = None
            sq_error = None
            parse_success = False

        return EvalResult(
            filename=filename,
            gauge_type=gauge_type,
            ground_truth=ground_truth,
            predicted_value=predicted,
            raw_response=raw_response,
            parse_success=parse_success,
            absolute_error=abs_error,
            squared_error=sq_error,
        )

    except Exception as e:
        return EvalResult(
            filename=filename,
            gauge_type=gauge_type,
            ground_truth=ground_truth,
            predicted_value=None,
            raw_response="",
            parse_success=False,
            absolute_error=None,
            squared_error=None,
            error=str(e),
        )


def compute_metrics(results: List[EvalResult]) -> dict:
    """Compute comprehensive metrics."""
    total = len(results)
    if total == 0:
        return {}

    # Filter successful predictions
    valid_results = [r for r in results if r.parse_success and r.absolute_error is not None]
    valid_count = len(valid_results)

    if valid_count == 0:
        return {
            "total": total,
            "valid_predictions": 0,
            "parse_rate": 0,
            "errors": sum(1 for r in results if r.error),
        }

    # Calculate errors
    abs_errors = [r.absolute_error for r in valid_results]
    sq_errors = [r.squared_error for r in valid_results]

    mse = sum(sq_errors) / valid_count
    mae = sum(abs_errors) / valid_count
    rmse = math.sqrt(mse)

    # Accuracy at different tolerances
    exact_match = sum(1 for e in abs_errors if e == 0) / valid_count
    within_1 = sum(1 for e in abs_errors if e <= 1) / valid_count
    within_2 = sum(1 for e in abs_errors if e <= 2) / valid_count
    within_5 = sum(1 for e in abs_errors if e <= 5) / valid_count
    within_10 = sum(1 for e in abs_errors if e <= 10) / valid_count

    # For percentage-based tolerance, we need scale info
    # Using 5% of typical scale range (100 for PSI, 250 for temp)
    within_5_pct = sum(1 for r in valid_results
                       if r.absolute_error <= 0.05 * r.ground_truth or r.absolute_error <= 5) / valid_count

    summary = {
        "total": total,
        "valid_predictions": valid_count,
        "parse_rate": valid_count / total,
        "errors": sum(1 for r in results if r.error),

        # Error metrics
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "max_error": round(max(abs_errors), 4),
        "min_error": round(min(abs_errors), 4),

        # Accuracy metrics
        "exact_match": round(exact_match, 4),
        "within_1": round(within_1, 4),
        "within_2": round(within_2, 4),
        "within_5": round(within_5, 4),
        "within_10": round(within_10, 4),
        "within_5_pct": round(within_5_pct, 4),
    }

    # Breakdown by gauge type
    gauge_types = set(r.gauge_type for r in results)
    summary["by_gauge_type"] = {}

    for gt in gauge_types:
        gt_results = [r for r in valid_results if r.gauge_type == gt]
        gt_total = sum(1 for r in results if r.gauge_type == gt)

        if len(gt_results) > 0:
            gt_abs = [r.absolute_error for r in gt_results]
            gt_sq = [r.squared_error for r in gt_results]

            summary["by_gauge_type"][gt] = {
                "total": gt_total,
                "valid": len(gt_results),
                "mse": round(sum(gt_sq) / len(gt_results), 4),
                "mae": round(sum(gt_abs) / len(gt_results), 4),
                "rmse": round(math.sqrt(sum(gt_sq) / len(gt_results)), 4),
                "within_5": round(sum(1 for e in gt_abs if e <= 5) / len(gt_results), 4),
                "within_10": round(sum(1 for e in gt_abs if e <= 10) / len(gt_results), 4),
            }

    return summary


def print_summary(summary: dict):
    """Print formatted summary."""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"\nTotal samples: {summary['total']}")
    print(f"Valid predictions: {summary['valid_predictions']} ({summary['parse_rate']:.1%})")
    print(f"API errors: {summary['errors']}")

    print(f"\n{'ERROR METRICS'}")
    print("-" * 40)
    print(f"  MSE:  {summary.get('mse', 'N/A')}")
    print(f"  MAE:  {summary.get('mae', 'N/A')}")
    print(f"  RMSE: {summary.get('rmse', 'N/A')}")

    print(f"\n{'ACCURACY METRICS'}")
    print("-" * 40)
    print(f"  Exact Match:  {summary.get('exact_match', 0):.1%}")
    print(f"  Within ±1:    {summary.get('within_1', 0):.1%}")
    print(f"  Within ±2:    {summary.get('within_2', 0):.1%}")
    print(f"  Within ±5:    {summary.get('within_5', 0):.1%}")
    print(f"  Within ±10:   {summary.get('within_10', 0):.1%}")

    print(f"\n{'BY GAUGE TYPE'}")
    print("-" * 40)
    for gt, metrics in summary.get("by_gauge_type", {}).items():
        print(f"\n  {gt}:")
        print(f"    Samples: {metrics['valid']}/{metrics['total']}")
        print(f"    MAE: {metrics['mae']:.2f}, RMSE: {metrics['rmse']:.2f}")
        print(f"    Within ±5: {metrics['within_5']:.1%}, Within ±10: {metrics['within_10']:.1%}")


def main(
    limit: Optional[int] = None,
    model: str = DEFAULT_MODEL,
    resume_from: Optional[str] = None,
    stratified: bool = True,
):
    """Run the evaluation."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Model: {model}")
    print(f"Data: {DATA_DIR}")

    # Load annotations
    annotations_file = DATA_DIR / "annotations.json"
    with open(annotations_file) as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} samples")

    if limit:
        if stratified:
            # Stratified sampling: equal samples from each gauge type
            from collections import defaultdict
            import random
            random.seed(42)

            by_type = defaultdict(list)
            for a in annotations:
                by_type[a["gauge_type"]].append(a)

            per_type = limit // len(by_type)
            sampled = []
            for gt, items in by_type.items():
                random.shuffle(items)
                sampled.extend(items[:per_type])

            annotations = sampled
            print(f"Stratified sampling: {per_type} per type, {len(annotations)} total")
        else:
            annotations = annotations[:limit]
            print(f"Limited to {limit} samples")

    # Resume support
    completed_filenames = set()
    results = []
    results_file = OUTPUT_DIR / "results.json"

    if resume_from and Path(resume_from).exists():
        with open(resume_from) as f:
            existing = json.load(f)
            results = [EvalResult(**r) for r in existing]
            completed_filenames = {r.filename for r in results}
            print(f"Resuming from {len(completed_filenames)} completed samples")

    # Filter out completed
    annotations = [a for a in annotations if a["filename"] not in completed_filenames]
    print(f"Remaining samples: {len(annotations)}")

    if not annotations:
        print("All samples already processed!")
        summary = compute_metrics(results)
        print_summary(summary)
        return

    # Create client
    client = create_client()
    images_dir = DATA_DIR / "images"

    # Process samples
    pbar = tqdm(annotations, desc="Evaluating", unit="sample")
    for i, annotation in enumerate(pbar):
        pbar.set_postfix_str(annotation['filename'][:25])

        result = evaluate_sample(client, annotation, images_dir, model)
        results.append(result)

        # Update progress
        valid = sum(1 for r in results if r.parse_success)
        if valid > 0:
            current_mae = sum(r.absolute_error for r in results if r.absolute_error) / valid
            pbar.set_description(f"Eval (MAE: {current_mae:.1f})")

        # Save intermediate results every 10 samples
        if (i + 1) % 10 == 0:
            with open(results_file, "w") as f:
                json.dump([asdict(r) for r in results], f, indent=2)

        time.sleep(REQUEST_DELAY)

    # Save final results
    with open(results_file, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    # Compute and save summary
    summary = compute_metrics(results)
    summary_file = OUTPUT_DIR / "summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print_summary(summary)
    print(f"\nResults saved to: {results_file}")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate vision model on synthetic gauges")
    parser.add_argument("--limit", type=int, help="Limit number of samples")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Model to use")
    parser.add_argument("--resume", type=str, help="Resume from existing results file")

    args = parser.parse_args()

    main(limit=args.limit, model=args.model, resume_from=args.resume)
