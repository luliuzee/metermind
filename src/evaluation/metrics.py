"""
MeterMind - Evaluation Metrics

Provides utilities for computing gauge reading accuracy metrics.
"""

import math
from typing import List, Dict, Optional
from collections import defaultdict


def compute_metrics(
    predictions: List[float],
    ground_truths: List[float],
    tolerances: List[int] = [0, 1, 2, 5, 10],
) -> Dict:
    """
    Compute comprehensive metrics for gauge reading predictions.

    Args:
        predictions: List of predicted values
        ground_truths: List of ground truth values
        tolerances: List of tolerance levels for accuracy calculation

    Returns:
        Dictionary with MSE, MAE, RMSE, and accuracy at different tolerances
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Predictions and ground truths must have same length")

    n = len(predictions)
    if n == 0:
        return {"error": "No samples to evaluate"}

    # Filter valid predictions
    valid_pairs = [
        (p, g) for p, g in zip(predictions, ground_truths)
        if p is not None and g is not None
    ]

    if len(valid_pairs) == 0:
        return {
            "total": n,
            "valid_predictions": 0,
            "parse_rate": 0,
        }

    predictions_valid = [p for p, g in valid_pairs]
    ground_truths_valid = [g for p, g in valid_pairs]
    valid_count = len(valid_pairs)

    # Compute errors
    abs_errors = [abs(p - g) for p, g in valid_pairs]
    sq_errors = [(p - g) ** 2 for p, g in valid_pairs]

    # Core metrics
    mse = sum(sq_errors) / valid_count
    mae = sum(abs_errors) / valid_count
    rmse = math.sqrt(mse)
    max_error = max(abs_errors)
    min_error = min(abs_errors)

    # Accuracy at different tolerances
    accuracy_metrics = {}
    for tol in tolerances:
        if tol == 0:
            key = "exact_match"
        else:
            key = f"within_{tol}"
        accuracy_metrics[key] = sum(1 for e in abs_errors if e <= tol) / valid_count

    return {
        "total": n,
        "valid_predictions": valid_count,
        "parse_rate": valid_count / n,

        # Error metrics
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "max_error": round(max_error, 4),
        "min_error": round(min_error, 4),

        # Accuracy metrics
        **{k: round(v, 4) for k, v in accuracy_metrics.items()},
    }


def compute_metrics_by_category(
    predictions: List[float],
    ground_truths: List[float],
    categories: List[str],
    tolerances: List[int] = [5, 10],
) -> Dict:
    """
    Compute metrics broken down by category (e.g., gauge type).

    Args:
        predictions: List of predicted values
        ground_truths: List of ground truth values
        categories: List of category labels for each sample
        tolerances: List of tolerance levels

    Returns:
        Dictionary with metrics for each category
    """
    # Group by category
    by_category = defaultdict(lambda: {"predictions": [], "ground_truths": []})

    for pred, gt, cat in zip(predictions, ground_truths, categories):
        by_category[cat]["predictions"].append(pred)
        by_category[cat]["ground_truths"].append(gt)

    # Compute metrics for each category
    results = {}
    for cat, data in by_category.items():
        valid_pairs = [
            (p, g) for p, g in zip(data["predictions"], data["ground_truths"])
            if p is not None and g is not None
        ]

        if len(valid_pairs) == 0:
            results[cat] = {"count": 0, "mae": None, "rmse": None}
            continue

        abs_errors = [abs(p - g) for p, g in valid_pairs]
        sq_errors = [(p - g) ** 2 for p, g in valid_pairs]

        mae = sum(abs_errors) / len(valid_pairs)
        mse = sum(sq_errors) / len(valid_pairs)
        rmse = math.sqrt(mse)

        cat_metrics = {
            "count": len(valid_pairs),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
        }

        for tol in tolerances:
            key = f"within_{tol}"
            cat_metrics[key] = round(
                sum(1 for e in abs_errors if e <= tol) / len(valid_pairs), 4
            )

        results[cat] = cat_metrics

    return results


def format_results_table(metrics: Dict, by_category: Optional[Dict] = None) -> str:
    """
    Format metrics as a readable table.

    Args:
        metrics: Overall metrics dictionary
        by_category: Optional per-category metrics

    Returns:
        Formatted string table
    """
    lines = []
    lines.append("=" * 60)
    lines.append("EVALUATION RESULTS")
    lines.append("=" * 60)

    lines.append(f"\nTotal samples: {metrics.get('total', 'N/A')}")
    lines.append(f"Valid predictions: {metrics.get('valid_predictions', 'N/A')}")
    lines.append(f"Parse rate: {metrics.get('parse_rate', 0):.1%}")

    lines.append("\nError Metrics:")
    lines.append("-" * 40)
    lines.append(f"  MSE:  {metrics.get('mse', 'N/A')}")
    lines.append(f"  MAE:  {metrics.get('mae', 'N/A')}")
    lines.append(f"  RMSE: {metrics.get('rmse', 'N/A')}")

    lines.append("\nAccuracy Metrics:")
    lines.append("-" * 40)
    for key in ["exact_match", "within_1", "within_2", "within_5", "within_10"]:
        if key in metrics:
            label = key.replace("_", " ").title()
            lines.append(f"  {label}: {metrics[key]:.1%}")

    if by_category:
        lines.append("\nBy Category:")
        lines.append("-" * 40)
        for cat, cat_metrics in by_category.items():
            lines.append(f"\n  {cat}:")
            lines.append(f"    Count: {cat_metrics.get('count', 'N/A')}")
            lines.append(f"    MAE: {cat_metrics.get('mae', 'N/A')}")
            lines.append(f"    RMSE: {cat_metrics.get('rmse', 'N/A')}")
            if "within_5" in cat_metrics:
                lines.append(f"    Within ±5: {cat_metrics['within_5']:.1%}")

    lines.append("\n" + "=" * 60)

    return "\n".join(lines)


if __name__ == "__main__":
    # Example usage
    predictions = [50.0, 75.0, 100.0, 25.0, 60.0]
    ground_truths = [51, 74, 98, 25, 62]
    categories = ["pressure", "pressure", "thermo", "thermo", "pressure"]

    metrics = compute_metrics(predictions, ground_truths)
    by_cat = compute_metrics_by_category(predictions, ground_truths, categories)

    print(format_results_table(metrics, by_cat))
