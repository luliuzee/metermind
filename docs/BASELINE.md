# Baseline Evaluation on Synthetic Gauge Data

## Overview

- **Model**: `baidu/ernie-4.5-vl-28b-a3b` (via Novita AI)
- **Dataset**: 600 synthetic gauge images (200 per type)
- **Validation Set**: 30 samples (5%, stratified by gauge type)
- **Date**: 2024-12-21

## Dataset Description

| Gauge Type | Count | Scale Range | Unit |
|------------|-------|-------------|------|
| Standard Pressure | 200 | 0-100 | PSI |
| Glycerin-Filled | 200 | 0-100 | PSI |
| Bimetal Thermometer | 200 | 0-250 | °F |

### Data Augmentations Applied
- 3D perspective transforms (54% of images)
- Industrial/outdoor backgrounds (metal panels, concrete, machinery, etc.)
- Lighting variations (studio, harsh sun, low-light, industrial)
- Damage effects (scratches, dust, rust) - 69% with some damage

## Results

### Error Metrics

| Metric | Value |
|--------|-------|
| MSE | 26.81 |
| MAE | 2.82 |
| RMSE | 5.18 |
| Max Error | 24.0 |
| Min Error | 0.0 |

### Accuracy by Tolerance

| Tolerance | Accuracy |
|-----------|----------|
| Exact Match | 16.7% |
| Within ±1 | 46.7% |
| Within ±2 | 56.7% |
| Within ±5 | 90.0% |
| Within ±10 | 96.7% |

### Accuracy by Gauge Type

| Gauge Type | Exact | Within ±1 | Within ±2 | Within ±5 |
|------------|-------|-----------|-----------|-----------|
| glycerin_filled | 40.0% | 60.0% | 80.0% | 100.0% |
| standard_pressure | 10.0% | 60.0% | 70.0% | 100.0% |
| bimetal_thermo | 0.0% | 20.0% | 20.0% | 70.0% |
| **OVERALL** | **16.7%** | **46.7%** | **56.7%** | **90.0%** |

### Error Metrics by Gauge Type

| Gauge Type | MAE | RMSE | Within ±5 | Within ±10 |
|------------|-----|------|-----------|------------|
| glycerin_filled | 1.20 | 1.67 | 100% | 100% |
| standard_pressure | 1.60 | 1.90 | 100% | 100% |
| bimetal_thermo | 5.65 | 8.60 | 70% | 90% |

## Analysis

### Key Observations

1. **Pressure gauges (0-100 PSI)** - Model performs well with MAE ~1.5
2. **Glycerin-filled** - Best exact match (40%), likely due to cleaner dial appearance
3. **Bimetal thermometer** - Higher error due to:
   - Larger scale range (0-250 vs 0-100)
   - Temperature gauges may be less common in training data

### Parse Rate
- 100% successful parsing with simplified prompt
- Prompt: "Look at this gauge/meter image. What numerical value is the needle pointing to? Reply with ONLY a single number."

## Files

```
/workspace/SpeedoMeter/
├── data/synthetic/
│   ├── images/              # 600 PNG images (512x512)
│   └── annotations.json     # Ground truth labels
├── results/synthetic/
│   ├── results.json         # Per-image predictions
│   └── summary.json         # Aggregate metrics
└── eval_synthetic.py        # Evaluation script
```

## Reproduction

```bash
# Generate synthetic data
conda activate paddle_ocr
python synthetic_gen/generate_v2.py --per-type 200

# Run evaluation
python eval_synthetic.py --limit 30  # 5% stratified validation
python eval_synthetic.py              # Full evaluation
```
