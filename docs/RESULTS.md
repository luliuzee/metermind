# MeterMind Experiment Results

This document summarizes all training experiments and their results.

## Overview

| Experiment | Steps | Epochs | Training Time | MAE | Within ±5 |
|------------|-------|--------|---------------|-----|-----------|
| Baseline (no fine-tuning) | - | - | - | 2.82 | 90.0% |
| test_50steps_v2 | 50 | 0.18 | 15 min | 1.50 | 93.3% |
| **synthetic_1epoch** | **285** | **1** | **~45 min** | **0.60** | **100.0%** |
| synthetic_3epoch | 855 | 3 | ~2.5 hrs | TBD | TBD |

## Detailed Results

### Baseline (No Fine-tuning)

**Model**: ERNIE-4.5-VL-28B-A3B via Novita AI API

| Metric | Value |
|--------|-------|
| MSE | 26.81 |
| MAE | 2.82 |
| RMSE | 5.18 |
| Max Error | 24.0 |
| Exact Match | 16.7% |
| Within ±1 | 46.7% |
| Within ±2 | 56.7% |
| Within ±5 | 90.0% |
| Within ±10 | 96.7% |

**By Gauge Type**:

| Gauge Type | MAE | RMSE | Within ±5 |
|------------|-----|------|-----------|
| glycerin_filled | 1.20 | 1.67 | 100% |
| standard_pressure | 1.60 | 1.90 | 100% |
| bimetal_thermo | 5.65 | 8.60 | 70% |

---

### test_50steps_v2

**Configuration**:
- Steps: 50 (~0.18 epochs)
- Learning Rate: 2e-4
- LoRA Rank: 8
- Training Time: 15 minutes

| Metric | Value | vs Baseline |
|--------|-------|-------------|
| MSE | 6.23 | -77% |
| MAE | 1.50 | -47% |
| RMSE | 2.50 | -52% |
| Exact Match | 40.0% | +23.3% |
| Within ±1 | 66.7% | +20.0% |
| Within ±2 | 73.3% | +16.6% |
| Within ±5 | 93.3% | +3.3% |
| Within ±10 | 100.0% | +3.3% |

**By Gauge Type**:

| Gauge Type | MAE | Within ±5 |
|------------|-----|-----------|
| glycerin_filled | 1.10 | 100% |
| standard_pressure | 1.00 | 100% |
| bimetal_thermo | 2.40 | 80% |

---

### synthetic_1epoch (Best)

**Configuration**:
- Steps: 285 (1 epoch)
- Learning Rate: 2e-4
- LoRA Rank: 8
- Training Time: ~45 minutes

| Metric | Value | vs Baseline |
|--------|-------|-------------|
| MSE | 0.87 | -97% |
| **MAE** | **0.60** | **-79%** |
| RMSE | 0.93 | -82% |
| Exact Match | 53.3% | +36.6% |
| Within ±1 | 86.7% | +40.0% |
| **Within ±2** | **100.0%** | **+43.3%** |
| **Within ±5** | **100.0%** | **+10.0%** |
| Within ±10 | 100.0% | +3.3% |

**By Gauge Type**:

| Gauge Type | MAE | Within ±5 |
|------------|-----|-----------|
| glycerin_filled | 0.30 | 100% |
| standard_pressure | 0.50 | 100% |
| bimetal_thermo | 1.00 | 100% |

---

### synthetic_3epoch

**Configuration**:
- Steps: 855 (3 epochs)
- Learning Rate: 2e-4
- LoRA Rank: 8
- Training Time: ~2.5 hours

**Status**: In Progress

Results will be updated when training completes.

---

## Training Progression

### Loss Curve (50-step test)

```
Step 1:  loss=17.32 (initial)
Step 10: loss=5.56  (warmup complete)
Step 20: loss=1.63
Step 30: loss=1.07
Step 40: loss=0.84
Step 50: loss=0.73  (final)
```

### Key Observations

1. **Rapid Learning**: Loss drops from 17 to <1 within 50 steps
2. **Bimetal Thermometer**: Biggest improvement (MAE: 5.65 → 1.00)
3. **100% Within ±2**: After 1 epoch, all predictions within 2 units
4. **Diminishing Returns**: 1 epoch achieves excellent results; 3 epochs may offer marginal gains

## Comparison Chart

```
MAE by Training Steps
────────────────────────────────────────────
Baseline   ████████████████████████████ 2.82
50 steps   ███████████████ 1.50
285 steps  ██████ 0.60
────────────────────────────────────────────

Within ±5 Accuracy
────────────────────────────────────────────
Baseline   ████████████████████████████████████ 90%
50 steps   █████████████████████████████████████ 93%
285 steps  ████████████████████████████████████████ 100%
────────────────────────────────────────────
```

## Recommendations

1. **For Production**: Use 1-epoch model (synthetic_1epoch)
   - Best balance of accuracy and training cost
   - 100% within ±2 accuracy

2. **For Quick Testing**: 50-step training
   - Good for validating pipeline
   - Still provides 47% MAE improvement

3. **For Maximum Accuracy**: Wait for 3-epoch results
   - May provide marginal improvements
   - Watch for overfitting

## Model Artifacts

All experiments save:
- `config.json` - Training configuration
- `train_log.json` - Training metrics
- `lora_model/` - LoRA adapter weights
- `eval.json` - Detailed evaluation results

Access via Modal volume:
```bash
modal volume ls synthetic-gauge-data /experiments
```
