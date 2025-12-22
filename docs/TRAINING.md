# MeterMind Training Guide

This guide covers how to fine-tune ERNIE-4.5-VL on synthetic gauge data using Modal cloud GPUs.

## Prerequisites

1. **Modal Account**: Sign up at [modal.com](https://modal.com)
2. **Modal CLI**: Install and authenticate
   ```bash
   pip install modal
   modal token new
   ```
3. **Python 3.11+** with dependencies installed

## Training Pipeline Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Generate Data  │ -> │  Upload to Modal │ -> │  Train Model    │
│  (600 images)   │    │  (Volume)        │    │  (B200 GPU)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                      │
                                                      v
                                              ┌─────────────────┐
                                              │  Evaluate       │
                                              │  (30 val imgs)  │
                                              └─────────────────┘
```

## Step 1: Generate Synthetic Data

```bash
# Generate 600 images (200 per gauge type)
python src/generation/generate.py --output data/synthetic --per-type 200

# Prepare train/val splits (95/5)
python src/training/prepare_data.py --val-ratio 0.05
```

This creates:
- `data/synthetic/images/` - 600 PNG images (512x512)
- `data/synthetic/annotations.json` - Raw annotations with metadata
- `data/synthetic/train.json` - 570 training samples
- `data/synthetic/val.json` - 30 validation samples

## Step 2: Upload to Modal Volume

```bash
modal run src/training/modal_finetune.py --upload
```

Verify upload:
```bash
modal volume ls synthetic-gauge-data /synthetic
```

## Step 3: Run Training

### Quick Test (50 steps, ~10 min)
```bash
modal run src/training/modal_finetune.py --max-steps 50 --name test_run
```

### 1 Epoch (285 steps, ~45 min)
```bash
modal run src/training/modal_finetune.py --max-steps 285 --name epoch1
```

### 3 Epochs (855 steps, ~2 hours)
```bash
modal run src/training/modal_finetune.py --max-steps 855 --name epoch3
```

### Custom Configuration
```bash
modal run src/training/modal_finetune.py \
    --name custom_exp \
    --max-steps 500 \
    --lr 1e-4 \
    --r 16 \
    --alpha 32 \
    --warmup-steps 20
```

## Step 4: Evaluate

Evaluation runs automatically after training. To re-evaluate:

```bash
modal run src/training/modal_finetune.py --eval-only experiment_name
```

## Hyperparameters

### LoRA Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--r` | 8 | LoRA rank (higher = more capacity, more memory) |
| `--alpha` | 16 | LoRA alpha (scaling factor) |
| `--dropout` | 0 | LoRA dropout |

### Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--lr` | 2e-4 | Learning rate |
| `--max-steps` | 855 | Training steps (285 = 1 epoch) |
| `--batch-size` | 1 | Per-device batch size |
| `--grad-accum` | 2 | Gradient accumulation steps |
| `--warmup-steps` | 10 | LR warmup steps |
| `--weight-decay` | 0.001 | Weight decay |
| `--lr-scheduler` | linear | LR scheduler type |
| `--max-seq-length` | 1024 | Maximum sequence length |

## Experiment Management

### List All Experiments
```bash
modal run src/training/modal_finetune.py --list-exp
```

Output:
```
====================================================================================================
SYNTHETIC GAUGE EXPERIMENTS
====================================================================================================
ID                                                 LR         Steps    R     MAE      Within±5
----------------------------------------------------------------------------------------------------
test_50steps_v2                                    0.0002     50       8     1.50     93.3%
synthetic_1epoch                                   0.0002     285      8     0.60     100.0%
synthetic_3epoch                                   0.0002     855      8     TBD      TBD
====================================================================================================
```

### Download Results
Results are stored in the Modal volume at `/data/experiments/<experiment_id>/`:
- `config.json` - Training configuration
- `train_log.json` - Training metrics
- `lora_model/` - Fine-tuned LoRA weights
- `eval.json` - Evaluation results

## Monitoring

### Modal Dashboard
Each training run provides a dashboard link:
```
https://modal.com/apps/your-username/main/ap-XXXXXX
```

### Training Logs
Logs show:
- Loss at each step
- Learning rate schedule
- GPU memory usage
- Training speed (samples/sec)

Example:
```
{'loss': 0.6, 'grad_norm': 1.2, 'learning_rate': 0.0002, 'epoch': 0.5}
```

## Troubleshooting

### Out of Memory
- Reduce `--batch-size` to 1
- Reduce `--max-seq-length` to 512
- Use 4-bit quantization (modify script)

### Slow Training
- Ensure using B200 GPU (178GB memory)
- Check Modal dashboard for queue times

### Poor Results
- Increase training steps
- Try higher LoRA rank (`--r 16`)
- Check data quality in validation set

## Cost Estimation

| Configuration | Time | Estimated Cost* |
|---------------|------|-----------------|
| 50 steps | ~10 min | ~$1 |
| 285 steps (1 epoch) | ~45 min | ~$4 |
| 855 steps (3 epochs) | ~2.5 hours | ~$12 |

*Based on Modal B200 GPU pricing. Actual costs may vary.
