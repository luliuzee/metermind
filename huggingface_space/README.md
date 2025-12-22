---
title: MeterMind
emoji: 🔧
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
short_description: AI-Powered Industrial Gauge Reader
---

# MeterMind

**AI-Powered Industrial Gauge Reader**

Upload an image of an analog gauge (pressure, temperature, oil, vacuum) and get the reading instantly.

## How It Works

1. Upload a gauge image
2. Click "Read Gauge"
3. Get the numeric reading

## Model

Fine-tuned ERNIE-4.5-VL-28B on 570 synthetic gauge images.

| Metric | Accuracy |
|--------|----------|
| Within ±1 unit | 86.7% |
| Within ±2 units | 100% |

## Links

- [GitHub Repository](https://github.com/luliuzee/metermind)
- [Model on HuggingFace](https://huggingface.co/luliuzee/metermind-ernie-gauge-lora)
