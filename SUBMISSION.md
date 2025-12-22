# MeterMind - ERNIE AI Developer Challenge Submission

**Fine-tuning ERNIE-4.5-VL for Precise Analog Gauge Reading**

## Inspiration

The global predictive maintenance market is valued at **$13.6 billion in 2025** and projected to reach **$70+ billion by 2032**. A critical bottleneck in industrial automation is **analog gauge reading** — millions of pressure gauges, thermometers, and ammeters in factories, power plants, and refineries still require manual inspection. Human operators walk miles daily to read gauges, introducing errors, safety risks, and costly delays.

We asked: *Can we fine-tune a vision-language model to read analog gauges automatically?*

## What it does

MeterMind is a complete pipeline for training AI models to accurately read analog gauges from images:

- **Reads analog gauges** with 86.7% accuracy within ±1 unit
- **Sub-second inference** (~0.85s) for real-time industrial monitoring
- **Handles real-world conditions**: perspective distortion, poor lighting, damaged gauges
- **Production-ready API** with authentication, deployed on Modal

### Key Results

| Metric | Baseline | Fine-tuned | Improvement |
|--------|----------|------------|-------------|
| MAE | 2.82 | **0.60** | 79% better |
| Exact Match | 16.7% | **53.3%** | +36.6% |
| Within ±1 | 46.7% | **86.7%** | +40.0% |
| Within ±2 | 56.7% | **100.0%** | +43.3% |

## How we built it

### 1. Synthetic Data Generation
Real industrial gauge images are scarce and unlabeled. We built a **procedural data generator** creating 600 photorealistic gauge images with:
- 3D perspective transforms (54% of images)
- Industrial backgrounds (metal, concrete, machinery)
- Damage effects (scratches, dust, rust)
- HDRI-style lighting variations

### 2. Fine-tuning with Unsloth
- **Base Model**: ERNIE-4.5-VL-28B-A3B via Unsloth
- **Method**: LoRA fine-tuning (rank=8, alpha=16)
- **Hardware**: NVIDIA B200 GPU (192GB VRAM) on Modal
- **Training**: 1 epoch, 285 steps, ~45 minutes

### 3. Production Deployment
- **Initial**: Unsloth-based deployment → 110s per inference
- **Optimized**: vLLM with merged weights → **0.85s per inference**
- **100x speedup** through vLLM optimization

## Challenges we ran into

### GPU Requirements
ERNIE-4.5-VL-28B is massive. Training required NVIDIA B200 GPUs with 192GB VRAM — we had to use Modal's cloud infrastructure and reduce image resolution to 512×512 to fit memory.

### Inference Speed
Our initial deployment took **110 seconds per prediction** — completely unusable. We spent significant effort:
- Migrating to vLLM (required nightly builds for ERNIE support)
- Merging LoRA weights with base model
- Pushing processor configs for vLLM's image processor
- Debugging prompt formats for vision models

### Data Scarcity
No labeled datasets exist for industrial gauge reading. We had to build our own synthetic data pipeline from scratch, carefully balancing realism with training effectiveness.

## Accomplishments we're proud of

- **100x inference speedup**: From 110s to 0.85s
- **79% MAE improvement**: From 2.82 to 0.60
- **Complete pipeline**: Data generation → Training → Deployment
- **Production-ready**: Authenticated API, sub-second latency
- **Open-source**: Model weights and code available

## What we learned

- **vLLM is powerful but bleeding-edge** — ERNIE support required nightly builds
- **Synthetic data works** — 600 procedural images achieved strong results
- **Inference optimization matters** — a 110s API is useless regardless of accuracy
- **Vision-language models are versatile** — fine-tuning unlocks industrial applications

## What's next for MeterMind

- **Multi-gauge support**: Expand to more gauge types (digital displays, LCD readouts)
- **Edge deployment**: Optimize for on-device inference (mobile, embedded)
- **Video processing**: Real-time gauge monitoring from camera feeds
- **Integration**: Connect with industrial IoT platforms and SCADA systems

## Built With

- **Model**: ERNIE-4.5-VL-28B-A3B (Baidu)
- **Fine-tuning**: Unsloth, LoRA, PEFT
- **Inference**: vLLM (nightly)
- **Infrastructure**: Modal (B200/H100 GPUs)
- **Languages**: Python, PyTorch

## Links

- **Model Weights (LoRA)**: [huggingface.co/luliuzee/metermind-ernie-gauge-lora](https://huggingface.co/luliuzee/metermind-ernie-gauge-lora)
- **Model Weights (Merged)**: [huggingface.co/luliuzee/metermind-ernie-merged](https://huggingface.co/luliuzee/metermind-ernie-merged)
- **Code Repository**: [GitHub - MeterMind](https://github.com/yourusername/MeterMind)
- **Demo Video**: [YouTube - MeterMind Demo](https://youtube.com/watch?v=YOUR_VIDEO_ID)

## Team

Built for the ERNIE AI Developer Challenge 2025.

---

## API Usage

```python
import requests
import base64

with open("gauge.png", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

response = requests.post(
    "https://zero-vision--metermind-vllm-gaugereadervllm-predict.modal.run",
    json={"image": image_b64, "api_key": "your-api-key"}
)
print(response.json())  # {"reading": 70.0, "raw": "70"}
```

## Performance Summary

| Deployment | Latency | Use Case |
|------------|---------|----------|
| `deploy_simple.py` (Unsloth) | ~110s | Development/Testing |
| `deploy_vllm.py` (vLLM) | **~0.85s** | Production |
