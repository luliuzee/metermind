"""
Modal App for ERNIE-4.5-VL Fine-tuning on Synthetic Gauge Dataset

Fine-tunes ERNIE on synthetic gauge images for improved reading accuracy.
Simpler output format (just numbers) for easier parsing.

Usage:
    # Upload data (once)
    modal run synthetic_finetune_modal.py --upload

    # Test run (50 steps)
    modal run synthetic_finetune_modal.py --max-steps 50

    # Full training (3 epochs)
    modal run synthetic_finetune_modal.py --lr 2e-4 --max-steps 855 --r 8

    # List experiments
    modal run synthetic_finetune_modal.py --list-exp

    # Evaluate only
    modal run synthetic_finetune_modal.py --eval-only <exp_id>
"""

import modal
from datetime import datetime

# ============================================================
# Modal App Setup
# ============================================================
app = modal.App("ernie-synthetic-gauge-finetuning")

# Persistent volume for data and experiments
volume = modal.Volume.from_name("synthetic-gauge-data", create_if_missing=True)

# Container image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "transformers==4.56.2",
        "datasets==4.3.0",
        "accelerate",
        "peft",
        "trl==0.22.2",
        "bitsandbytes",
        "pillow",
        "tqdm",
        "einops",
        "xformers",
        "sentencepiece",
        "protobuf",
        "decord",
    )
    .pip_install("unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git")
    .pip_install("unsloth @ git+https://github.com/unslothai/unsloth.git")
)

VOLUME_PATH = "/data"
DATA_PATH = f"{VOLUME_PATH}/synthetic"
EXPERIMENTS_PATH = f"{VOLUME_PATH}/experiments"

MODEL_NAME = "unsloth/ERNIE-4.5-VL-28B-A3B-PT"


# ============================================================
# Upload Data Function (uses CLI)
# ============================================================
def upload_data_cli():
    """Upload synthetic gauge dataset using modal volume CLI commands."""
    import subprocess
    from pathlib import Path

    volume_name = "synthetic-gauge-data"
    local_base = Path("/workspace/SpeedoMeter/data/synthetic")

    print("Uploading synthetic gauge data to Modal volume...")

    # Upload JSON files
    for fname in ["train.json", "val.json", "annotations.json"]:
        src = local_base / fname
        if src.exists():
            cmd = ["modal", "volume", "put", volume_name, str(src), f"/synthetic/{fname}"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"  Uploaded {fname}")
            else:
                print(f"  Error uploading {fname}: {result.stderr}")

    # Upload images directory
    images_src = local_base / "images"
    if images_src.exists():
        print(f"  Uploading images directory ({len(list(images_src.glob('*.png')))} images)...")
        cmd = ["modal", "volume", "put", volume_name, str(images_src), "/synthetic/images"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  Uploaded images successfully")
        else:
            print(f"  Error uploading images: {result.stderr}")

    print("\nUpload complete!")
    print("Verify with: modal volume ls synthetic-gauge-data /synthetic")


# ============================================================
# Training Function
# ============================================================
@app.function(
    gpu="B200",
    volumes={VOLUME_PATH: volume},
    image=image,
    timeout=28800,  # 8 hours
    memory=65536,   # 64GB
)
def train(
    # LoRA parameters
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0,
    # Training parameters
    lr: float = 2e-4,
    max_steps: int = 855,  # 3 epochs (570 samples / 2 effective batch = 285 steps/epoch)
    batch_size: int = 1,
    grad_accum: int = 2,
    warmup_steps: int = 10,
    weight_decay: float = 0.001,
    lr_scheduler: str = "linear",
    optim: str = "adamw_8bit",
    max_seq_length: int = 1024,  # Shorter for simple numeric responses
    # Other
    seed: int = 3407,
    experiment_id: str = None,
):
    """Train ERNIE model with LoRA on synthetic gauge data."""
    import os
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import json
    import torch
    from PIL import Image
    from tqdm import tqdm
    from datetime import datetime

    # Generate experiment ID
    if experiment_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_id = f"synthetic_{timestamp}_lr{lr}_r{r}_steps{max_steps}"

    exp_dir = f"{EXPERIMENTS_PATH}/{experiment_id}"
    os.makedirs(exp_dir, exist_ok=True)

    # Save config
    config = {
        "experiment_id": experiment_id,
        "model": MODEL_NAME,
        "dataset": "synthetic_gauge",
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "lr": lr,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "lr_scheduler": lr_scheduler,
        "optim": optim,
        "max_seq_length": max_seq_length,
        "seed": seed,
    }

    with open(f"{exp_dir}/config.json", 'w') as f:
        json.dump(config, f, indent=2)

    print(f"Experiment: {experiment_id}")
    print(f"Config: {json.dumps(config, indent=2)}")

    # Import training libraries
    from unsloth import FastVisionModel
    from transformers import AutoModelForCausalLM, AutoProcessor
    from trl import SFTTrainer, SFTConfig
    import torch.nn as nn
    from dataclasses import dataclass, field
    from typing import Any, Dict, List

    # Load model
    print(f"\nLoading model: {MODEL_NAME}")
    model, tokenizer = FastVisionModel.from_pretrained(
        MODEL_NAME,
        auto_model=AutoModelForCausalLM,
        load_in_4bit=False,
        trust_remote_code=True,
        use_gradient_checkpointing=False,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
    processor.eval()
    model.add_image_preprocess(processor)

    # Setup LoRA
    print("Setting up LoRA...")
    model = FastVisionModel.get_peft_model(
        model,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        random_state=seed,
        use_rslora=False,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "fc1", "fc2",
        ]
    )

    # Load training data
    print("Loading training data...")
    with open(f"{DATA_PATH}/train.json") as f:
        train_data = json.load(f)

    print(f"Training samples: {len(train_data)}")

    # Convert to training format
    def convert_to_conversation(sample):
        img_path = f"{DATA_PATH}/{sample['image_path']}"
        image = Image.open(img_path).convert("RGB")

        question = sample["messages"][0]["content"][0]["text"]
        answer = sample["messages"][1]["content"][0]["text"]

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image", "image": image}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": answer}
                ],
                "reasoning_content": "\n"
            },
        ]
        return {"messages": conversation}

    print("Converting training data...")
    converted_dataset = []
    for sample in tqdm(train_data, desc="Converting"):
        try:
            converted_dataset.append(convert_to_conversation(sample))
        except Exception as e:
            print(f"Error converting {sample.get('question_id', 'unknown')}: {e}")
            continue

    print(f"Converted {len(converted_dataset)} samples")

    # Custom data collator for ERNIE
    @dataclass
    class ErnieVisionDataCollator:
        processor: Any
        tokenizer: Any
        ignore_index: int = -100
        max_seq_length: int = 1024

        _img_patch_id: int = field(init=False, default=-1)

        def __post_init__(self):
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = 0
            patch_token = "<|IMAGE_PLACEHOLDER|>"
            converted_id = self.tokenizer.convert_tokens_to_ids(patch_token)
            self._img_patch_id = converted_id if converted_id is not None else -1

        def _extract_visuals(self, msgs: List[Dict]) -> tuple:
            image_inputs = []
            for msg in msgs:
                content = msg.get("content", [])
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and "image" in part:
                            image_inputs.append(part["image"])
            return image_inputs, []

        def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            batch = {k: [] for k in ["input_ids", "labels", "token_type_ids", "position_ids", "images", "grid_thw", "image_type_ids"]}

            for example in features:
                msgs = example.get("messages", [])
                image_inputs, _ = self._extract_visuals(msgs)

                text = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )

                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=[],
                    return_tensors="pt"
                )

                input_ids = inputs['input_ids'][0]
                tt = inputs['token_type_ids'][0]
                pos = inputs['position_ids'][0]

                if input_ids[-1] != self.tokenizer.eos_token_id:
                    input_ids = torch.cat([input_ids, torch.tensor([self.tokenizer.eos_token_id])])
                    tt = torch.cat([tt, torch.tensor([0], dtype=tt.dtype)])
                    pos = torch.cat([pos, (pos[-1] + 1).unsqueeze(0)])

                labels = input_ids.clone()
                if self._img_patch_id != -1:
                    labels[labels == self._img_patch_id] = self.ignore_index

                batch["input_ids"].append(input_ids)
                batch["labels"].append(labels)
                batch["token_type_ids"].append(torch.cat([tt, torch.tensor([0])]))
                batch["position_ids"].append(pos)

                if inputs.get('images') is not None:
                    batch["images"].append(inputs['images'])
                if inputs.get('grid_thw') is not None:
                    batch["grid_thw"].append(inputs['grid_thw'])
                if inputs.get('image_type_ids') is not None:
                    batch["image_type_ids"].append(inputs['image_type_ids'])

            padded_input = torch.nn.utils.rnn.pad_sequence(batch["input_ids"], batch_first=True, padding_value=self.tokenizer.pad_token_id)
            padded_label = torch.nn.utils.rnn.pad_sequence(batch["labels"], batch_first=True, padding_value=self.ignore_index)
            padded_tt = torch.nn.utils.rnn.pad_sequence(batch["token_type_ids"], batch_first=True, padding_value=0)

            max_len = padded_input.shape[1]
            padded_pos = torch.zeros((len(batch["position_ids"]), max_len, 3), dtype=torch.long)
            for i, p in enumerate(batch["position_ids"]):
                l = min(p.shape[0], max_len)
                padded_pos[i, :l, :] = p[:l]

            if padded_input.shape[1] > self.max_seq_length:
                padded_input = padded_input[:, :self.max_seq_length]
                padded_label = padded_label[:, :self.max_seq_length]
                padded_pos = padded_pos[:, :self.max_seq_length, :]
                padded_tt = padded_tt[:, :self.max_seq_length + 1]

            final_batch = {
                "input_ids": padded_input,
                "labels": padded_label,
                "attention_mask": padded_input.ne(self.tokenizer.pad_token_id).long(),
                "token_type_ids": padded_tt,
                "position_ids": padded_pos,
            }

            if batch["images"]:
                final_batch["images"] = torch.cat(batch["images"], dim=0)
            if batch["grid_thw"]:
                final_batch["grid_thw"] = torch.cat(batch["grid_thw"], dim=0)
            if batch["image_type_ids"]:
                final_batch["image_type_ids"] = torch.cat(batch["image_type_ids"], dim=0)

            return final_batch

    # Custom trainer for ERNIE
    class ErnieSFTTrainer(SFTTrainer):
        _step_count = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import gc
            ErnieSFTTrainer._step_count += 1
            if ErnieSFTTrainer._step_count % 5 == 0:
                gc.collect()
                torch.cuda.empty_cache()

            outputs = model(**inputs)
            logits = outputs.logits
            labels = inputs.get("labels")

            loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss()
                shift_logits = shift_logits.view(-1, self.model.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                loss = loss_fct(shift_logits, shift_labels)

                if hasattr(outputs, "router_loss") and outputs.router_loss is not None:
                    loss += outputs.router_loss.to(loss.device)

            return (loss, outputs) if return_outputs else loss

    # Setup trainer
    FastVisionModel.for_training(model)

    custom_collator = ErnieVisionDataCollator(
        processor=processor,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )

    trainer = ErnieSFTTrainer(
        model=model,
        tokenizer=processor.tokenizer,
        data_collator=custom_collator,
        train_dataset=converted_dataset,
        args=SFTConfig(
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            learning_rate=lr,
            logging_steps=1,
            optim=optim,
            weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler,
            seed=seed,
            output_dir=exp_dir,
            report_to="none",
            gradient_checkpointing=False,
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=max_seq_length,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
        ),
    )

    # Train
    print("\nStarting training...")
    gpu_stats = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu_stats.name}, Memory: {gpu_stats.total_memory / 1024**3:.1f} GB")

    trainer_stats = trainer.train()

    # Save training log
    train_log = {
        "runtime_seconds": trainer_stats.metrics['train_runtime'],
        "runtime_minutes": trainer_stats.metrics['train_runtime'] / 60,
        "train_loss": trainer_stats.metrics.get('train_loss'),
        "samples_per_second": trainer_stats.metrics.get('train_samples_per_second'),
    }

    with open(f"{exp_dir}/train_log.json", 'w') as f:
        json.dump(train_log, f, indent=2)

    print(f"\nTraining completed in {train_log['runtime_minutes']:.2f} minutes")
    print(f"Final loss: {train_log['train_loss']:.4f}")

    # Save LoRA model
    model_path = f"{exp_dir}/lora_model"
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    print(f"LoRA model saved to {model_path}")

    volume.commit()

    return experiment_id


# ============================================================
# Evaluation Function
# ============================================================
@app.function(
    gpu="B200",
    volumes={VOLUME_PATH: volume},
    image=image,
    timeout=7200,
    memory=65536,
)
def evaluate(experiment_id: str):
    """Evaluate finetuned model on validation set with MSE/MAE metrics."""
    import os
    import json
    import re
    import math
    import torch
    from PIL import Image
    from tqdm import tqdm
    from collections import defaultdict

    exp_dir = f"{EXPERIMENTS_PATH}/{experiment_id}"
    model_path = f"{exp_dir}/lora_model"

    if not os.path.exists(model_path):
        raise ValueError(f"Model not found at {model_path}")

    print(f"Evaluating experiment: {experiment_id}")

    from unsloth import FastVisionModel
    from transformers import AutoModelForCausalLM, AutoProcessor

    # Load model + LoRA
    print(f"Loading model from {model_path}...")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_path,
        auto_model=AutoModelForCausalLM,
        load_in_4bit=False,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
    processor.eval()
    FastVisionModel.for_inference(model)

    if hasattr(model, 'add_image_preprocess'):
        model.add_image_preprocess(processor)
    elif hasattr(model, 'base_model') and hasattr(model.base_model, 'add_image_preprocess'):
        model.base_model.add_image_preprocess(processor)

    # Load validation data
    with open(f"{DATA_PATH}/val.json") as f:
        val_data = json.load(f)

    print(f"Validation samples: {len(val_data)}")

    def parse_numeric_response(raw_response: str) -> float:
        """Parse response to extract numeric value."""
        text = raw_response.strip()

        # Try direct conversion
        try:
            return float(text)
        except ValueError:
            pass

        # Extract first number
        match = re.search(r'(\d+\.?\d*)', text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass

        return None

    # Run evaluation
    results = []
    abs_errors = []
    sq_errors = []
    by_gauge_type = defaultdict(lambda: {"abs_errors": [], "sq_errors": []})

    for sample in tqdm(val_data, desc="Evaluating"):
        question_id = sample["question_id"]
        gauge_type = sample["gauge_type"]
        ground_truth = sample["ground_truth"]["value"]
        question = sample["messages"][0]["content"][0]["text"]
        img_path = f"{DATA_PATH}/{sample['image_path']}"

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            continue

        # Build prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            }
        ]

        text_prompt = processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = processor(
            text=[text_prompt],
            images=[image],
            videos=[],
            padding=True,
            return_tensors="pt",
        )

        device = next(model.parameters()).device
        inputs = inputs.to(device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,  # Short response expected
                use_cache=False,
                temperature=0.1,
                do_sample=False,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        raw_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Parse response
        predicted = parse_numeric_response(raw_response)

        # Calculate errors
        if predicted is not None:
            abs_error = abs(predicted - ground_truth)
            sq_error = (predicted - ground_truth) ** 2
            abs_errors.append(abs_error)
            sq_errors.append(sq_error)
            by_gauge_type[gauge_type]["abs_errors"].append(abs_error)
            by_gauge_type[gauge_type]["sq_errors"].append(sq_error)
        else:
            abs_error = None
            sq_error = None

        results.append({
            "question_id": question_id,
            "gauge_type": gauge_type,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "raw_response": raw_response,
            "absolute_error": abs_error,
            "squared_error": sq_error,
        })

    # Compute metrics
    total = len(results)
    valid = len(abs_errors)

    if valid > 0:
        mse = sum(sq_errors) / valid
        mae = sum(abs_errors) / valid
        rmse = math.sqrt(mse)
        max_error = max(abs_errors)
        min_error = min(abs_errors)

        exact_match = sum(1 for e in abs_errors if e == 0) / valid
        within_1 = sum(1 for e in abs_errors if e <= 1) / valid
        within_2 = sum(1 for e in abs_errors if e <= 2) / valid
        within_5 = sum(1 for e in abs_errors if e <= 5) / valid
        within_10 = sum(1 for e in abs_errors if e <= 10) / valid
    else:
        mse = mae = rmse = max_error = min_error = 0
        exact_match = within_1 = within_2 = within_5 = within_10 = 0

    metrics = {
        "total": total,
        "valid_predictions": valid,
        "parse_rate": valid / total if total > 0 else 0,
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "max_error": round(max_error, 4) if max_error else 0,
        "min_error": round(min_error, 4) if min_error else 0,
        "exact_match": round(exact_match, 4),
        "within_1": round(within_1, 4),
        "within_2": round(within_2, 4),
        "within_5": round(within_5, 4),
        "within_10": round(within_10, 4),
    }

    # By gauge type
    metrics["by_gauge_type"] = {}
    for gt, data in by_gauge_type.items():
        if len(data["abs_errors"]) > 0:
            gt_mae = sum(data["abs_errors"]) / len(data["abs_errors"])
            gt_mse = sum(data["sq_errors"]) / len(data["sq_errors"])
            gt_rmse = math.sqrt(gt_mse)
            gt_within_5 = sum(1 for e in data["abs_errors"] if e <= 5) / len(data["abs_errors"])
            metrics["by_gauge_type"][gt] = {
                "count": len(data["abs_errors"]),
                "mae": round(gt_mae, 4),
                "rmse": round(gt_rmse, 4),
                "within_5": round(gt_within_5, 4),
            }

    # Save results
    eval_output = {
        "experiment_id": experiment_id,
        "metrics": metrics,
        "results": results,
    }

    with open(f"{exp_dir}/eval.json", 'w') as f:
        json.dump(eval_output, f, indent=2)

    volume.commit()

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples: {total}")
    print(f"Parse rate: {metrics['parse_rate']:.1%}")
    print(f"\nError Metrics:")
    print(f"  MSE:  {metrics['mse']}")
    print(f"  MAE:  {metrics['mae']}")
    print(f"  RMSE: {metrics['rmse']}")
    print(f"\nAccuracy Metrics:")
    print(f"  Exact Match: {metrics['exact_match']:.1%}")
    print(f"  Within ±1:   {metrics['within_1']:.1%}")
    print(f"  Within ±2:   {metrics['within_2']:.1%}")
    print(f"  Within ±5:   {metrics['within_5']:.1%}")
    print(f"  Within ±10:  {metrics['within_10']:.1%}")
    print(f"\nBy Gauge Type:")
    for gt, gt_metrics in metrics["by_gauge_type"].items():
        print(f"  {gt}: MAE={gt_metrics['mae']:.2f}, Within±5={gt_metrics['within_5']:.1%}")
    print("=" * 60)

    return eval_output


# ============================================================
# List Experiments
# ============================================================
@app.function(volumes={VOLUME_PATH: volume})
def list_experiments():
    """List all experiments."""
    import os
    import json

    if not os.path.exists(EXPERIMENTS_PATH):
        print("No experiments found.")
        return []

    experiments = []

    for exp_id in sorted(os.listdir(EXPERIMENTS_PATH)):
        exp_dir = f"{EXPERIMENTS_PATH}/{exp_id}"
        if not os.path.isdir(exp_dir):
            continue

        exp_data = {"id": exp_id}

        config_file = f"{exp_dir}/config.json"
        if os.path.exists(config_file):
            with open(config_file) as f:
                exp_data["config"] = json.load(f)

        eval_file = f"{exp_dir}/eval.json"
        if os.path.exists(eval_file):
            with open(eval_file) as f:
                eval_data = json.load(f)
                exp_data["metrics"] = eval_data.get("metrics", {})

        experiments.append(exp_data)

    # Print table
    print("\n" + "=" * 100)
    print("SYNTHETIC GAUGE EXPERIMENTS")
    print("=" * 100)
    print(f"{'ID':<50} {'LR':<10} {'Steps':<8} {'R':<5} {'MAE':<8} {'Within±5':<10}")
    print("-" * 100)

    for exp in experiments:
        cfg = exp.get("config", {})
        metrics = exp.get("metrics", {})
        mae = metrics.get("mae")
        within_5 = metrics.get("within_5")

        print(f"{exp['id']:<50} "
              f"{cfg.get('lr', 'N/A'):<10} "
              f"{cfg.get('max_steps', 'N/A'):<8} "
              f"{cfg.get('r', 'N/A'):<5} "
              f"{f'{mae:.2f}' if mae else 'N/A':<8} "
              f"{f'{within_5:.1%}' if within_5 else 'N/A':<10}")

    print("=" * 100)
    return experiments


# ============================================================
# Main Entry Point
# ============================================================
@app.local_entrypoint()
def main(
    # Action flags
    upload: bool = False,
    list_exp: bool = False,
    eval_only: str = None,
    # LoRA parameters
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0,
    # Training parameters
    lr: float = 2e-4,
    max_steps: int = 855,  # 3 epochs
    batch_size: int = 1,
    grad_accum: int = 2,
    warmup_steps: int = 10,
    weight_decay: float = 0.001,
    lr_scheduler: str = "linear",
    optim: str = "adamw_8bit",
    max_seq_length: int = 1024,
    # Other
    seed: int = 3407,
    name: str = None,
    skip_eval: bool = False,
):
    """Run synthetic gauge fine-tuning experiment.

    Usage:
        modal run synthetic_finetune_modal.py --upload           # Upload data first
        modal run synthetic_finetune_modal.py --max-steps 50     # Test run
        modal run synthetic_finetune_modal.py                    # Full training
        modal run synthetic_finetune_modal.py --list-exp         # List experiments
        modal run synthetic_finetune_modal.py --eval-only EXP    # Eval only
    """
    # Handle upload
    if upload:
        upload_data_cli()
        return

    # Handle list experiments
    if list_exp:
        list_experiments.remote()
        return

    # Handle eval only
    if eval_only:
        print(f"Evaluating experiment: {eval_only}")
        eval_result = evaluate.remote(experiment_id=eval_only)
        metrics = eval_result.get("metrics", {})
        print(f"MAE: {metrics.get('mae', 'N/A')}, Within±5: {metrics.get('within_5', 0):.1%}")
        return

    # Run full experiment
    print("=" * 60)
    print("ERNIE-4.5-VL Synthetic Gauge Fine-tuning")
    print("=" * 60)

    # Train
    print("\n[Step 1/2] Training...")
    experiment_id = train.remote(
        r=r,
        alpha=alpha,
        dropout=dropout,
        lr=lr,
        max_steps=max_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        lr_scheduler=lr_scheduler,
        optim=optim,
        max_seq_length=max_seq_length,
        seed=seed,
        experiment_id=name,
    )
    print(f"Training complete! Experiment: {experiment_id}")

    # Evaluate
    if not skip_eval:
        print(f"\n[Step 2/2] Evaluating...")
        eval_result = evaluate.remote(experiment_id=experiment_id)

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE")
        print("=" * 60)
        print(f"Experiment: {experiment_id}")
        metrics = eval_result.get("metrics", {})
        print(f"MAE: {metrics.get('mae', 'N/A')}")
        print(f"RMSE: {metrics.get('rmse', 'N/A')}")
        print(f"Within ±5: {metrics.get('within_5', 0):.1%}")
        print("=" * 60)
    else:
        print("\nSkipped evaluation. Run manually with:")
        print(f"  modal run synthetic_finetune_modal.py --eval-only {experiment_id}")
