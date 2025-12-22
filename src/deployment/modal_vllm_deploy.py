"""
MeterMind vLLM Deployment on Modal

Deploy the fine-tuned ERNIE-4.5-VL gauge reading model as an API endpoint.

Usage:
    # Step 1: Merge LoRA weights (run once)
    modal run modal_vllm_deploy.py::merge_lora

    # Step 2: Deploy the endpoint
    modal deploy modal_vllm_deploy.py

    # Test the endpoint
    curl -X POST https://your-endpoint.modal.run/predict \
        -H "Content-Type: application/json" \
        -d '{"image_url": "https://example.com/gauge.jpg"}'
"""

import modal
import os

# Modal app setup
app = modal.App("metermind-gauge-reader")

# Volume for storing merged model weights
model_volume = modal.Volume.from_name("metermind-models", create_if_missing=True)
MODEL_DIR = "/models"
MERGED_MODEL_PATH = f"{MODEL_DIR}/merged_metermind"

# Base image for inference (using transformers, not vLLM - more reliable for custom VLMs)
inference_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-runtime-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.6.0",  # Need 2.6+ for CVE-2025-32434 fix
        "transformers>=4.45.0",
        "accelerate",
        "huggingface_hub",
        "pillow",
        "sentencepiece",
        "decord",
        "fastapi",
    )
    .env({"HF_HOME": "/models/hf_cache"})
)

# Image for merging LoRA weights (uses transformers + PEFT, not Unsloth)
merge_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch==2.5.0",
        "transformers>=4.45.0",
        "peft>=0.12.0",
        "huggingface_hub",
        "accelerate",
        "sentencepiece",
        "packaging",
        "pillow",  # Required by ERNIE tokenizer
        "decord",  # Required by ERNIE tokenizer
    )
    .env({"HF_HOME": "/models/hf_cache"})
)


# ============================================================
# Step 1: Merge LoRA weights with base model
# ============================================================
@app.function(
    image=merge_image,
    gpu="H100",  # Need large GPU for 28B model
    volumes={MODEL_DIR: model_volume},
    timeout=3600,  # 1 hour timeout for merging
    memory=65536,  # 64GB RAM
)
def merge_lora():
    """Merge LoRA adapter with base model and save to Modal volume."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print("=" * 60)
    print("MeterMind LoRA Merge Process")
    print("=" * 60)

    base_model_id = "unsloth/ERNIE-4.5-VL-28B-A3B-PT"
    lora_adapter_id = "luliuzee/metermind-ernie-gauge-lora"

    # Check if already merged
    if os.path.exists(f"{MERGED_MODEL_PATH}/config.json"):
        print(f"Merged model already exists at {MERGED_MODEL_PATH}")
        print("Delete the volume to re-merge: modal volume rm metermind-models")
        return {"status": "already_merged", "path": MERGED_MODEL_PATH}

    print(f"\n1. Loading base model: {base_model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        cache_dir=f"{MODEL_DIR}/hf_cache",
    )

    print(f"\n2. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id,
        trust_remote_code=True,
        cache_dir=f"{MODEL_DIR}/hf_cache",
    )

    print(f"\n3. Loading LoRA adapter: {lora_adapter_id}")
    model = PeftModel.from_pretrained(
        model,
        lora_adapter_id,
        cache_dir=f"{MODEL_DIR}/hf_cache",
    )

    print("\n4. Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    print(f"\n5. Saving merged model to {MERGED_MODEL_PATH}...")
    os.makedirs(MERGED_MODEL_PATH, exist_ok=True)
    model.save_pretrained(MERGED_MODEL_PATH, safe_serialization=False)
    tokenizer.save_pretrained(MERGED_MODEL_PATH)

    # Commit volume changes
    model_volume.commit()

    print("\n" + "=" * 60)
    print("Merge complete!")
    print(f"Merged model saved to: {MERGED_MODEL_PATH}")
    print("=" * 60)

    return {"status": "success", "path": MERGED_MODEL_PATH}


# ============================================================
# Debug: Test loading the model
# ============================================================
@app.function(
    image=inference_image,
    gpu="H100",
    volumes={MODEL_DIR: model_volume},
    timeout=600,
    memory=65536,
)
def debug_load():
    """Try to load the model and see what error we get."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("=" * 60)
    print("Testing model load...")
    print("=" * 60)

    merged_path = f"{MODEL_DIR}/merged_metermind"

    try:
        print("\n1. Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            merged_path,
            trust_remote_code=True,
        )
        print("   Tokenizer loaded OK!")

        print("\n2. Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            merged_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        print("   Model loaded OK!")

        print("\n3. Testing inference...")
        # Simple test
        inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=5)
        print(f"   Output: {tokenizer.decode(outputs[0])}")

        return {"status": "success"}

    except Exception as e:
        import traceback
        print(f"\nERROR: {e}")
        print(traceback.format_exc())
        return {"status": "error", "error": str(e)}


# ============================================================
# Step 2: Inference Endpoint (using Transformers)
# ============================================================
@app.cls(
    image=inference_image,
    gpu="H100",
    volumes={MODEL_DIR: model_volume},
    timeout=300,
    scaledown_window=300,  # Keep warm for 5 minutes
)
class MeterMindEndpoint:
    """Transformers-powered gauge reading endpoint."""

    @modal.enter()
    def load_model(self):
        """Load the merged model on container startup."""
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        print("Loading MeterMind model...")

        # Check if merged model exists
        if not os.path.exists(f"{MERGED_MODEL_PATH}/config.json"):
            raise RuntimeError(
                "Merged model not found! Run 'modal run modal_vllm_deploy.py::merge_lora' first."
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            MERGED_MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

        # Load processor from base model (handles image + text properly)
        base_model_id = "unsloth/ERNIE-4.5-VL-28B-A3B-PT"
        self.processor = AutoProcessor.from_pretrained(
            base_model_id,
            trust_remote_code=True,
            cache_dir=f"{MODEL_DIR}/hf_cache",
        )

        print("Model loaded successfully!")

    @modal.fastapi_endpoint(method="POST")
    def predict(self, request: dict):
        """
        Read a gauge value from an image.

        Request:  {"image": "<base64-encoded-image>"}
        Response: {"reading": 42.0}
        """
        import torch
        from PIL import Image
        from io import BytesIO
        import base64
        import re

        try:
            # Decode base64 image
            image_data = base64.b64decode(request["image"])
            image = Image.open(BytesIO(image_data)).convert("RGB")

            # Create prompt using two-step approach (as per ERNIE-4.5-VL requirements)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "What is the reading on this gauge? Reply with only the number."},
                    ],
                }
            ]

            # Step 1: Get text prompt from chat template
            text_prompt = self.processor.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            # Step 2: Process text + image together (returns token_type_ids, etc.)
            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                videos=[],
                padding=True,
                return_tensors="pt",
            )

            # Move to device and convert images to bfloat16 (model requirement)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            if "images" in inputs:
                inputs["images"] = inputs["images"].to(torch.bfloat16)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=32,
                    use_cache=False,
                    do_sample=False,
                )

            # Decode response
            raw_response = self.processor.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()

            # Parse numeric value
            numbers = re.findall(r'-?\d+\.?\d*', raw_response)
            reading = float(numbers[0]) if numbers else None

            return {"reading": reading, "raw_response": raw_response}

        except Exception as e:
            import traceback
            return {"error": str(e), "trace": traceback.format_exc()}

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        """Health check endpoint."""
        return {"status": "healthy", "model": "metermind-ernie-gauge"}


# ============================================================
# Simple endpoint: Base model + LoRA (using Unsloth like training)
# ============================================================
simple_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.6.0",  # Need 2.6+ for CVE-2025-32434 fix
        "unsloth_zoo",
        "unsloth @ git+https://github.com/unslothai/unsloth.git",
        "transformers>=4.45.0",
        "peft>=0.12.0",
        "huggingface_hub",
        "accelerate",
        "pillow",
        "sentencepiece",
        "decord",
        "fastapi[standard]",
    )
    .env({"HF_HOME": "/models/hf_cache"})
)


@app.cls(
    image=simple_image,
    gpu="H100",
    memory=65536,  # 64GB RAM
    volumes={MODEL_DIR: model_volume},
    timeout=600,
    scaledown_window=300,
)
class MeterMindSimple:
    """
    Simple endpoint: loads base model + LoRA adapter (exactly like training code).
    Send base64 image, get numeric reading back.
    """

    @modal.enter()
    def load_model(self):
        """Load model with Unsloth (same as training)."""
        import torch
        from unsloth import FastVisionModel
        from transformers import AutoModelForCausalLM, AutoProcessor

        print("=" * 60)
        print("Loading MeterMind with Unsloth (same as training)...")
        print("=" * 60)

        base_model_id = "unsloth/ERNIE-4.5-VL-28B-A3B-PT"
        lora_adapter_id = "luliuzee/metermind-ernie-gauge-lora"

        # Load base model + LoRA with Unsloth (same as training)
        print("1. Loading model with FastVisionModel...")
        self.model, self.tokenizer = FastVisionModel.from_pretrained(
            lora_adapter_id,  # Load LoRA adapter directly
            auto_model=AutoModelForCausalLM,
            load_in_4bit=False,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )

        # Load processor
        print("2. Loading processor...")
        self.processor = AutoProcessor.from_pretrained(
            base_model_id,
            trust_remote_code=True,
            cache_dir=f"{MODEL_DIR}/hf_cache",
        )

        # Enable inference mode
        print("3. Enabling inference mode...")
        FastVisionModel.for_inference(self.model)

        # CRITICAL: Add image preprocessor (handles dtype conversion)
        print("4. Adding image preprocessor...")
        if hasattr(self.model, 'add_image_preprocess'):
            self.model.add_image_preprocess(self.processor)
            print("   Image preprocessor added!")
        else:
            print("   WARNING: add_image_preprocess not found!")

        print("Model loaded successfully!")

    @modal.fastapi_endpoint(method="POST")
    def predict(self, request: dict):
        """
        Read gauge value from base64 image.

        Request:  {"image": "<base64>"}
        Response: {"reading": 42.0, "raw": "42"}
        """
        import torch
        from PIL import Image
        from io import BytesIO
        import base64
        import re

        try:
            # Decode image
            image_data = base64.b64decode(request["image"])
            image = Image.open(BytesIO(image_data)).convert("RGB")

            # Build prompt (MUST match eval format: image placeholder, then text)
            question = "What is the reading on this gauge? Reply with only the number."
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},  # Placeholder - actual image passed to processor
                        {"type": "text", "text": question},
                    ],
                }
            ]

            # Step 1: Get text prompt (same as training collator)
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            # Step 2: Process with image (same as eval code)
            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                videos=[],
                padding=True,
                return_tensors="pt",
            )

            # Move to device (add_image_preprocess handles dtype conversion)
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)

            # Generate (matching eval code parameters)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    use_cache=False,
                    temperature=0.1,
                    do_sample=False,
                )

            # Decode
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            raw_response = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # Parse number
            numbers = re.findall(r'-?\d+\.?\d*', raw_response)
            reading = float(numbers[0]) if numbers else None

            return {
                "status": "success",
                "reading": reading,
                "raw_response": raw_response,
            }

        except Exception as e:
            import traceback
            return {
                "status": "error",
                "message": str(e),
                "traceback": traceback.format_exc(),
            }

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        """Health check endpoint."""
        return {"status": "healthy", "model": "metermind-ernie-gauge-unsloth"}


# ============================================================
# CLI Commands
# ============================================================
@app.local_entrypoint()
def main(action: str = "info"):
    """
    CLI entrypoint for deployment management.

    Actions:
        info    - Show deployment info
        merge   - Merge LoRA weights
        test    - Test the endpoint
    """
    if action == "info":
        print("""
MeterMind vLLM Deployment
=========================

Step 1: Merge LoRA weights (run once):
    modal run src/deployment/modal_vllm_deploy.py::merge_lora

Step 2: Deploy the endpoint:
    modal deploy src/deployment/modal_vllm_deploy.py

Step 3: Test the endpoint:
    curl -X POST https://[your-workspace]--metermind-gauge-reader-metermindendpoint-predict.modal.run \\
        -H "Content-Type: application/json" \\
        -d '{"image_url": "https://example.com/gauge.jpg"}'

Alternative (Transformers, no merge needed):
    modal deploy src/deployment/modal_vllm_deploy.py
    # Use MeterMindTransformers endpoint instead
        """)
    elif action == "merge":
        merge_lora.remote()
    else:
        print(f"Unknown action: {action}")
