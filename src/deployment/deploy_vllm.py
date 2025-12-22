"""
MeterMind vLLM Deployment

Step 1: Merge LoRA and push to HuggingFace (run once)
    modal run src/deployment/deploy_vllm.py::merge_model

Step 2: Deploy vLLM server
    modal deploy src/deployment/deploy_vllm.py

Step 3: Test
    curl -X POST https://your-endpoint.modal.run/predict \
        -H "Content-Type: application/json" \
        -d '{"image": "<base64>"}'
"""

import modal
import os

app = modal.App("metermind-vllm")

# Volume for caching models
model_volume = modal.Volume.from_name("metermind-vllm-models", create_if_missing=True)
MODEL_DIR = "/models"

# HuggingFace model IDs
BASE_MODEL = "unsloth/ERNIE-4.5-VL-28B-A3B-PT"
LORA_ADAPTER = "luliuzee/metermind-ernie-gauge-lora"
MERGED_MODEL = "luliuzee/metermind-ernie-merged"  # Will be created

# =============================================================================
# Image for merging (uses Unsloth) - SAME as working deploy_simple.py
# =============================================================================
merge_image = (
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
        "bitsandbytes",  # Required by Unsloth
        "pillow",
        "tqdm",
        "einops",
        "xformers",
        "sentencepiece",
        "protobuf",
        "decord",
        "huggingface_hub",
    )
    .pip_install("unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git")
    .pip_install("unsloth @ git+https://github.com/unslothai/unsloth.git")
)

# =============================================================================
# Image for vLLM serving (using nightly for ERNIE-4.5-VL support)
# =============================================================================
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly"
    )
    .pip_install(
        "transformers>=4.45.0",
        "pillow",
        "sentencepiece",
        "protobuf",
        "decord",
        "fastapi[standard]",
    )
    .env({"HF_HOME": "/models/hf_cache"})
)


# =============================================================================
# Step 1: Merge LoRA with base model and push to HuggingFace
# =============================================================================
@app.function(
    image=merge_image,
    gpu="H100",
    timeout=7200,  # 2 hours
    memory=131072,  # 128GB RAM
    secrets=[modal.Secret.from_name("huggingface-secret")],  # HF_TOKEN
)
def merge_model():
    """
    Merge LoRA adapter with base model and push to HuggingFace.

    Run once with: modal run src/deployment/deploy_vllm.py::merge_model

    Uses PEFT's merge_and_unload() to avoid Unsloth key mismatch issues.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch

    print("=" * 60)
    print("MeterMind: Merging LoRA with Base Model (PEFT method)")
    print("=" * 60)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not found. Create a Modal secret named 'huggingface-secret' with HF_TOKEN.")

    print(f"\n1. Loading base model: {BASE_MODEL}")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"\n2. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    print(f"\n3. Loading LoRA adapter: {LORA_ADAPTER}")
    model = PeftModel.from_pretrained(model, LORA_ADAPTER)

    print("\n4. Merging LoRA weights...")
    model = model.merge_and_unload()

    print(f"\n5. Pushing to HuggingFace: {MERGED_MODEL}")
    # Use safe_serialization=False due to shared tensors (lm_head, embed_tokens)
    model.push_to_hub(MERGED_MODEL, token=hf_token, safe_serialization=False)
    tokenizer.push_to_hub(MERGED_MODEL, token=hf_token)

    # Also push processor (image processor configs needed by vLLM)
    print("\n6. Pushing processor configs...")
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    processor.push_to_hub(MERGED_MODEL, token=hf_token)

    print("\n" + "=" * 60)
    print(f"SUCCESS! Merged model pushed to: https://huggingface.co/{MERGED_MODEL}")
    print("=" * 60)

    return {"status": "success", "model": MERGED_MODEL}


# =============================================================================
# Step 2: vLLM Server
# =============================================================================
@app.cls(
    image=vllm_image,
    gpu="H100",
    timeout=600,
    memory=131072,  # 128GB RAM
    volumes={MODEL_DIR: model_volume},
    scaledown_window=300,
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("metermind-api-key"),
    ],
)
class GaugeReaderVLLM:
    """
    vLLM-powered gauge reader endpoint.

    Deploy with: modal deploy src/deployment/deploy_vllm.py
    """

    @modal.enter()
    def start_vllm(self):
        """Initialize vLLM engine on container start."""
        from vllm import LLM, SamplingParams

        print("=" * 60)
        print("Starting vLLM Engine")
        print("=" * 60)

        print(f"Loading model: {MERGED_MODEL}")

        self.llm = LLM(
            model=MERGED_MODEL,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=4096,
            gpu_memory_utilization=0.9,
            download_dir=f"{MODEL_DIR}/hf_cache",
        )

        self.sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=128,
        )

        print("vLLM engine ready!")

    @modal.fastapi_endpoint(method="POST")
    def predict(self, request: dict):
        """
        Read gauge from base64 image.

        Request:  {"image": "<base64>", "api_key": "<your-api-key>"}
        Response: {"reading": 42.0, "raw": "42"}
        """
        import os
        import base64
        import re
        from PIL import Image
        from io import BytesIO

        # Verify API key
        expected_key = os.environ.get("API_KEY")
        provided_key = request.get("api_key")
        if not provided_key or provided_key != expected_key:
            return {"error": "Invalid or missing API key", "status": 401}

        try:
            # Decode image
            image_data = base64.b64decode(request["image"])
            image = Image.open(BytesIO(image_data)).convert("RGB")

            # Build messages in OpenAI chat format for ERNIE-VL
            # Use data URI format for base64 image
            question = "What is the reading on this gauge? Reply with only the number."

            # Convert PIL image to base64 data URI
            buffered = BytesIO()
            image.save(buffered, format="JPEG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            data_uri = f"data:image/jpeg;base64,{img_base64}"

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": question},
                    ]
                }
            ]

            # Use vLLM chat interface
            outputs = self.llm.chat(
                messages=messages,
                sampling_params=self.sampling_params,
            )
            raw_response = outputs[0].outputs[0].text.strip()

            # Parse number
            numbers = re.findall(r'-?\d+\.?\d*', raw_response)
            reading = float(numbers[0]) if numbers else None

            return {"reading": reading, "raw": raw_response}

        except Exception as e:
            import traceback
            return {"error": str(e), "trace": traceback.format_exc()}

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        """Health check."""
        return {"status": "ok", "engine": "vllm"}


# =============================================================================
# Local entrypoint for info
# =============================================================================
@app.local_entrypoint()
def main():
    print("""
MeterMind vLLM Deployment
=========================

Step 1: Create HuggingFace secret (if not exists):
    modal secret create huggingface-secret HF_TOKEN=hf_your_token_here

Step 2: Merge LoRA and push to HuggingFace (run once):
    modal run src/deployment/deploy_vllm.py::merge_model

Step 3: Deploy vLLM server:
    modal deploy src/deployment/deploy_vllm.py

Step 4: Test:
    curl -X POST https://zero-vision--metermind-vllm-gaugereadvllm-predict.modal.run \\
        -H "Content-Type: application/json" \\
        -d '{"image": "<base64>"}'
""")
