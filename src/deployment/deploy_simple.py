"""
MeterMind Simple Deployment - Copy of working training code.

Usage:
    modal deploy src/deployment/deploy_simple.py

    curl -X POST https://your-endpoint.modal.run/predict \
        -H "Content-Type: application/json" \
        -d '{"image": "<base64-encoded-image>", "api_key": "<your-api-key>"}'

Security:
    Requires API key in request body. Key is stored in Modal secret 'metermind-api-key'.
"""

import modal

app = modal.App("metermind-simple")

# EXACT same image as training code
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
        "fastapi[standard]",
    )
    .pip_install("unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git")
    .pip_install("unsloth @ git+https://github.com/unslothai/unsloth.git")
)

MODEL_NAME = "unsloth/ERNIE-4.5-VL-28B-A3B-PT"
LORA_ADAPTER = "luliuzee/metermind-ernie-gauge-lora"


@app.cls(
    image=image,
    gpu="H100",
    timeout=600,
    scaledown_window=300,
    secrets=[modal.Secret.from_name("metermind-api-key")],
)
class GaugeReader:

    @modal.enter()
    def load_model(self):
        """Load model - EXACT same as training eval code."""
        from unsloth import FastVisionModel
        from transformers import AutoModelForCausalLM, AutoProcessor

        print("Loading model...")

        # EXACT same loading as training code
        self.model, self.tokenizer = FastVisionModel.from_pretrained(
            LORA_ADAPTER,
            auto_model=AutoModelForCausalLM,
            load_in_4bit=False,
            trust_remote_code=True,
            attn_implementation="eager",
        )

        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.processor.eval()
        FastVisionModel.for_inference(self.model)

        # CRITICAL: This is what was missing!
        if hasattr(self.model, 'add_image_preprocess'):
            self.model.add_image_preprocess(self.processor)
        elif hasattr(self.model, 'base_model') and hasattr(self.model.base_model, 'add_image_preprocess'):
            self.model.base_model.add_image_preprocess(self.processor)

        print("Model loaded!")

    @modal.fastapi_endpoint(method="POST")
    def predict(self, request: dict):
        """Read gauge from base64 image. Requires api_key in request body."""
        import os
        import torch
        import base64
        import re
        from PIL import Image
        from io import BytesIO

        # Verify API key (passed in request body)
        expected_key = os.environ.get("API_KEY")
        provided_key = request.get("api_key")
        if not provided_key or provided_key != expected_key:
            return {"error": "Invalid or missing API key", "status": 401}

        try:
            # Decode image
            image_data = base64.b64decode(request["image"])
            image = Image.open(BytesIO(image_data)).convert("RGB")

            # Resize large images to prevent OOM (model trained on 512x512)
            if image.width > 512 or image.height > 512:
                image = image.resize((512, 512), Image.LANCZOS)

            # Build prompt - EXACT same as training code
            question = "What is the reading on this gauge? Reply with only the number."
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question}
                    ]
                }
            ]

            text_prompt = self.processor.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )

            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                videos=[],
                padding=True,
                return_tensors="pt",
            )

            device = next(self.model.parameters()).device
            inputs = inputs.to(device)

            # Generate - EXACT same as training code
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    use_cache=False,
                    temperature=0.1,
                    do_sample=False,
                )

            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            raw_response = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # Parse number
            numbers = re.findall(r'-?\d+\.?\d*', raw_response)
            reading = float(numbers[0]) if numbers else None

            return {"reading": reading, "raw": raw_response}

        except Exception as e:
            import traceback
            return {"error": str(e), "trace": traceback.format_exc()}

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        return {"status": "ok"}
