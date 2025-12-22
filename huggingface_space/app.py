"""
MeterMind - AI Gauge Reader
Hugging Face Spaces deployment with rate limiting.
"""

import os
import gradio as gr
import requests
import base64
from io import BytesIO
from PIL import Image
from collections import defaultdict
import time

# Configuration - set in HF Space Secrets
API_URL = os.environ.get("METERMIND_API_URL", "")
API_KEY = os.environ.get("METERMIND_API_KEY", "")

# Rate limiting: max 10 requests per minute per session
RATE_LIMIT = 10
RATE_WINDOW = 60  # seconds
request_counts = defaultdict(list)


def check_rate_limit(session_id):
    """Check if session has exceeded rate limit."""
    now = time.time()
    # Clean old requests
    request_counts[session_id] = [t for t in request_counts[session_id] if now - t < RATE_WINDOW]

    if len(request_counts[session_id]) >= RATE_LIMIT:
        return False

    request_counts[session_id].append(now)
    return True


def read_gauge(image):
    """Send image to API and get the gauge reading."""
    if image is None:
        return ""

    if not API_URL or not API_KEY:
        return "Error: API not configured"

    # Simple rate limiting by global counter
    if not check_rate_limit("global"):
        return "Rate limit exceeded. Please wait a minute."

    try:
        # Resize large images to prevent OOM
        if image.width > 512 or image.height > 512:
            image = image.resize((512, 512), Image.LANCZOS)

        # Convert PIL image to base64
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        image_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Make API request
        response = requests.post(
            API_URL,
            json={"image": image_b64, "api_key": API_KEY},
            timeout=300,
        )
        result = response.json()

        if "error" in result:
            return f"Error: {result['error']}"

        reading = result.get("reading")
        if reading is not None:
            return f"{reading}"
        else:
            return "Could not detect reading"

    except requests.Timeout:
        return "Request timed out"
    except Exception as e:
        return f"Error: {str(e)}"


# Custom CSS
css = """
.gradio-container {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    max-width: 900px !important;
    margin: auto !important;
}

.main-title {
    text-align: center;
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}

.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

#reading-output textarea {
    font-size: 3.5rem !important;
    font-weight: 700 !important;
    text-align: center !important;
    color: #1f2937 !important;
    height: 120px !important;
}

#submit-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    font-weight: 600 !important;
    color: white !important;
}
"""

# Build the interface
with gr.Blocks(css=css) as demo:

    gr.HTML("""
        <div class="main-title">MeterMind</div>
        <div class="subtitle">AI-Powered Industrial Gauge Reader</div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="Upload Gauge Image",
                height=300,
            )

            question = gr.Textbox(
                value="What is the reading on this gauge?",
                label="Question",
                interactive=False,
            )

            submit_btn = gr.Button(
                "Read Gauge",
                variant="primary",
                size="lg",
                elem_id="submit-btn",
            )

        with gr.Column(scale=1):
            reading_output = gr.Textbox(
                label="Reading",
                elem_id="reading-output",
                lines=2,
            )

            gr.HTML("""
                <div style="margin-top: 1.5rem; padding: 1rem; background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%); border-radius: 12px; border: 1px solid #e5e7eb;">
                    <p style="color: #4b5563; font-size: 0.9rem; margin: 0;">
                        <strong>Powered by:</strong> ERNIE-4.5-VL fine-tuned on synthetic gauge data
                    </p>
                </div>
                <div style="margin-top: 1rem; padding: 1rem; background: #e0f2fe; border-radius: 12px; border: 1px solid #0ea5e9;">
                    <p style="color: #0c4a6e; font-size: 0.85rem; margin: 0;">
                        🔧 <strong>Supported gauges:</strong> Pressure, Temperature, Oil, Vacuum, Bimetal Thermometer, Glycerin-filled
                    </p>
                </div>
                <div style="margin-top: 1rem; padding: 1rem; background: #fef3c7; border-radius: 12px; border: 1px solid #f59e0b;">
                    <p style="color: #92400e; font-size: 0.85rem; margin: 0;">
                        ⏱️ <strong>First request may take 2-3 min</strong> (GPU cold start). After that, responses are instant (~1s). GPU stays warm for ~5 min.
                    </p>
                </div>
            """)

    # Example images
    gr.Examples(
        examples=[
            ["images/meter_try_1.png"],
            ["images/meter_try_4.png"],
            ["images/meter_try_5.png"],
            ["images/meter_try_6.png"],
            ["images/meter_try_2.jpg"],
            ["images/meter_try_3.jpg"],
        ],
        inputs=[image_input],
        label="Try these examples",
    )

    # Event handler
    submit_btn.click(
        fn=read_gauge,
        inputs=[image_input],
        outputs=[reading_output],
    )


if __name__ == "__main__":
    demo.launch()
