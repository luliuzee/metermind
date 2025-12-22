"""
MeterMind - AI Gauge Reader
A clean, minimal interface for reading industrial gauges.
"""

import os
import gradio as gr
import requests
import base64
from io import BytesIO
from PIL import Image

# Configuration - set these environment variables
API_URL = os.environ.get("METERMIND_API_URL", "")
API_KEY = os.environ.get("METERMIND_API_KEY", "")


def read_gauge(image):
    """Send image to API and get the gauge reading."""
    if image is None:
        return ""

    if not API_URL or not API_KEY:
        return "Error: Set METERMIND_API_URL and METERMIND_API_KEY"

    try:
        # Resize large images to prevent OOM (model trained on 512x512)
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


# Custom CSS for modern look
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
}

footer {
    display: none !important;
}
"""

# Build the interface
with gr.Blocks() as demo:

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
                        <strong>Supported:</strong> Pressure, Temperature, Oil, Vacuum gauges
                    </p>
                </div>
            """)

    # Event handler - button only (API takes ~100s)
    submit_btn.click(
        fn=read_gauge,
        inputs=[image_input],
        outputs=[reading_output],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        css=css,
    )
