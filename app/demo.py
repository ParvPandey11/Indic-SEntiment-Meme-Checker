"""Local Gradio demo for trained IndicSent-M checkpoints.

Run from repository root: python3 app/demo.py
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
from src.gradcam import gradcam_overlay
from src.model import MemeModel


RUNS = {
    "Text only (seed 42)": "text_frozen_e3",
    "Image only (seed 42)": "image_frozen_e3",
    "Concatenation fusion (seed 42)": "fusion_frozen_e3",
    "Gated fusion (seed 42)": "fusion_gated_frozen_e3",
}
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@lru_cache(maxsize=1)
def load_model(label):
    run = RUNS[label]
    run_dir = Path(config.RUNS_DIR) / run
    metadata = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["args"]
    tokenizer = AutoTokenizer.from_pretrained(metadata["text_model"]) if metadata["mode"] in ("text", "fusion") else None
    model = MemeModel(metadata["mode"], metadata["fusion"], metadata["text_model"])
    state = torch.load(run_dir / "best.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, tokenizer, metadata


def predict(run_label, text, uploaded_image):
    if uploaded_image is None:
        raise ValueError("Upload a meme image first.")
    model, tokenizer, metadata = load_model(run_label)
    text = text or ""
    original_image = uploaded_image.convert("RGB")
    tensor = TRANSFORM(original_image).unsqueeze(0).to(DEVICE)
    enc = tokenizer(text, truncation=True, max_length=metadata.get("max_len", 128), return_tensors="pt") if tokenizer else None
    if enc is not None:
        enc = {key: value.to(DEVICE) for key, value in enc.items()}

    if metadata["mode"] in ("image", "fusion"):
        original, overlay, pred, logits = gradcam_overlay(model, tensor, enc)
        overlay = overlay.resize(original_image.size)
    else:
        original, overlay = original_image, original_image
        with torch.no_grad():
            logits = model(tensor, enc)
        pred = int(logits.argmax(dim=1).item())

    probs = logits.softmax(dim=1)[0].detach().cpu().tolist()
    labels = {config.LABELS[i]: float(probs[i]) for i in range(len(config.LABELS))}
    details = [f"Predicted sentiment: **{config.LABELS[pred]}**"]
    if metadata["mode"] in ("image", "fusion"):
        details.append("The overlay shows Grad-CAM attention from the ResNet-50 image branch for the predicted class.")
    else:
        details.append("This text-only model has no image branch, so no Grad-CAM overlay is available.")
    details.append("Use the probability scores and heatmap as model signals, not as proof of why a meme has that sentiment.")
    return labels, overlay, "\n\n".join(details)


def main():
    import gradio as gr

    with gr.Blocks(title="IndicSent-M Meme Sentiment") as demo:
        gr.Markdown("# IndicSent-M Meme Sentiment\nChoose a saved baseline, enter OCR text, and upload a meme image.")
        with gr.Row():
            with gr.Column():
                model_choice = gr.Dropdown(list(RUNS), value="Gated fusion (seed 42)", label="Model")
                text_input = gr.Textbox(label="Meme text / OCR", lines=3, placeholder="Type or paste the text visible in the meme")
                image_input = gr.Image(type="pil", label="Meme image")
                submit = gr.Button("Analyze", variant="primary")
            with gr.Column():
                scores = gr.Label(num_top_classes=3, label="Class probabilities")
                explanation = gr.Markdown()
                overlay_output = gr.Image(type="pil", label="Grad-CAM overlay (or original image for text-only)")
        submit.click(predict, inputs=[model_choice, text_input, image_input], outputs=[scores, overlay_output, explanation])
        gr.Markdown("Model outputs are experimental. The demo does not compute test performance and the available test labels are not provided.")
    demo.launch()


if __name__ == "__main__":
    main()
