# Local demo

The Gradio interface loads the seed-42 text, image, concatenation, or gated checkpoint. For models with an image branch, it displays a Grad-CAM overlay for the predicted class.

From the repository root, after setting up the project and training/checkpoint files are present:

```bash
python3 -m pip install -r requirements-demo.txt
python3 app/demo.py
```

Open the local URL printed in the terminal. On Apple Silicon, MPS is selected when available. The demo loads and caches only the currently selected model to reduce memory use. It expects the run folders under `runs/` and does not require test labels.

The heatmap highlights image regions associated with the model score. It does not prove causal reasoning. Text token sensitivity is available through `src.explain`; the web demo currently shows class probabilities and image Grad-CAM.
