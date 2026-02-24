"""
inference.py
------------
Inference script for the trained multilabel classification model.

Usage
-----
    python inference.py --image path/to/image.jpg
    python inference.py --image path/to/image.jpg --weights model_weights.pth
    python inference.py --image path/to/image.jpg --threshold 0.4

The script prints the list of attributes predicted as PRESENT in the image.
"""

import argparse
import torch
from PIL import Image

import config
from model import load_model
from dataset import get_val_transforms


# ─────────────────────────────────────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Multilabel attribute inference for a single image."
    )
    parser.add_argument(
        "--image", type=str, required=True,
        help="Path to the input image file."
    )
    parser.add_argument(
        "--weights", type=str, default=config.MODEL_SAVE_PATH,
        help=f"Path to model weights (default: {config.MODEL_SAVE_PATH})."
    )
    parser.add_argument(
        "--threshold", type=float, default=config.THRESHOLD,
        help=f"Sigmoid threshold for positive prediction (default: {config.THRESHOLD})."
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────

def predict(image_path: str, model, transform, threshold: float, device: torch.device):
    """
    Run inference on a single image.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    model : torch.nn.Module
        Loaded, eval-mode model.
    transform : callable
        Preprocessing pipeline (get_val_transforms()).
    threshold : float
        Probability cutoff above which an attribute is predicted as present.
    device : torch.device

    Returns
    -------
    list of str
        Names of attributes predicted as present.
    list of float
        Raw probability scores for all attributes.
    """
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)  # (1, C, H, W)

    with torch.no_grad():
        logits = model(tensor)                          # (1, NUM_CLASSES)
        probs  = torch.sigmoid(logits).squeeze(0)       # (NUM_CLASSES,)

    present_attrs = []
    for i, prob in enumerate(probs.cpu().tolist()):
        if prob >= threshold:
            present_attrs.append(config.ATTR_NAMES[i])

    return present_attrs, probs.cpu().tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] Using device: {device}")

    # Load model
    print(f"[inference] Loading weights from: {args.weights}")
    model = load_model(args.weights, device)

    # Get preprocessing transforms
    transform = get_val_transforms()

    # Predict
    print(f"[inference] Running inference on: {args.image}")
    present_attrs, probs = predict(args.image, model, transform, args.threshold, device)

    # ── Output ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print(f"Image : {args.image}")
    print(f"Threshold : {args.threshold}")
    print("-" * 50)
    print("Attribute Scores:")
    for name, prob in zip(config.ATTR_NAMES, probs):
        flag = "✓ PRESENT" if prob >= args.threshold else "  absent"
        print(f"  {name:<8}  {prob:.4f}   {flag}")
    print("-" * 50)
    if present_attrs:
        print(f"Attributes PRESENT: {present_attrs}")
    else:
        print("Attributes PRESENT: [] (none detected above threshold)")
    print("=" * 50)


if __name__ == "__main__":
    main()
