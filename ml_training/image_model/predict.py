"""Inference script for classifying a single image as REAL or FAKE using the trained ViT model."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Dict

os.environ.setdefault("USE_TF", "0")

import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from image_model.preprocess import ID2LABEL  # noqa: E402

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "image_model"


def load_image_model(model_dir: Path = DEFAULT_MODEL_DIR):
    """Load saved ViT model and image processor onto GPU (if available) or CPU."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Trained image model directory not found: {model_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = ViTImageProcessor.from_pretrained(str(model_dir))
    model = ViTForImageClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()
    return model, processor, device


def predict_pil_image(image: Image.Image, model, processor, device: torch.device) -> Dict[str, object]:
    """Predict REAL or FAKE from a PIL image and return class probabilities."""
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    id2label = getattr(model.config, "id2label", None) or ID2LABEL
    label = str(id2label.get(pred_id, id2label.get(str(pred_id), ID2LABEL[pred_id]))).upper()

    return {
        "result": label,
        "confidence": float(probs[pred_id]),
        "probabilities": {
            "REAL": float(probs[0]),
            "FAKE": float(probs[1]),
        },
        "note": "Confidence reflects model score on training distribution, not proof of authenticity.",
    }


def predict_image_bytes(image_bytes: bytes, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, object]:
    """Predict REAL or FAKE from raw image bytes."""
    model, processor, device = load_image_model(model_dir)
    with Image.open(io.BytesIO(image_bytes)) as img:
        return predict_pil_image(img, model, processor, device)


def predict_image_path(image_path: Path, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, object]:
    """Predict REAL or FAKE from an image file path."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    model, processor, device = load_image_model(model_dir)
    with Image.open(image_path) as img:
        return predict_pil_image(img, model, processor, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether an image is REAL or FAKE.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Saved ViT model directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = predict_image_path(args.image, model_dir=args.model_dir)
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
