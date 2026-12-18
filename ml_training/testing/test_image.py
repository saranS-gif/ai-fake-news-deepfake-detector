"""Evaluate saved ViT image model on Test/ split or predict on a single image."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification, ViTImageProcessor

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import ID2LABEL, IMAGE_MODEL_DIR, IMAGE_RESULTS_DIR, IMAGE_TEST_DIR  # noqa: E402
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    DatasetNotReadyError,
    ViTImageDataset,
    build_vit_transforms,
    is_valid_image,
    scan_image_dataset,
)


def predict_single_image(image_path: Path, model_dir: Path = IMAGE_MODEL_DIR) -> dict:
    """Predict REAL or FAKE on a single image file."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not is_valid_image(image_path):
        raise ValueError(f"Corrupt or unreadable image file: {image_path}")
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Trained image model not found in {model_dir}. Run training/train_image.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = ViTImageProcessor.from_pretrained(str(model_dir))
    model = ViTForImageClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    with Image.open(image_path) as img:
        inputs = processor(images=img.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    return {
        "result": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {"REAL": float(probs[0]), "FAKE": float(probs[1])},
        "note": "Confidence reflects model score on training distribution, not proof of authenticity.",
    }


def evaluate_test_split(
    model_dir: Path,
    manifest_path: Path,
    test_dir: Path,
    results_dir: Path,
    batch_size: int = 16,
) -> dict:
    """Evaluate saved ViT model on saved test manifest or datasets/image/Test."""
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Trained image model not found in {model_dir}. Run training/train_image.py first.")

    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    else:
        test_df, _ = scan_image_dataset(test_dir)

    if test_df.empty:
        raise DatasetNotReadyError("No test images found to evaluate.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = ViTImageProcessor.from_pretrained(str(model_dir))
    model = ViTForImageClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    size = processor.size["height"] if isinstance(processor.size, dict) else int(processor.size)
    _, eval_tf = build_vit_transforms(size, processor.image_mean, processor.image_std)
    loader = DataLoader(ViTImageDataset(test_df, eval_tf), batch_size=batch_size, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(pixel_values=batch["pixel_values"].to(device))
            all_probs.append(torch.softmax(outputs.logits, dim=-1).cpu().numpy())

    metrics, _ = evaluate_predictions(
        y_true=test_df["label"].to_numpy(),
        probs=np.concatenate(all_probs, axis=0),
        df=test_df,
        results_dir=results_dir,
        prefix="image_test",
        title="Image ViT Confusion Matrix (Test)",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test or predict with saved ViT image deepfake model.")
    parser.add_argument("--image", type=Path, default=None, help="Optional single image path to classify.")
    parser.add_argument("--model-dir", type=Path, default=IMAGE_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=IMAGE_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--test-dir", type=Path, default=IMAGE_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=IMAGE_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.image is not None:
            output = predict_single_image(args.image, model_dir=args.model_dir)
        else:
            output = evaluate_test_split(args.model_dir, args.manifest, args.test_dir, args.results_dir, args.batch_size)
        print(json.dumps(output, indent=2))
    except (FileNotFoundError, DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
