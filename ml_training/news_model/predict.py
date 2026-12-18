"""Inference script for classifying a news article or statement as REAL or FAKE."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict

os.environ.setdefault("USE_TF", "0")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from news_model.preprocess import ID2LABEL, clean_news_text  # noqa: E402

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "news_model"


def _resolve_backend(model_dir: Path, model_type: str) -> str:
    tfidf_path = model_dir / "tfidf_logreg_pipeline.pkl"
    transformer_dir = model_dir / "transformer"
    if model_type == "tfidf":
        if not tfidf_path.exists():
            raise FileNotFoundError(f"TF-IDF pipeline not found: {tfidf_path}")
        return "tfidf"
    if model_type == "transformer":
        if not transformer_dir.exists():
            raise FileNotFoundError(f"Transformer model directory not found: {transformer_dir}")
        return "transformer"
    if tfidf_path.exists():
        return "tfidf"
    if transformer_dir.exists():
        return "transformer"
    raise FileNotFoundError(f"No trained news model found in {model_dir}.")


def predict_news_text(
    text: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
    model_type: str = "auto",
) -> Dict[str, object]:
    """Predict REAL or FAKE on an input news article or headline/statement."""
    if not text or not text.strip():
        raise ValueError("Input news text must not be empty.")

    model_dir = Path(model_dir)
    backend = _resolve_backend(model_dir, model_type)
    cleaned = clean_news_text(text, strip_datelines=True)

    if backend == "tfidf":
        with (model_dir / "tfidf_logreg_pipeline.pkl").open("rb") as handle:
            pipeline = pickle.load(handle)
        probs = pipeline.predict_proba([cleaned])[0]
    else:
        transformer_dir = model_dir / "transformer"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(transformer_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(transformer_dir)).to(device)
        model.eval()
        enc = tokenizer([cleaned], truncation=True, padding=True, max_length=256, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    return {
        "result": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {
            "REAL": float(probs[0]),
            "FAKE": float(probs[1]),
        },
        "model_used": backend,
        "note": "Confidence reflects model score on training distribution, not proof of truthfulness.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether a news article/statement is REAL or FAKE.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="News article or statement text.")
    group.add_argument("--file", type=Path, help="Path to a UTF-8 text file containing news content.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-type", choices=["auto", "tfidf", "transformer"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
    prediction = predict_news_text(text, model_dir=args.model_dir, model_type=args.model_type)
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
