"""Evaluate saved news model(s) on test split or predict on a single news article/statement."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import ID2LABEL, NEWS_DEFAULTS, NEWS_MODEL_DIR, NEWS_RESULTS_DIR  # noqa: E402
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import DatasetNotReadyError, clean_news_text  # noqa: E402


def predict_news(text: str, model_dir: Path = NEWS_MODEL_DIR, model_type: str = "auto") -> dict:
    """Predict REAL or FAKE for an input news text."""
    if not text or not text.strip():
        raise ValueError("Input news text must not be empty.")

    tfidf_path = model_dir / str(NEWS_DEFAULTS["pipeline_filename"])
    tr_dir = model_dir / "transformer"

    use_backend = model_type
    if model_type == "auto":
        if tfidf_path.exists():
            use_backend = "tfidf"
        elif tr_dir.exists():
            use_backend = "transformer"
        else:
            raise FileNotFoundError(f"No trained news model found in {model_dir}. Run training/train_news.py first.")

    cleaned = clean_news_text(text, strip_datelines=True)
    if use_backend == "tfidf":
        if not tfidf_path.exists():
            raise FileNotFoundError(f"TF-IDF pipeline not found: {tfidf_path}")
        with tfidf_path.open("rb") as handle:
            pipeline = pickle.load(handle)
        probs = pipeline.predict_proba([cleaned])[0]
    else:
        if not tr_dir.exists():
            raise FileNotFoundError(f"Transformer directory not found: {tr_dir}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(str(tr_dir))
        mdl = AutoModelForSequenceClassification.from_pretrained(str(tr_dir)).to(device)
        mdl.eval()
        enc = tok([cleaned], padding=True, truncation=True, max_length=int(NEWS_DEFAULTS["max_length"]), return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(mdl(**enc).logits, dim=-1)[0].cpu().numpy()

    pred_id = int(probs.argmax())
    return {
        "result": ID2LABEL[pred_id],
        "confidence": float(probs[pred_id]),
        "probabilities": {"REAL": float(probs[0]), "FAKE": float(probs[1])},
        "model_used": use_backend,
        "note": "Confidence reflects model score on training distribution, not proof of truthfulness.",
    }


def evaluate_test_split(
    model_dir: Path,
    manifest_path: Path,
    results_dir: Path,
    model_type: str = "auto",
    batch_size: int = 16,
) -> dict:
    """Evaluate saved news model(s) on the saved test manifest."""
    if not manifest_path.exists():
        raise DatasetNotReadyError(f"News test manifest not found: {manifest_path}. Run training/train_news.py first.")

    manifest = pd.read_csv(manifest_path)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise DatasetNotReadyError("No test rows found in news splits_manifest.csv.")

    tfidf_path = model_dir / str(NEWS_DEFAULTS["pipeline_filename"])
    tr_dir = model_dir / "transformer"
    results = {}

    if model_type in {"auto", "tfidf"} and tfidf_path.exists():
        with tfidf_path.open("rb") as handle:
            pipeline = pickle.load(handle)
        probs = pipeline.predict_proba(test_df["text"].astype(str).tolist())
        m, _ = evaluate_predictions(test_df["label"].to_numpy(), probs, test_df, results_dir, "tfidf_test", "News TF-IDF+LR (Test)")
        results["tfidf"] = m

    if model_type in {"auto", "transformer"} and tr_dir.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(str(tr_dir))
        mdl = AutoModelForSequenceClassification.from_pretrained(str(tr_dir)).to(device)
        mdl.eval()
        texts = test_df["text"].astype(str).tolist()
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=int(NEWS_DEFAULTS["max_length"]), return_tensors="pt").to(device)
                all_probs.append(torch.softmax(mdl(**enc).logits, dim=-1).cpu().numpy())
        m, _ = evaluate_predictions(test_df["label"].to_numpy(), np.concatenate(all_probs, axis=0), test_df, results_dir, "transformer_test", "News Transformer (Test)")
        results["transformer"] = m

    if not results:
        raise FileNotFoundError(f"No trained news model found in {model_dir} for model_type={model_type}.")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test or predict with saved fake news model(s).")
    parser.add_argument("--text", type=str, default=None, help="Optional single news string to classify.")
    parser.add_argument("--file", type=Path, default=None, help="Optional UTF-8 text file to classify.")
    parser.add_argument("--model-dir", type=Path, default=NEWS_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=NEWS_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--results-dir", type=Path, default=NEWS_RESULTS_DIR)
    parser.add_argument("--model-type", choices=["auto", "tfidf", "transformer"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.text is not None or args.file is not None:
            content = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
            output = predict_news(content, model_dir=args.model_dir, model_type=args.model_type)
        else:
            output = evaluate_test_split(args.model_dir, args.manifest, args.results_dir, args.model_type, args.batch_size)
        print(json.dumps(output, indent=2))
    except (FileNotFoundError, DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
