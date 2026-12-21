"""Evaluate all four production FastAPI ML pipelines on held-out test splits and profile RAM."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "ml_training" / "results"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def get_process_memory_mb() -> dict[str, float]:
    out = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"(Get-Process -Id {os.getpid()}) | Select-Object WorkingSet64, PeakWorkingSet64, PrivateMemorySize64 | ConvertTo-Json -Compress",
        ],
        text=True,
    ).strip()
    data = json.loads(out)
    return {
        "working_set_mb": round(data["WorkingSet64"] / (1024 * 1024), 2),
        "peak_working_set_mb": round(data["PeakWorkingSet64"] / (1024 * 1024), 2),
        "private_mb": round(data["PrivateMemorySize64"] / (1024 * 1024), 2),
    }


def load_split_rows(manifest_path: Path, split_name: str = "test") -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("split") == split_name]


def compute_metrics(y_true: list[int], y_pred: list[int], confs: list[float], elapsed_s: float) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "num_samples": len(y_true),
        "class_counts": {"REAL": tn + fp, "FAKE": fn + tp},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "labels": ["REAL", "FAKE"],
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "confidence_min": float(min(confs)) if confs else 0.0,
        "confidence_mean": float(sum(confs) / len(confs)) if confs else 0.0,
        "confidence_max": float(max(confs)) if confs else 0.0,
        "eval_seconds": round(elapsed_s, 2),
    }


def main() -> None:
    memory_profile: dict[str, dict[str, float]] = {}

    from app.services import model_service

    memory_profile["after_import_lazy"] = get_process_memory_mb()

    # 1. News evaluation
    news_rows = load_split_rows(RESULTS_DIR / "news" / "splits_manifest.csv", "test")
    t0 = time.perf_counter()
    y_true, y_pred, confs = [], [], []
    for row in news_rows:
        pred = model_service.predict_text(row["text"], detection_type="news")
        y_true.append(int(row["label"]))
        y_pred.append(1 if pred["result"] == "FAKE" else 0)
        confs.append(float(pred["confidence"]))
    news_metrics = compute_metrics(y_true, y_pred, confs, time.perf_counter() - t0)
    memory_profile["after_news"] = get_process_memory_mb()
    print("NEWS_TEST_METRICS:", json.dumps(news_metrics))

    # 2. Image evaluation
    img_rows = load_split_rows(RESULTS_DIR / "image" / "splits_manifest.csv", "test")
    t0 = time.perf_counter()
    y_true, y_pred, confs = [], [], []
    for row in img_rows:
        pred = model_service.predict_image(Path(row["image_path"]).read_bytes())
        y_true.append(int(row["label"]))
        y_pred.append(1 if pred["result"] == "FAKE" else 0)
        confs.append(float(pred["confidence"]))
    image_metrics = compute_metrics(y_true, y_pred, confs, time.perf_counter() - t0)
    memory_profile["after_image"] = get_process_memory_mb()
    print("IMAGE_TEST_METRICS:", json.dumps(image_metrics))

    # 3. Audio evaluation
    aud_rows = load_split_rows(RESULTS_DIR / "audio" / "splits_manifest.csv", "test")
    t0 = time.perf_counter()
    y_true, y_pred, confs = [], [], []
    for row in aud_rows:
        p = Path(row["audio_path"])
        pred = model_service.predict_audio(p.read_bytes(), suffix=p.suffix.lower())
        y_true.append(int(row["label"]))
        y_pred.append(1 if pred["result"] == "FAKE" else 0)
        confs.append(float(pred["confidence"]))
    audio_metrics = compute_metrics(y_true, y_pred, confs, time.perf_counter() - t0)
    memory_profile["after_audio"] = get_process_memory_mb()
    print("AUDIO_TEST_METRICS:", json.dumps(audio_metrics))

    # 4. Video evaluation (test split + check val/000.mp4 explicitly)
    vid_rows = load_split_rows(RESULTS_DIR / "video" / "splits_manifest.csv", "test")
    t0 = time.perf_counter()
    y_true, y_pred, confs = [], [], []
    for row in vid_rows:
        p = Path(row["video_path"])
        pred = model_service.predict_video(p.read_bytes(), suffix=p.suffix.lower())
        y_true.append(int(row["label"]))
        y_pred.append(1 if pred["result"] == "FAKE" else 0)
        confs.append(float(pred["confidence"]))
    video_metrics = compute_metrics(y_true, y_pred, confs, time.perf_counter() - t0)

    # Investigate genuine sample 000.mp4 (in val split) after softmax fix
    sample_000 = PROJECT_ROOT / "ml_training" / "datasets" / "video" / "real" / "000.mp4"
    sample_000_pred = model_service.predict_video(sample_000.read_bytes(), suffix=".mp4")
    memory_profile["after_video"] = get_process_memory_mb()
    print("VIDEO_TEST_METRICS:", json.dumps(video_metrics))
    print("VIDEO_SAMPLE_000_VAL:", json.dumps(sample_000_pred))
    print("MEMORY_PROFILE:", json.dumps(memory_profile, indent=2))

    report_payload = {
        "news_test": news_metrics,
        "image_test": image_metrics,
        "audio_test": audio_metrics,
        "video_test": video_metrics,
        "video_val_sample_000": sample_000_pred,
        "memory_profile_mb": memory_profile,
    }
    out_path = BACKEND_DIR / "model_evaluation_results.json"
    out_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print("Saved evaluation JSON:", out_path)


if __name__ == "__main__":
    main()
