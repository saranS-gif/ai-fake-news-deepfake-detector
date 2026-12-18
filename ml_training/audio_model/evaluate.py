"""Wav2Vec2-based binary REAL/FAKE audio classifier model definition and evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib_cache")
os.environ.setdefault("USE_TF", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Config, Wav2Vec2Model

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from audio_model.preprocess import (  # noqa: E402
    BinaryAudioDataset,
    DEFAULT_DURATION_SEC,
    DEFAULT_SAMPLE_RATE,
    ID2LABEL,
    LABEL_NAMES,
)

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "audio_model"
DEFAULT_RESULTS_DIR = ML_ROOT / "results" / "audio"


class BinaryWav2Vec2Classifier(nn.Module):
    """Wav2Vec2 encoder + attention pooling + projection MLP + binary REAL/FAKE head."""

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        embedding_dim: int = 64,
        freeze_backbone: bool = False,
        from_pretrained: bool = True,
        backbone_config: Optional[Wav2Vec2Config] = None,
    ):
        super().__init__()
        if from_pretrained:
            self.backbone = Wav2Vec2Model.from_pretrained(model_name)
        else:
            cfg = backbone_config or Wav2Vec2Config()
            self.backbone = Wav2Vec2Model(cfg)

        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()

        if hasattr(self.backbone, "feature_extractor") and hasattr(self.backbone.feature_extractor, "_freeze_parameters"):
            self.backbone.feature_extractor._freeze_parameters()

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, 2)

    def attention_pool(self, features: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attention(features), dim=1)
        return torch.sum(features * weights, dim=1)

    def forward(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input waveform shape: [B, 1, T]
        x = waveform.squeeze(1)
        attention_mask = torch.ones(x.shape, dtype=torch.long, device=x.device)
        outputs = self.backbone(x, attention_mask=attention_mask)
        pooled = self.attention_pool(outputs.last_hidden_state)
        emb = F.normalize(self.projection(pooled), dim=1)
        logits = self.classifier(emb)
        return logits, emb


def compute_eer(y_true: np.ndarray, fake_scores: np.ndarray) -> Optional[float]:
    """Compute Equal Error Rate (EER) from binary labels (0=REAL, 1=FAKE) and P(FAKE)."""
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, fake_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def load_saved_audio_model(model_dir: Path, device: Optional[torch.device] = None):
    """Load saved BinaryWav2Vec2Classifier checkpoint and preprocessing config."""
    model_dir = Path(model_dir)
    config_path = model_dir / "model_config.json"
    weights_path = model_dir / "best_model.pt"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Expected model_config.json and best_model.pt inside {model_dir}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone_cfg = Wav2Vec2Config(**cfg["wav2vec2_config"]) if "wav2vec2_config" in cfg else None
    model = BinaryWav2Vec2Classifier(
        model_name=cfg.get("model_name", "facebook/wav2vec2-base"),
        embedding_dim=int(cfg.get("embedding_dim", 64)),
        freeze_backbone=False,
        from_pretrained=(backbone_cfg is None),
        backbone_config=backbone_cfg,
    ).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, cfg, device


def evaluate_audio_model(
    model: BinaryWav2Vec2Classifier,
    split_df: pd.DataFrame,
    results_dir: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    duration_sec: float = DEFAULT_DURATION_SEC,
    batch_size: int = 8,
    split_name: str = "test",
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Evaluate a BinaryWav2Vec2Classifier on a split DataFrame and save metrics/plots."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = next(model.parameters()).device

    dataset = BinaryAudioDataset(split_df, sample_rate=sample_rate, duration_sec=duration_sec, is_train=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in loader:
            audio = batch["audio"].to(device)
            logits, _ = model(audio)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(batch["label"].numpy().tolist())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.argmax(probs_arr, axis=1)
    fake_probs = probs_arr[:, 1]

    roc_auc = float(roc_auc_score(y_true, fake_probs)) if len(np.unique(y_true)) == 2 else None
    eer = compute_eer(y_true, fake_probs)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "split": split_name,
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "eer": eer,
        "confusion_matrix": cm.tolist(),
        "labels": LABEL_NAMES,
    }

    (results_dir / f"{split_name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).transpose().to_csv(results_dir / f"{split_name}_classification_report.csv")
    plot_confusion_matrix(
        cm,
        LABEL_NAMES,
        results_dir / f"{split_name}_confusion_matrix.png",
        title=f"Audio Wav2Vec2 Confusion Matrix ({split_name})",
    )

    pred_df = split_df.copy().reset_index(drop=True)
    pred_df["pred_label"] = y_pred
    pred_df["pred_name"] = [ID2LABEL[int(p)] for p in y_pred]
    pred_df["prob_real"] = probs_arr[:, 0]
    pred_df["prob_fake"] = probs_arr[:, 1]
    pred_df.to_csv(results_dir / f"{split_name}_predictions.csv", index=False)

    return metrics, pred_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved Wav2Vec2 binary REAL/FAKE audio model.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RESULTS_DIR / "splits_manifest.csv")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Audio split manifest not found: {args.manifest}. Run preprocess.py or train.py first.")
    manifest_df = pd.read_csv(args.manifest)
    split_df = manifest_df[manifest_df["split"] == args.split].reset_index(drop=True)
    if split_df.empty:
        raise ValueError(f"No rows found for split='{args.split}' in {args.manifest}.")

    model, cfg, device = load_saved_audio_model(args.model_dir)
    metrics, _ = evaluate_audio_model(
        model=model,
        split_df=split_df,
        results_dir=args.results_dir,
        sample_rate=int(cfg.get("sample_rate", DEFAULT_SAMPLE_RATE)),
        duration_sec=float(cfg.get("duration_sec", DEFAULT_DURATION_SEC)),
        batch_size=args.batch_size,
        split_name=args.split,
        device=device,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
