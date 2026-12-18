"""Train Wav2Vec2 binary REAL/FAKE audio detector using datasets/audio/{real,fake}."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Wav2Vec2Config, Wav2Vec2Model

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import (  # noqa: E402
    AUDIO_DATASET_DIR,
    AUDIO_DEFAULTS,
    AUDIO_MODEL_DIR,
    AUDIO_RESULTS_DIR,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    ID2LABEL,
    LABEL2ID,
    set_global_seed,
)
from utils.evaluation import evaluate_predictions  # noqa: E402
from utils.preprocessing import (  # noqa: E402
    BinaryAudioDataset,
    DatasetNotReadyError,
    save_split_summary,
    scan_audio_dataset,
    split_audio_dataset,
)


class BinaryWav2Vec2Classifier(nn.Module):
    """Wav2Vec2 encoder + attention pooling + projection MLP + binary REAL/FAKE head."""

    def __init__(
        self,
        model_name: str = str(AUDIO_DEFAULTS["backbone"]),
        embedding_dim: int = int(AUDIO_DEFAULTS["embedding_dim"]),
        freeze_backbone: bool = False,
        from_pretrained: bool = True,
        backbone_config: Optional[Wav2Vec2Config] = None,
    ):
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(model_name) if from_pretrained else Wav2Vec2Model(backbone_config or Wav2Vec2Config())
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()
        if hasattr(self.backbone, "feature_extractor") and hasattr(self.backbone.feature_extractor, "_freeze_parameters"):
            self.backbone.feature_extractor._freeze_parameters()
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        hidden = self.backbone.config.hidden_size
        self.attention = nn.Sequential(nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, 1))
        self.projection = nn.Sequential(nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, embedding_dim))
        self.classifier = nn.Linear(embedding_dim, 2)

    def forward(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = waveform.squeeze(1)
        mask = torch.ones(x.shape, dtype=torch.long, device=x.device)
        features = self.backbone(x, attention_mask=mask).last_hidden_state
        weights = torch.softmax(self.attention(features), dim=1)
        pooled = torch.sum(features * weights, dim=1)
        emb = F.normalize(self.projection(pooled), dim=1)
        return self.classifier(emb), emb


def parse_args() -> argparse.Namespace:
    gpu = torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="Train Wav2Vec2 binary REAL/FAKE audio classifier.")
    parser.add_argument("--data-dir", type=Path, default=AUDIO_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=AUDIO_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=AUDIO_RESULTS_DIR)
    parser.add_argument("--model-name", type=str, default=str(AUDIO_DEFAULTS["backbone"]))
    parser.add_argument("--embedding-dim", type=int, default=int(AUDIO_DEFAULTS["embedding_dim"]))
    parser.add_argument("--sample-rate", type=int, default=int(AUDIO_DEFAULTS["sample_rate"]))
    parser.add_argument("--duration-sec", type=float, default=float(AUDIO_DEFAULTS["duration_sec"]))
    parser.add_argument("--epochs", type=int, default=int(AUDIO_DEFAULTS["epochs"]))
    parser.add_argument("--batch-size", type=int, default=16 if gpu else 4)
    parser.add_argument("--lr", type=float, default=float(AUDIO_DEFAULTS["lr"]))
    parser.add_argument("--weight-decay", type=float, default=float(AUDIO_DEFAULTS["weight_decay"]))
    parser.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--no-audio-check", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    return parser.parse_args()


def _eval_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(batch["audio"].to(device))
            labels = batch["label"].to(device)
            total_loss += float(criterion(logits, labels).item())
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
            targets.extend(labels.cpu().numpy().tolist())
    return total_loss / max(len(loader), 1), float(f1_score(targets, preds, average="macro", zero_division=0))


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Audio Wav2Vec2] Device: {device.type} | Data dir: {args.data_dir}")

    try:
        df, stats = scan_audio_dataset(args.data_dir, check_audio=not args.no_audio_check, deduplicate=not args.no_dedup)
        train_df, val_df, test_df = split_audio_dataset(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    except (DatasetNotReadyError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    if args.max_samples:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        val_df = val_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(args.max_samples).reset_index(drop=True)

    save_split_summary(train_df, val_df, test_df, args.results_dir, stats=stats)

    train_loader = DataLoader(BinaryAudioDataset(train_df, args.sample_rate, args.duration_sec, is_train=True), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(BinaryAudioDataset(val_df, args.sample_rate, args.duration_sec, is_train=False), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(BinaryAudioDataset(test_df, args.sample_rate, args.duration_sec, is_train=False), batch_size=args.batch_size, shuffle=False)

    model = BinaryWav2Vec2Classifier(args.model_name, args.embedding_dim, freeze_backbone=args.freeze_backbone).to(device)

    y_train = train_df["label"].to_numpy()
    cls_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.output_dir / str(AUDIO_DEFAULTS["weights_filename"])
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(batch["audio"].to(device))
                loss = criterion(logits, batch["label"].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        val_loss, val_f1 = _eval_loader(model, val_loader, criterion, device)
        print(f"Epoch {epoch}: train_loss={running_loss / max(len(train_loader), 1):.4f} | val_loss={val_loss:.4f} | val_f1={val_f1:.4f}")
        if val_f1 >= best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), weights_path)

    (args.output_dir / "model_config.json").write_text(
        json.dumps(
            {
                "model_name": args.model_name,
                "embedding_dim": args.embedding_dim,
                "sample_rate": args.sample_rate,
                "duration_sec": args.duration_sec,
                "id2label": ID2LABEL,
                "label2id": LABEL2ID,
                "wav2vec2_config": model.backbone.config.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in test_loader:
            logits, _ = model(batch["audio"].to(device))
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

    evaluate_predictions(
        y_true=test_df["label"].to_numpy(),
        probs=np.concatenate(all_probs, axis=0),
        df=test_df,
        results_dir=args.results_dir,
        prefix="audio_test",
        title="Audio Wav2Vec2 Confusion Matrix (Test)",
        include_eer=True,
    )
    print(f"[Audio Wav2Vec2] Saved trained model to {weights_path}")


if __name__ == "__main__":
    main()
