"""Train a Wav2Vec2-based binary REAL/FAKE audio deepfake detection model."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from audio_model.evaluate import BinaryWav2Vec2Classifier, evaluate_audio_model  # noqa: E402
from audio_model.preprocess import (  # noqa: E402
    BinaryAudioDataset,
    DEFAULT_DATA_DIR,
    DEFAULT_DURATION_SEC,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLE_RATE,
    ID2LABEL,
    LABEL2ID,
    create_audio_splits,
    save_audio_manifests,
    scan_audio_dataset,
)

DEFAULT_MODEL_DIR = ML_ROOT / "saved_models" / "audio_model"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    default_bs = 16 if torch.cuda.is_available() else 4
    parser = argparse.ArgumentParser(description="Train Wav2Vec2 binary REAL/FAKE audio classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--metadata-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--model-name", type=str, default="facebook/wav2vec2-base")
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--duration-sec", type=float, default=DEFAULT_DURATION_SEC)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=default_bs)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze Wav2Vec2 encoder for faster CPU training.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap per split for quick smoke runs.")
    parser.add_argument("--no-audio-check", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    return parser.parse_args()


def _validate_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            audio = batch["audio"].to(device)
            labels = batch["label"].to(device)
            logits, _ = model(audio)
            loss = criterion(logits, labels)
            total_loss += float(loss.item())
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
            targets.extend(labels.cpu().numpy().tolist())
    avg_loss = total_loss / max(len(loader), 1)
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    return avg_loss, macro_f1


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device.type} | batch_size={args.batch_size}")

    df, scan_stats = scan_audio_dataset(
        args.data_dir,
        metadata_file=args.metadata_file,
        check_audio=not args.no_audio_check,
        deduplicate=not args.no_dedup,
    )
    train_df, val_df, test_df = create_audio_splits(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)

    if args.max_samples:
        train_df = train_df.head(args.max_samples).reset_index(drop=True)
        val_df = val_df.head(args.max_samples).reset_index(drop=True)
        test_df = test_df.head(args.max_samples).reset_index(drop=True)

    save_audio_manifests(train_df, val_df, test_df, args.results_dir, stats=scan_stats)

    train_ds = BinaryAudioDataset(train_df, sample_rate=args.sample_rate, duration_sec=args.duration_sec, is_train=True)
    val_ds = BinaryAudioDataset(val_df, sample_rate=args.sample_rate, duration_sec=args.duration_sec, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = BinaryWav2Vec2Classifier(
        model_name=args.model_name,
        embedding_dim=args.embedding_dim,
        freeze_backbone=args.freeze_backbone,
        from_pretrained=True,
    ).to(device)

    y_train = train_df["label"].astype(int).to_numpy()
    classes = np.unique(y_train)
    cls_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    weight_tensor = torch.ones(2, dtype=torch.float32, device=device)
    for c, w in zip(classes, cls_weights):
        weight_tensor[int(c)] = float(w)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = args.output_dir / "best_model.pt"

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            audio = batch["audio"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(audio)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_f1 = _validate_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1_macro": val_f1})
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_f1_macro={val_f1:.4f}")

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_weights_path)
            print(f"Saved best checkpoint -> {best_weights_path}")

    config_payload = {
        "model_name": args.model_name,
        "embedding_dim": args.embedding_dim,
        "sample_rate": args.sample_rate,
        "duration_sec": args.duration_sec,
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "wav2vec2_config": model.backbone.config.to_dict(),
    }
    (args.output_dir / "model_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    (args.results_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    test_metrics, _ = evaluate_audio_model(
        model=model,
        split_df=test_df,
        results_dir=args.results_dir,
        sample_rate=args.sample_rate,
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        split_name="test",
        device=device,
    )
    print("Unseen Test Metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
