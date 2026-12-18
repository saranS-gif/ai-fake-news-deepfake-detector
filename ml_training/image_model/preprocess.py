"""Dataset discovery, validation, splitting, and transforms for ViT image deepfake detection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomAdjustSharpness,
    RandomHorizontalFlip,
    RandomRotation,
    Resize,
    ToTensor,
)

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LABEL_NAMES = ["REAL", "FAKE"]
LABEL2ID = {"REAL": 0, "FAKE": 1}
ID2LABEL = {0: "REAL", 1: "FAKE"}

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "datasets" / "image"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "image"

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}

_LABEL_ALIASES = {
    "real": "REAL",
    "original": "REAL",
    "authentic": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "deepfake": "FAKE",
    "manipulated": "FAKE",
    "synthetic": "FAKE",
    "ai": "FAKE",
    "1": "FAKE",
}


def _normalize_label(folder_name: str) -> Optional[str]:
    """Map a folder name to canonical REAL or FAKE label."""
    return _LABEL_ALIASES.get(folder_name.strip().lower())


def _compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for duplicate detection."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_valid_image(file_path: Path) -> bool:
    """Verify that an image file can be opened and decoded as RGB."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            img.convert("RGB")
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def scan_image_dataset(
    data_dir: Path,
    check_corruption: bool = True,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Scan local Windows image folders into a validated DataFrame.

    Supports both:
    - Pre-split directories: <data_dir>/<Train|Validation|Test>/<Real|Fake>/*.*
    - Flat class directories: <data_dir>/<Real|Fake>/*.*
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Image dataset directory not found: {data_dir}. "
            "Place Real/ and Fake/ folders (or Train/Validation/Test splits) inside it."
        )

    records: List[Dict[str, object]] = []
    stats = {
        "total_scanned": 0,
        "skipped_unmapped_label": 0,
        "skipped_corrupt": 0,
        "skipped_duplicate": 0,
    }
    seen_hashes = set()

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            continue

        stats["total_scanned"] += 1
        rel_parts = file_path.relative_to(data_dir).parts
        if len(rel_parts) < 2:
            stats["skipped_unmapped_label"] += 1
            continue

        label_name = _normalize_label(file_path.parent.name)
        if label_name is None:
            stats["skipped_unmapped_label"] += 1
            continue

        declared_split = None
        for ancestor in rel_parts[:-2]:
            mapped_split = _SPLIT_ALIASES.get(ancestor.lower())
            if mapped_split:
                declared_split = mapped_split
                break

        if check_corruption and not _is_valid_image(file_path):
            stats["skipped_corrupt"] += 1
            continue

        file_hash = _compute_file_sha256(file_path) if deduplicate else ""
        if deduplicate:
            if file_hash in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(file_hash)

        records.append(
            {
                "image_path": str(file_path.resolve()),
                "label_name": label_name,
                "label": LABEL2ID[label_name],
                "declared_split": declared_split or "",
                "sha256": file_hash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(
            f"No valid labeled images found in {data_dir}. "
            "Expected subfolders named Real/ and Fake/ (or Train/Validation/Test containing Real/ and Fake/)."
        )
    return df, stats


def create_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    respect_existing_splits: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leakage-free stratified train, validation, and test DataFrames."""
    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both REAL and FAKE classes.")

    has_train = (df["declared_split"] == "train").any()
    has_val = (df["declared_split"] == "val").any()
    has_test = (df["declared_split"] == "test").any()

    if respect_existing_splits and has_train and has_test:
        train_df = df[df["declared_split"] == "train"].copy()
        test_df = df[df["declared_split"] == "test"].copy()
        if has_val:
            val_df = df[df["declared_split"] == "val"].copy()
        else:
            train_df, val_df = train_test_split(
                train_df,
                test_size=val_size / (1.0 - test_size),
                stratify=train_df["label"],
                random_state=seed,
            )
    else:
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df["label"],
            random_state=seed,
        )
        relative_val = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=relative_val,
            stratify=train_val_df["label"],
            random_state=seed,
        )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_vit_transforms(image_size: int, image_mean: List[float], image_std: List[float]):
    """Create training and evaluation torchvision transforms matching ViTImageProcessor."""
    normalize = Normalize(mean=image_mean, std=image_std)
    train_tf = Compose(
        [
            Resize((image_size, image_size)),
            RandomHorizontalFlip(p=0.5),
            RandomRotation(degrees=10),
            RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
            ToTensor(),
            normalize,
        ]
    )
    eval_tf = Compose(
        [
            Resize((image_size, image_size)),
            ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def save_split_manifests(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    stats: Optional[Dict[str, int]] = None,
) -> Path:
    """Persist train/val/test manifests and dataset summary to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_out = train_df.assign(split="train")
    val_out = val_df.assign(split="val")
    test_out = test_df.assign(split="test")
    combined = pd.concat([train_out, val_out, test_out], ignore_index=True)

    manifest_path = output_dir / "splits_manifest.csv"
    combined.to_csv(manifest_path, index=False)

    summary = {
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "total": int(len(combined)),
        },
        "class_distribution": {
            split_name: split_df["label_name"].value_counts().to_dict()
            for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "scan_stats": stats or {},
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and split image deepfake dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Local dataset directory.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Where to save manifests.")
    parser.add_argument("--val-size", type=float, default=0.15, help="Validation fraction if unsplit.")
    parser.add_argument("--test-size", type=float, default=0.15, help="Test fraction if unsplit.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-corruption-check", action="store_true", help="Skip decoding every image.")
    parser.add_argument("--no-dedup", action="store_true", help="Skip SHA-256 duplicate removal.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, stats = scan_image_dataset(
        args.data_dir,
        check_corruption=not args.no_corruption_check,
        deduplicate=not args.no_dedup,
    )
    train_df, val_df, test_df = create_splits(
        df,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    manifest_path = save_split_manifests(train_df, val_df, test_df, args.output_dir, stats=stats)
    print(f"Saved split manifest to: {manifest_path}")
    print(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
    print("Scan stats:", stats)


if __name__ == "__main__":
    main()
