"""Video dataset scanning, source-aware splitting, frame caching, and Keras Sequence loader."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tqdm import tqdm

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from video_model.extract_frames import (  # noqa: E402
    DEFAULT_FRAME_COUNT,
    DEFAULT_FRAME_SIZE,
    VALID_VIDEO_EXTENSIONS,
    extract_and_cache_video,
)

LABEL_NAMES = ["REAL", "FAKE"]
LABEL2ID = {"REAL": 0, "FAKE": 1}
ID2LABEL = {0: "REAL", 1: "FAKE"}

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "datasets" / "video"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "video"

_LABEL_ALIASES = {
    "real": "REAL",
    "original": "REAL",
    "dfd_original": "REAL",
    "authentic": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "deepfake": "FAKE",
    "manipulated": "FAKE",
    "dfd_manipulated": "FAKE",
    "1": "FAKE",
}

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


def infer_source_id(video_path: Path) -> str:
    """Infer original source video ID to prevent frame/clip leakage across splits.

    Handles common deepfake dataset conventions:
    - FaceForensics++ pairs like `000_003.mp4` -> `000`
    - DFD pairs like `01_02__outside_talking__XYZ.mp4` -> `01`
    - Fallback: normalized stem without common fake suffixes
    """
    stem = video_path.stem
    ff_match = re.match(r"^(\d{3})_\d{3}", stem)
    if ff_match:
        return ff_match.group(1)

    dfd_match = re.match(r"^(\d{2})(?:_\d{2})?__", stem)
    if dfd_match:
        return dfd_match.group(1)

    cleaned = re.sub(r"(_fake|_real|_deepfake|_swapped)$", "", stem, flags=re.IGNORECASE)
    return cleaned


def _compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_video_dataset(
    data_dir: Path,
    metadata_csv: Optional[Path] = None,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Discover local videos and assign REAL=0 / FAKE=1 labels and source IDs."""
    data_dir = Path(data_dir)
    if metadata_csv is not None and Path(metadata_csv).exists():
        meta = pd.read_csv(metadata_csv)
        required = {"video_path", "label"}
        if not required.issubset(set(meta.columns)):
            raise ValueError(f"Metadata CSV must contain columns: {sorted(required)}")
        records = []
        seen = set()
        for _, row in meta.iterrows():
            vpath = Path(str(row["video_path"]))
            if not vpath.is_absolute():
                vpath = (data_dir / vpath).resolve()
            if not vpath.exists() or vpath.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
                continue
            label_name = _LABEL_ALIASES.get(str(row["label"]).strip().lower())
            if label_name is None:
                continue
            fhash = _compute_file_sha256(vpath) if deduplicate else ""
            if deduplicate and fhash in seen:
                continue
            seen.add(fhash)
            source_id = str(row["source_id"]) if "source_id" in meta.columns and pd.notna(row["source_id"]) else infer_source_id(vpath)
            records.append(
                {
                    "video_path": str(vpath),
                    "label_name": label_name,
                    "label": LABEL2ID[label_name],
                    "source_id": source_id,
                    "declared_split": str(row.get("split", "")).lower() if pd.notna(row.get("split", "")) else "",
                    "sha256": fhash,
                }
            )
        df = pd.DataFrame(records)
        if df.empty:
            raise ValueError(f"No valid videos loaded from metadata CSV: {metadata_csv}")
        return df, {"total_scanned": len(meta), "valid_videos": len(df)}

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Video dataset directory not found: {data_dir}. Place real/ and fake/ folders inside it."
        )

    records = []
    seen_hashes = set()
    stats = {"total_scanned": 0, "skipped_unmapped": 0, "skipped_duplicate": 0}

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
            continue
        stats["total_scanned"] += 1
        rel_parts = file_path.relative_to(data_dir).parts

        label_name = None
        for part in reversed(rel_parts[:-1]):
            mapped = _LABEL_ALIASES.get(part.lower())
            if mapped:
                label_name = mapped
                break
        if label_name is None:
            stats["skipped_unmapped"] += 1
            continue

        declared_split = ""
        for part in rel_parts[:-1]:
            if part.lower() in _SPLIT_ALIASES:
                declared_split = _SPLIT_ALIASES[part.lower()]
                break

        file_hash = _compute_file_sha256(file_path) if deduplicate else ""
        if deduplicate:
            if file_hash in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(file_hash)

        records.append(
            {
                "video_path": str(file_path.resolve()),
                "label_name": label_name,
                "label": LABEL2ID[label_name],
                "source_id": infer_source_id(file_path),
                "declared_split": declared_split,
                "sha256": file_hash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(
            f"No valid videos found in {data_dir}. Expected real/ and fake/ subdirectories with video files."
        )
    return df, stats


def split_by_source(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split videos by `source_id` before frame extraction to prevent source leakage."""
    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both REAL and FAKE videos.")

    if (df["declared_split"] == "train").any() and (df["declared_split"] == "test").any():
        train_df = df[df["declared_split"] == "train"].copy()
        test_df = df[df["declared_split"] == "test"].copy()
        if (df["declared_split"] == "val").any():
            val_df = df[df["declared_split"] == "val"].copy()
        else:
            train_df, val_df = _group_or_stratified_split(train_df, test_frac=val_size / (1.0 - test_size), seed=seed)
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

    train_val_df, test_df = _group_or_stratified_split(df, test_frac=test_size, seed=seed)
    rel_val = val_size / (1.0 - test_size)
    train_df, val_df = _group_or_stratified_split(train_val_df, test_frac=rel_val, seed=seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _group_or_stratified_split(
    df: pd.DataFrame,
    test_frac: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n_groups = df["source_id"].nunique()
    n_splits = max(2, int(round(1.0 / max(test_frac, 0.05))))
    if n_groups >= n_splits and n_groups < len(df):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["source_id"]))
            part_a = df.iloc[train_idx].copy()
            part_b = df.iloc[test_idx].copy()
            if part_a["label"].nunique() == 2 and part_b["label"].nunique() == 2:
                return part_a, part_b
        except ValueError:
            pass

    part_a, part_b = train_test_split(
        df,
        test_size=test_frac,
        stratify=df["label"],
        random_state=seed,
    )
    return part_a, part_b


def cache_split_frames(
    split_dfs: Dict[str, pd.DataFrame],
    cache_dir: Path,
    frame_count: int = DEFAULT_FRAME_COUNT,
    output_size: Tuple[int, int] = DEFAULT_FRAME_SIZE,
    overwrite: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Extract and cache RGB frames to .npy files for each split, dropping corrupt videos."""
    cache_dir = Path(cache_dir)
    updated: Dict[str, pd.DataFrame] = {}

    for split_name, df in split_dfs.items():
        kept_rows = []
        failed = 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {split_name} frames"):
            video_path = Path(row["video_path"])
            uid = hashlib.md5(str(video_path).encode("utf-8")).hexdigest()[:12]
            npy_path = cache_dir / split_name / row["label_name"].lower() / f"{video_path.stem}_{uid}.npy"
            ok = extract_and_cache_video(
                video_path=video_path,
                cache_path=npy_path,
                frame_count=frame_count,
                output_size=output_size,
                overwrite=overwrite,
            )
            if ok:
                row_dict = row.to_dict()
                row_dict["frames_path"] = str(npy_path.resolve())
                row_dict["split"] = split_name
                kept_rows.append(row_dict)
            else:
                failed += 1
        if failed:
            print(f"[{split_name}] Skipped {failed} unreadable/corrupt videos.")
        updated[split_name] = pd.DataFrame(kept_rows)
        if updated[split_name].empty:
            raise ValueError(f"No readable videos remained in split '{split_name}'.")
    return updated


class VideoSequenceDataset(tf.keras.utils.Sequence):
    """Memory-efficient Keras Sequence reading cached RGB frame tensors from disk."""

    def __init__(
        self,
        df: pd.DataFrame,
        batch_size: int = 8,
        shuffle: bool = True,
        augment: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.paths = df["frames_path"].tolist()
        self.labels = df["label"].astype(int).to_numpy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.paths))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.paths) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def _augment_sequence(self, seq: np.ndarray) -> np.ndarray:
        """Apply consistent sequence-level horizontal flip and mild brightness jitter."""
        out = seq.astype(np.float32)
        if self.rng.random() < 0.5:
            out = out[:, :, ::-1, :]
        brightness_factor = self.rng.uniform(0.85, 1.15)
        out = np.clip(out * brightness_factor, 0.0, 255.0)
        return out

    def __getitem__(self, batch_idx: int):
        batch_indices = self.indices[batch_idx * self.batch_size : (batch_idx + 1) * self.batch_size]
        batch_x = []
        batch_y = []
        for idx in batch_indices:
            frames = np.load(self.paths[idx])  # uint8 RGB [T, H, W, 3]
            if self.augment:
                frames = self._augment_sequence(frames)
            else:
                frames = frames.astype(np.float32)
            # Xception expects RGB scaled to [-1, 1]
            frames = tf.keras.applications.xception.preprocess_input(frames)
            batch_x.append(frames)
            batch_y.append(self.labels[idx])

        x_arr = np.asarray(batch_x, dtype=np.float32)
        y_arr = tf.keras.utils.to_categorical(np.asarray(batch_y, dtype=np.int32), num_classes=2)
        return x_arr, y_arr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split videos by source and extract 10 RGB frames per clip.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_RESULTS_DIR / "cached_frames")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--frame-count", type=int, default=DEFAULT_FRAME_COUNT)
    parser.add_argument("--frame-size", type=int, default=128)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, stats = scan_video_dataset(args.data_dir, metadata_csv=args.metadata_csv)
    train_df, val_df, test_df = split_by_source(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    cached = cache_split_frames(
        {"train": train_df, "val": val_df, "test": test_df},
        cache_dir=args.cache_dir,
        frame_count=args.frame_count,
        output_size=(args.frame_size, args.frame_size),
        overwrite=args.overwrite,
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.concat([cached["train"], cached["val"], cached["test"]], ignore_index=True)
    manifest_path = args.results_dir / "splits_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary = {
        "scan_stats": stats,
        "counts": {k: int(len(v)) for k, v in cached.items()},
        "class_distribution": {k: v["label_name"].value_counts().to_dict() for k, v in cached.items()},
    }
    (args.results_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved video manifest to: {manifest_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
