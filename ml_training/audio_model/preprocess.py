"""Audio dataset discovery, validation, splitting, and waveform preprocessing for REAL/FAKE detection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset

VALID_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
LABEL_NAMES = ["REAL", "FAKE"]
LABEL2ID = {"REAL": 0, "FAKE": 1}
ID2LABEL = {0: "REAL", 1: "FAKE"}

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_DURATION_SEC = 4.0

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "datasets" / "audio"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "audio"

_LABEL_ALIASES = {
    "real": "REAL",
    "bonafide": "REAL",
    "genuine": "REAL",
    "human": "REAL",
    "authentic": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "spoof": "FAKE",
    "deepfake": "FAKE",
    "synthetic": "FAKE",
    "ai": "FAKE",
    "1": "FAKE",
}

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "dev": "val",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "eval": "test",
    "test": "test",
    "testing": "test",
}


def load_waveform(
    file_path: Path,
    target_sr: int = DEFAULT_SAMPLE_RATE,
) -> torch.Tensor:
    """Load an audio file as a mono float32 tensor [1, T] resampled to `target_sr`.

    Uses soundfile first for clean WAV/FLAC/OGG loading on Windows, then falls back
    to torchaudio and librosa for compressed formats (MP3/M4A).
    """
    file_path = Path(file_path)
    waveform: Optional[torch.Tensor] = None
    sr: Optional[int] = None

    try:
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
        # soundfile returns [T, C] -> transpose to [C, T]
        waveform = torch.from_numpy(data.T.copy())
    except Exception:
        try:
            waveform, sr = torchaudio.load(str(file_path))
            waveform = waveform.float()
        except Exception:
            y, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
            waveform = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0)

    if waveform.numel() == 0:
        raise ValueError(f"Empty audio file: {file_path}")

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr is not None and sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    return waveform


def pad_or_crop_waveform(
    waveform: torch.Tensor,
    num_samples: int,
    random_crop: bool = False,
) -> torch.Tensor:
    """Circularly pad short clips or crop long clips to `num_samples`."""
    length = waveform.shape[1]
    if length < num_samples:
        repeat = math.ceil(num_samples / max(length, 1))
        waveform = waveform.repeat(1, repeat)[:, :num_samples]
    elif length > num_samples:
        if random_crop:
            start = random.randint(0, length - num_samples)
        else:
            start = (length - num_samples) // 2
        waveform = waveform[:, start : start + num_samples]
    return waveform


def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Zero-mean unit-variance utterance normalization suitable for Wav2Vec2."""
    mean = waveform.mean(dim=-1, keepdim=True)
    std = waveform.std(dim=-1, keepdim=True)
    return (waveform - mean) / (std + 1e-6)


class WaveformAugmentations:
    """Lightweight training-only waveform augmentations preserving fixed length."""

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE, num_samples: int = 64000):
        self.sample_rate = sample_rate
        self.num_samples = num_samples
        self.noise_scale = 0.003
        self.max_mask_time = int(0.15 * sample_rate)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.25:
            waveform = waveform + torch.randn_like(waveform) * self.noise_scale
        if random.random() < 0.25:
            waveform = waveform * random.uniform(0.7, 1.3)
        if random.random() < 0.25 and waveform.shape[1] > self.max_mask_time:
            mask_size = random.randint(int(0.02 * self.sample_rate), self.max_mask_time)
            start = random.randint(0, waveform.shape[1] - mask_size)
            waveform = waveform.clone()
            waveform[:, start : start + mask_size] = 0.0
        return pad_or_crop_waveform(waveform, self.num_samples, random_crop=False)


class BinaryAudioDataset(Dataset):
    """PyTorch Dataset returning normalized fixed-length waveforms and binary REAL/FAKE labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        duration_sec: float = DEFAULT_DURATION_SEC,
        is_train: bool = True,
    ):
        self.paths = df["audio_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration_sec)
        self.is_train = is_train
        self.augmenter = WaveformAugmentations(sample_rate, self.num_samples) if is_train else None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        waveform = load_waveform(Path(self.paths[idx]), target_sr=self.sample_rate)
        waveform = pad_or_crop_waveform(waveform, self.num_samples, random_crop=self.is_train)
        if self.augmenter is not None:
            waveform = self.augmenter(waveform)
        waveform = normalize_waveform(waveform)
        return {
            "audio": waveform,
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def _compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_from_metadata(
    data_dir: Path,
    metadata_file: Path,
    check_audio: bool,
    deduplicate: bool,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    sep = "\t" if metadata_file.suffix.lower() in {".tsv", ".txt"} else ","
    meta = pd.read_csv(metadata_file, sep=sep)
    lower_cols = {c.lower(): c for c in meta.columns}

    path_col = lower_cols.get("audio_path") or lower_cols.get("file_path") or lower_cols.get("path") or lower_cols.get("filename")
    label_col = lower_cols.get("label") or lower_cols.get("target") or lower_cols.get("class")
    if path_col is None or label_col is None:
        raise ValueError(
            f"Metadata file {metadata_file} must include path and label columns "
            "(e.g. audio_path,label with REAL/FAKE or bonafide/spoof values)."
        )

    group_col = lower_cols.get("speaker_id") or lower_cols.get("group_id") or lower_cols.get("source_id")
    split_col = lower_cols.get("split")

    records = []
    seen_hashes = set()
    stats = {"total_rows": len(meta), "skipped_missing_or_corrupt": 0, "skipped_unmapped_label": 0, "skipped_duplicate": 0}

    for _, row in meta.iterrows():
        raw_path = Path(str(row[path_col]))
        apath = raw_path if raw_path.is_absolute() else (data_dir / raw_path).resolve()
        if not apath.exists() or apath.suffix.lower() not in VALID_AUDIO_EXTENSIONS:
            stats["skipped_missing_or_corrupt"] += 1
            continue

        label_name = _LABEL_ALIASES.get(str(row[label_col]).strip().lower())
        if label_name is None:
            stats["skipped_unmapped_label"] += 1
            continue

        if check_audio:
            try:
                load_waveform(apath)
            except Exception:
                stats["skipped_missing_or_corrupt"] += 1
                continue

        fhash = _compute_file_sha256(apath) if deduplicate else ""
        if deduplicate:
            if fhash in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(fhash)

        records.append(
            {
                "audio_path": str(apath),
                "label_name": label_name,
                "label": LABEL2ID[label_name],
                "group_id": str(row[group_col]) if group_col and pd.notna(row[group_col]) else apath.stem,
                "declared_split": _SPLIT_ALIASES.get(str(row[split_col]).strip().lower(), "") if split_col and pd.notna(row[split_col]) else "",
                "sha256": fhash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No valid audio samples loaded from {metadata_file}.")
    return df, stats


def scan_audio_dataset(
    data_dir: Path,
    metadata_file: Optional[Path] = None,
    check_audio: bool = True,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Scan local Windows audio folders or metadata file for binary REAL vs FAKE labels."""
    data_dir = Path(data_dir)
    if metadata_file is not None:
        return _load_from_metadata(data_dir, Path(metadata_file), check_audio=check_audio, deduplicate=deduplicate)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Audio dataset directory not found: {data_dir}. "
            "Place real/ (bonafide) and fake/ (spoof) folders inside it, or pass --metadata-file."
        )

    records = []
    seen_hashes = set()
    stats = {"total_scanned": 0, "skipped_unmapped_label": 0, "skipped_corrupt": 0, "skipped_duplicate": 0}

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_AUDIO_EXTENSIONS:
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
            stats["skipped_unmapped_label"] += 1
            continue

        declared_split = ""
        for part in rel_parts[:-1]:
            if part.lower() in _SPLIT_ALIASES:
                declared_split = _SPLIT_ALIASES[part.lower()]
                break

        if check_audio:
            try:
                load_waveform(file_path)
            except Exception:
                stats["skipped_corrupt"] += 1
                continue

        fhash = _compute_file_sha256(file_path) if deduplicate else ""
        if deduplicate:
            if fhash in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(fhash)

        records.append(
            {
                "audio_path": str(file_path.resolve()),
                "label_name": label_name,
                "label": LABEL2ID[label_name],
                "group_id": file_path.stem,
                "declared_split": declared_split,
                "sha256": fhash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(
            f"No valid REAL/FAKE audio samples found in {data_dir}. "
            "Expected real/ (or bonafide/) and fake/ (or spoof/) folders, or a metadata CSV."
        )
    if df["label"].nunique() < 2:
        present = df["label_name"].unique().tolist()
        raise ValueError(
            f"Audio dataset only contains {present}. Binary REAL/FAKE classification requires both REAL and FAKE audio."
        )
    return df, stats


def create_audio_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leakage-free stratified (or group-stratified) train/val/test splits."""
    if (df["declared_split"] == "train").any() and (df["declared_split"] == "test").any():
        train_df = df[df["declared_split"] == "train"].copy()
        test_df = df[df["declared_split"] == "test"].copy()
        if (df["declared_split"] == "val").any():
            val_df = df[df["declared_split"] == "val"].copy()
        else:
            train_df, val_df = _split_df(train_df, val_size / (1.0 - test_size), seed)
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

    train_val_df, test_df = _split_df(df, test_size, seed)
    train_df, val_df = _split_df(train_val_df, val_size / (1.0 - test_size), seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _split_df(df: pd.DataFrame, test_frac: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n_groups = df["group_id"].nunique()
    n_splits = max(2, int(round(1.0 / max(test_frac, 0.05))))
    if n_groups >= n_splits and n_groups < len(df):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["group_id"]))
            part_a = df.iloc[train_idx].copy()
            part_b = df.iloc[test_idx].copy()
            if part_a["label"].nunique() == 2 and part_b["label"].nunique() == 2:
                return part_a, part_b
        except ValueError:
            pass
    return train_test_split(df, test_size=test_frac, stratify=df["label"], random_state=seed)


def save_audio_manifests(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    stats: Optional[Dict[str, int]] = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.concat(
        [train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")],
        ignore_index=True,
    )
    manifest_path = output_dir / "splits_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary = {
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "total": int(len(manifest)),
        },
        "class_distribution": {
            name: split_df["label_name"].value_counts().to_dict()
            for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "scan_stats": stats or {},
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and split binary REAL/FAKE audio dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--metadata-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-audio-check", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, stats = scan_audio_dataset(
        args.data_dir,
        metadata_file=args.metadata_file,
        check_audio=not args.no_audio_check,
        deduplicate=not args.no_dedup,
    )
    train_df, val_df, test_df = create_audio_splits(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    manifest_path = save_audio_manifests(train_df, val_df, test_df, args.output_dir, stats=stats)
    print(f"Saved audio manifest to: {manifest_path}")
    print(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
    print("Scan stats:", stats)


if __name__ == "__main__":
    main()
