"""Shared dataset validation, cleaning, splitting, and modality preprocessing utilities."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomAdjustSharpness,
    RandomHorizontalFlip,
    RandomRotation,
    Resize,
    ToTensor,
)
from tqdm import tqdm

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from config import (  # noqa: E402
    AUDIO_DEFAULTS,
    LABEL2ID,
    VALID_AUDIO_EXTENSIONS,
    VALID_IMAGE_EXTENSIONS,
    VALID_VIDEO_EXTENSIONS,
    VIDEO_DEFAULTS,
)


class DatasetNotReadyError(FileNotFoundError):
    """Raised when an expected dataset folder or required CSV file is missing or empty."""


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 digest of a file for duplicate detection across splits."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def save_split_summary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    stats: Optional[Dict[str, int]] = None,
) -> Path:
    """Save train/val/test manifest CSV and JSON class-distribution summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(
        [train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")],
        ignore_index=True,
    )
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
            name: split_df["label_name"].value_counts().to_dict()
            for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "scan_stats": stats or {},
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path


# ==============================================================================
# 1. IMAGE PREPROCESSING (ViT: Train/Validation/Test -> Real/Fake)
# ==============================================================================

_IMAGE_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
_IMAGE_LABEL_ALIASES = {
    "real": "REAL",
    "original": "REAL",
    "authentic": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "deepfake": "FAKE",
    "manipulated": "FAKE",
    "synthetic": "FAKE",
    "1": "FAKE",
}


def is_valid_image(file_path: Path) -> bool:
    """Verify an image file can be opened and decoded as RGB."""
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
    """Scan `datasets/image/Train|Validation|Test/Real|Fake` (or flat `Real|Fake`)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise DatasetNotReadyError(f"Image dataset folder does not exist: {data_dir}")

    records: List[Dict[str, object]] = []
    seen_hashes = set()
    stats = {"total_scanned": 0, "skipped_unmapped_label": 0, "skipped_corrupt": 0, "skipped_duplicate": 0}

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            continue
        stats["total_scanned"] += 1
        rel_parts = file_path.relative_to(data_dir).parts
        if len(rel_parts) < 2:
            stats["skipped_unmapped_label"] += 1
            continue

        label_name = _IMAGE_LABEL_ALIASES.get(file_path.parent.name.strip().lower())
        if label_name is None:
            stats["skipped_unmapped_label"] += 1
            continue

        declared_split = ""
        for ancestor in rel_parts[:-2]:
            if ancestor.lower() in _IMAGE_SPLIT_ALIASES:
                declared_split = _IMAGE_SPLIT_ALIASES[ancestor.lower()]
                break

        if check_corruption and not is_valid_image(file_path):
            stats["skipped_corrupt"] += 1
            continue

        fhash = compute_file_sha256(file_path) if deduplicate else ""
        if deduplicate:
            if fhash in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(fhash)

        records.append(
            {
                "image_path": str(file_path.resolve()),
                "label_name": label_name,
                "label": LABEL2ID[label_name],
                "declared_split": declared_split,
                "sha256": fhash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise DatasetNotReadyError(
            f"No valid images found in {data_dir}. "
            "Place images inside Train/Real, Train/Fake, Validation/Real, Validation/Fake, Test/Real, Test/Fake."
        )
    return df, stats


def split_image_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use Train/Validation/Test folders when populated; otherwise stratified split."""
    if df["label"].nunique() < 2:
        raise ValueError("Image dataset must include both Real and Fake samples.")

    has_train = (df["declared_split"] == "train").any()
    has_val = (df["declared_split"] == "val").any()
    has_test = (df["declared_split"] == "test").any()

    if has_train and has_val and has_test:
        train_df = df[df["declared_split"] == "train"].copy()
        val_df = df[df["declared_split"] == "val"].copy()
        test_df = df[df["declared_split"] == "test"].copy()
    elif has_train and has_test:
        train_full = df[df["declared_split"] == "train"].copy()
        test_df = df[df["declared_split"] == "test"].copy()
        train_df, val_df = train_test_split(
            train_full,
            test_size=val_size / (1.0 - test_size),
            stratify=train_full["label"],
            random_state=seed,
        )
    else:
        train_val, test_df = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
        train_df, val_df = train_test_split(
            train_val,
            test_size=val_size / (1.0 - test_size),
            stratify=train_val["label"],
            random_state=seed,
        )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_vit_transforms(image_size: int, image_mean: List[float], image_std: List[float]):
    """Build train and eval transforms aligned with ViTImageProcessor normalization."""
    norm = Normalize(mean=image_mean, std=image_std)
    train_tf = Compose(
        [
            Resize((image_size, image_size)),
            RandomHorizontalFlip(p=0.5),
            RandomRotation(degrees=10),
            RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
            ToTensor(),
            norm,
        ]
    )
    eval_tf = Compose([Resize((image_size, image_size)), ToTensor(), norm])
    return train_tf, eval_tf


class ViTImageDataset(Dataset):
    """PyTorch Dataset returning transformed RGB tensors and binary labels."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        with Image.open(self.paths[idx]) as img:
            tensor = self.transform(img.convert("RGB"))
        return {"pixel_values": tensor, "labels": torch.tensor(self.labels[idx], dtype=torch.long)}


# ==============================================================================
# 2. VIDEO PREPROCESSING (Xception + LSTM: real/ & fake/)
# ==============================================================================

_VIDEO_LABEL_ALIASES = {
    "real": "REAL",
    "original": "REAL",
    "authentic": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "deepfake": "FAKE",
    "manipulated": "FAKE",
    "1": "FAKE",
}


def infer_video_source_id(video_path: Path) -> str:
    """Infer original clip/person ID so manipulated derivatives never leak across splits."""
    stem = video_path.stem
    ff_match = re.match(r"^(\d{3})_\d{3}", stem)
    if ff_match:
        return ff_match.group(1)
    dfd_match = re.match(r"^(\d{2})(?:_\d{2})?__", stem)
    if dfd_match:
        return dfd_match.group(1)
    return re.sub(r"(_fake|_real|_deepfake|_swapped)$", "", stem, flags=re.IGNORECASE)


def extract_uniform_video_frames(
    video_path: Path,
    frame_count: int = int(VIDEO_DEFAULTS["frame_count"]),
    frame_size: int = int(VIDEO_DEFAULTS["frame_size"]),
) -> Optional[np.ndarray]:
    """Extract `frame_count` uniformly spaced RGB frames resized to `frame_size x frame_size`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_size = (frame_size, frame_size)
    frames: List[np.ndarray] = []

    if total_frames > 0:
        for idx in np.linspace(0, max(total_frames - 1, 0), num=frame_count, dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA))
    else:
        raw: List[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw.append(cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA))
        if raw:
            frames = [raw[int(i)] for i in np.linspace(0, len(raw) - 1, num=frame_count, dtype=int)]

    cap.release()
    if not frames:
        return None

    while len(frames) < frame_count:
        frames.append(frames[-1].copy())
    return np.asarray(frames[:frame_count], dtype=np.uint8)


def scan_video_dataset(data_dir: Path, deduplicate: bool = True) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Scan `datasets/video/real` and `datasets/video/fake`."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise DatasetNotReadyError(f"Video dataset folder does not exist: {data_dir}")

    records: List[Dict[str, object]] = []
    seen_hashes = set()
    stats = {"total_scanned": 0, "skipped_unmapped": 0, "skipped_duplicate": 0}

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
            continue
        stats["total_scanned"] += 1
        rel_parts = file_path.relative_to(data_dir).parts

        label_name = None
        for part in reversed(rel_parts[:-1]):
            if part.lower() in _VIDEO_LABEL_ALIASES:
                label_name = _VIDEO_LABEL_ALIASES[part.lower()]
                break
        if label_name is None:
            stats["skipped_unmapped"] += 1
            continue

        fhash = compute_file_sha256(file_path) if deduplicate else ""
        if deduplicate:
            if fhash in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(fhash)

        records.append(
            {
                "video_path": str(file_path.resolve()),
                "label_name": label_name,
                "label": LABEL2ID[label_name],
                "source_id": infer_video_source_id(file_path),
                "sha256": fhash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise DatasetNotReadyError(
            f"No valid videos found in {data_dir}. Place video files inside real/ and fake/ folders."
        )
    if df["label"].nunique() < 2:
        raise ValueError("Video dataset must contain both real and fake videos.")
    return df, stats


def _group_or_stratified_split(df: pd.DataFrame, group_col: str, test_frac: float, seed: int):
    n_groups = df[group_col].nunique()
    n_splits = max(2, int(round(1.0 / max(test_frac, 0.05))))
    if n_splits <= n_groups < len(df):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            tr_idx, te_idx = next(sgkf.split(df, df["label"], groups=df[group_col]))
            a, b = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
            if a["label"].nunique() == 2 and b["label"].nunique() == 2:
                return a, b
        except ValueError:
            pass
    return train_test_split(df, test_size=test_frac, stratify=df["label"], random_state=seed)


def split_video_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split videos by `source_id` before extracting frames."""
    train_val, test_df = _group_or_stratified_split(df, "source_id", test_size, seed)
    train_df, val_df = _group_or_stratified_split(train_val, "source_id", val_size / (1.0 - test_size), seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def cache_video_frames(
    split_dfs: Dict[str, pd.DataFrame],
    cache_dir: Path,
    frame_count: int = int(VIDEO_DEFAULTS["frame_count"]),
    frame_size: int = int(VIDEO_DEFAULTS["frame_size"]),
    overwrite: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Extract and cache RGB frames to .npy files, skipping corrupt videos."""
    cache_dir = Path(cache_dir)
    cached: Dict[str, pd.DataFrame] = {}

    for split_name, df in split_dfs.items():
        rows = []
        failed = 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {split_name} frames"):
            vpath = Path(row["video_path"])
            uid = hashlib.md5(str(vpath).encode("utf-8")).hexdigest()[:12]
            npy_path = cache_dir / split_name / row["label_name"].lower() / f"{vpath.stem}_{uid}.npy"
            if overwrite or not npy_path.exists():
                frames = extract_uniform_video_frames(vpath, frame_count=frame_count, frame_size=frame_size)
                if frames is None:
                    failed += 1
                    continue
                npy_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(npy_path, frames)
            row_dict = row.to_dict()
            row_dict["frames_path"] = str(npy_path.resolve())
            row_dict["split"] = split_name
            rows.append(row_dict)
        if failed:
            print(f"[{split_name}] Skipped {failed} corrupt/unreadable videos.")
        cached[split_name] = pd.DataFrame(rows)
        if cached[split_name].empty:
            raise ValueError(f"All videos in '{split_name}' failed frame extraction.")
    return cached


def create_video_sequence_loader(
    df: pd.DataFrame,
    batch_size: int = 8,
    shuffle: bool = True,
    augment: bool = False,
    seed: int = 42,
):
    """Build a Keras PyDataset/Sequence streaming cached RGB frame tensors."""
    import tensorflow as tf

    class _VideoSeq(tf.keras.utils.Sequence):
        def __init__(self):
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

        def __getitem__(self, batch_idx: int):
            idxs = self.indices[batch_idx * self.batch_size : (batch_idx + 1) * self.batch_size]
            bx, by = [], []
            for idx in idxs:
                seq = np.load(self.paths[idx]).astype(np.float32)
                if self.augment:
                    if self.rng.random() < 0.5:
                        seq = seq[:, :, ::-1, :]
                    seq = np.clip(seq * self.rng.uniform(0.85, 1.15), 0.0, 255.0)
                bx.append(tf.keras.applications.xception.preprocess_input(seq))
                by.append(self.labels[idx])
            return np.asarray(bx, dtype=np.float32), tf.keras.utils.to_categorical(np.asarray(by), num_classes=2)

    return _VideoSeq()


# ==============================================================================
# 3. AUDIO PREPROCESSING (Wav2Vec2 Binary REAL/FAKE: real/ & fake/)
# ==============================================================================

_AUDIO_LABEL_ALIASES = {
    "real": "REAL",
    "bonafide": "REAL",
    "genuine": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "spoof": "FAKE",
    "deepfake": "FAKE",
    "1": "FAKE",
}


def load_audio_waveform(file_path: Path, target_sr: int = int(AUDIO_DEFAULTS["sample_rate"])) -> torch.Tensor:
    """Load audio as mono float32 tensor [1, T] resampled to `target_sr`."""
    file_path = Path(file_path)
    waveform: Optional[torch.Tensor] = None
    sr: Optional[int] = None
    try:
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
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


def pad_or_crop_waveform(waveform: torch.Tensor, num_samples: int, random_crop: bool = False) -> torch.Tensor:
    length = waveform.shape[1]
    if length < num_samples:
        repeat = math.ceil(num_samples / max(length, 1))
        waveform = waveform.repeat(1, repeat)[:, :num_samples]
    elif length > num_samples:
        start = random.randint(0, length - num_samples) if random_crop else (length - num_samples) // 2
        waveform = waveform[:, start : start + num_samples]
    return waveform


def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    return (waveform - waveform.mean(dim=-1, keepdim=True)) / (waveform.std(dim=-1, keepdim=True) + 1e-6)


def scan_audio_dataset(
    data_dir: Path,
    check_audio: bool = True,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Scan `datasets/audio/real` and `datasets/audio/fake`."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise DatasetNotReadyError(f"Audio dataset folder does not exist: {data_dir}")

    records: List[Dict[str, object]] = []
    seen_hashes = set()
    stats = {"total_scanned": 0, "skipped_unmapped": 0, "skipped_corrupt": 0, "skipped_duplicate": 0}

    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in VALID_AUDIO_EXTENSIONS:
            continue
        stats["total_scanned"] += 1
        rel_parts = file_path.relative_to(data_dir).parts

        label_name = None
        for part in reversed(rel_parts[:-1]):
            if part.lower() in _AUDIO_LABEL_ALIASES:
                label_name = _AUDIO_LABEL_ALIASES[part.lower()]
                break
        if label_name is None:
            stats["skipped_unmapped"] += 1
            continue

        if check_audio:
            try:
                load_audio_waveform(file_path)
            except Exception:
                stats["skipped_corrupt"] += 1
                continue

        fhash = compute_file_sha256(file_path) if deduplicate else ""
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
                "sha256": fhash,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise DatasetNotReadyError(
            f"No valid audio files found in {data_dir}. Place audio clips inside real/ and fake/ folders."
        )
    if df["label"].nunique() < 2:
        raise ValueError("Audio dataset must contain both real and fake audio clips.")
    return df, stats


def split_audio_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test_df = _group_or_stratified_split(df, "group_id", test_size, seed)
    train_df, val_df = _group_or_stratified_split(train_val, "group_id", val_size / (1.0 - test_size), seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


class BinaryAudioDataset(Dataset):
    """PyTorch Dataset returning normalized fixed-length waveforms and binary labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        sample_rate: int = int(AUDIO_DEFAULTS["sample_rate"]),
        duration_sec: float = float(AUDIO_DEFAULTS["duration_sec"]),
        is_train: bool = True,
    ):
        self.paths = df["audio_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration_sec)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        waveform = load_audio_waveform(Path(self.paths[idx]), target_sr=self.sample_rate)
        waveform = pad_or_crop_waveform(waveform, self.num_samples, random_crop=self.is_train)
        if self.is_train:
            if random.random() < 0.25:
                waveform = waveform + torch.randn_like(waveform) * 0.003
            if random.random() < 0.25:
                waveform = waveform * random.uniform(0.7, 1.3)
        waveform = normalize_waveform(waveform)
        return {"audio": waveform, "label": torch.tensor(self.labels[idx], dtype=torch.long)}


# ==============================================================================
# 4. NEWS PREPROCESSING (ISOT Fake.csv + True.csv)
# ==============================================================================

_REUTERS_DATELINE_RE = re.compile(r"^[A-Z][A-Z\s.,/()-]{1,40}\(\s*Reuters\s*\)\s*[-–—]?\s*", flags=re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_news_text(text: object, strip_datelines: bool = True) -> str:
    """Clean article text and optionally strip publisher datelines like `WASHINGTON (Reuters) -`."""
    s = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    s = s.strip()
    if strip_datelines:
        s = _REUTERS_DATELINE_RE.sub("", s)
    s = _URL_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def load_news_dataset(
    data_dir: Path,
    strip_datelines: bool = True,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load and validate `datasets/news/Fake.csv` and `datasets/news/True.csv`."""
    data_dir = Path(data_dir)
    fake_csv = data_dir / "Fake.csv"
    true_csv = data_dir / "True.csv"

    if not fake_csv.exists() or not true_csv.exists():
        missing = [str(p) for p in (fake_csv, true_csv) if not p.exists()]
        raise DatasetNotReadyError(
            f"Missing required news dataset file(s): {', '.join(missing)}. "
            "Place Fake.csv and True.csv inside ml_training/datasets/news/."
        )

    try:
        df_fake = pd.read_csv(fake_csv)
        df_true = pd.read_csv(true_csv)
    except Exception as exc:
        raise ValueError(f"Failed to read Fake.csv or True.csv in {data_dir}: {exc}") from exc

    if df_fake.empty or df_true.empty:
        raise DatasetNotReadyError("Fake.csv and True.csv must both contain non-empty rows.")

    df_fake = df_fake.copy()
    df_true = df_true.copy()
    df_fake["label_name"] = "FAKE"
    df_true["label_name"] = "REAL"

    combined = pd.concat([df_fake, df_true], ignore_index=True)
    if "text" not in combined.columns and "title" not in combined.columns:
        raise ValueError(f"Expected 'title' and/or 'text' columns in Fake.csv/True.csv, got: {list(combined.columns)}")

    titles = (
        combined["title"].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=False))
        if "title" in combined.columns
        else pd.Series([""] * len(combined), index=combined.index)
    )
    bodies = (
        combined["text"].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=strip_datelines))
        if "text" in combined.columns
        else pd.Series([""] * len(combined), index=combined.index)
    )

    out = pd.DataFrame(
        {
            "text": (titles + " " + bodies).str.strip(),
            "label_name": combined["label_name"],
            "label": combined["label_name"].map(LABEL2ID),
        }
    )
    initial_rows = len(out)
    out = out[out["text"].str.len() > 0].copy()
    non_empty = len(out)

    if deduplicate:
        out["text_hash"] = out["text"].apply(lambda t: hashlib.sha256(t.lower().encode("utf-8")).hexdigest())
        out = out.drop_duplicates(subset=["text_hash"]).drop(columns=["text_hash"])

    out = out.reset_index(drop=True)
    if out["label"].nunique() < 2:
        raise ValueError("News dataset must contain both REAL and FAKE articles.")

    stats = {
        "initial_rows": int(initial_rows),
        "dropped_empty": int(initial_rows - non_empty),
        "dropped_duplicates": int(non_empty - len(out)),
        "final_rows": int(len(out)),
    }
    return out, stats


def split_news_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split performed BEFORE TF-IDF fitting."""
    train_val, test_df = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    train_df, val_df = train_test_split(
        train_val,
        test_size=val_size / (1.0 - test_size),
        stratify=train_val["label"],
        random_state=seed,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
