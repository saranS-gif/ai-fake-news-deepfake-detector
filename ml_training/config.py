"""Central configuration for paths, hyperparameters, labels, and hardware defaults."""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

# Keep Matplotlib cache writable on restricted/Windows environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

# Root paths
ML_ROOT: Path = Path(__file__).resolve().parent
DATASETS_DIR: Path = ML_ROOT / "datasets"
MODELS_DIR: Path = ML_ROOT / "models"
RESULTS_DIR: Path = ML_ROOT / "results"

# Dataset paths
IMAGE_DATASET_DIR: Path = DATASETS_DIR / "image"
IMAGE_TRAIN_DIR: Path = IMAGE_DATASET_DIR / "Train"
IMAGE_VAL_DIR: Path = IMAGE_DATASET_DIR / "Validation"
IMAGE_TEST_DIR: Path = IMAGE_DATASET_DIR / "Test"

VIDEO_DATASET_DIR: Path = DATASETS_DIR / "video"
VIDEO_REAL_DIR: Path = VIDEO_DATASET_DIR / "real"
VIDEO_FAKE_DIR: Path = VIDEO_DATASET_DIR / "fake"

AUDIO_DATASET_DIR: Path = DATASETS_DIR / "audio"
AUDIO_REAL_DIR: Path = AUDIO_DATASET_DIR / "real"
AUDIO_FAKE_DIR: Path = AUDIO_DATASET_DIR / "fake"

NEWS_DATASET_DIR: Path = DATASETS_DIR / "news"
NEWS_FAKE_CSV: Path = NEWS_DATASET_DIR / "Fake.csv"
NEWS_TRUE_CSV: Path = NEWS_DATASET_DIR / "True.csv"

# Model output directories (under ml_training/models/)
IMAGE_MODEL_DIR: Path = MODELS_DIR / "image_model"
VIDEO_MODEL_DIR: Path = MODELS_DIR / "video_model"
AUDIO_MODEL_DIR: Path = MODELS_DIR / "audio_model"
NEWS_MODEL_DIR: Path = MODELS_DIR / "news_model"

# Evaluation output directories (under ml_training/results/)
IMAGE_RESULTS_DIR: Path = RESULTS_DIR / "image"
VIDEO_RESULTS_DIR: Path = RESULTS_DIR / "video"
AUDIO_RESULTS_DIR: Path = RESULTS_DIR / "audio"
NEWS_RESULTS_DIR: Path = RESULTS_DIR / "news"

# Canonical binary labels across all four modalities
LABEL_NAMES = ["REAL", "FAKE"]
LABEL2ID = {"REAL": 0, "FAKE": 1}
ID2LABEL = {0: "REAL", 1: "FAKE"}

# Reproducibility & splitting
DEFAULT_SEED: int = 42
DEFAULT_VAL_SIZE: float = 0.15
DEFAULT_TEST_SIZE: float = 0.15

# Modality hyperparameters
IMAGE_DEFAULTS = {
    "backbone": "google/vit-base-patch16-224-in21k",
    "epochs": 3,
    "lr": 2e-5,
    "weight_decay": 0.02,
    "warmup_ratio": 0.1,
}

VIDEO_DEFAULTS = {
    "frame_count": 10,
    "frame_size": 128,
    "lstm_units": 128,
    "warmup_epochs": 8,
    "fine_tune_epochs": 12,
    "lr": 1e-4,
    "fine_tune_lr": 1e-5,
    "model_filename": "video_xception_lstm.keras",
}

AUDIO_DEFAULTS = {
    "backbone": "facebook/wav2vec2-base",
    "embedding_dim": 64,
    "sample_rate": 16000,
    "duration_sec": 4.0,
    "epochs": 6,
    "lr": 2e-5,
    "weight_decay": 1e-4,
    "weights_filename": "best_model.pt",
}

NEWS_DEFAULTS = {
    "max_features": 25000,
    "transformer_backbone": "distilbert-base-uncased",
    "epochs": 2,
    "max_length": 256,
    "lr": 2e-5,
    "pipeline_filename": "tfidf_logreg_pipeline.pkl",
}

# Supported file extensions
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
VALID_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set deterministic seeds for Python, NumPy, and optional PyTorch/TensorFlow."""
    import numpy as np

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    if os.environ.get("USE_TF", "1") != "0":
        try:
            import tensorflow as tf

            tf.random.set_seed(seed)
        except Exception:
            pass
