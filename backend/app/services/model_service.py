"""Central ML model loading and inference service for FastAPI."""

from __future__ import annotations

import io
import json
import logging
import math
import os
import pickle
import re
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any, Optional, TypedDict

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_cache"))

import cv2
import librosa
import numpy as np
import soundfile as sf
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from PIL import Image, UnidentifiedImageError
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    Wav2Vec2Config,
    Wav2Vec2Model,
)

from app.config import ML_MODELS_DIR
from app.services.model_storage import ensure_models_available

logger = logging.getLogger(__name__)

NEWS_MODEL_PATH = ML_MODELS_DIR / "news_model" / "tfidf_logreg_pipeline.pkl"
NEWS_CONFIG_PATH = ML_MODELS_DIR / "news_model" / "model_config.json"
IMAGE_MODEL_DIR = ML_MODELS_DIR / "image_model"
AUDIO_MODEL_DIR = ML_MODELS_DIR / "audio_model"
VIDEO_MODEL_PATH = ML_MODELS_DIR / "video_model" / "video_xception_lstm.keras"
VIDEO_CONFIG_PATH = ML_MODELS_DIR / "video_model" / "model_config.json"

DEFAULT_ID2LABEL = {0: "REAL", 1: "FAKE"}

_REUTERS_DATELINE_RE = re.compile(
    r"^[A-Z][A-Z\s.,/()-]{1,40}\(\s*Reuters\s*\)\s*[-–—]?\s*",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_MESSAGES = {
    ("image", "FAKE"): "Deepfake image detected",
    ("image", "REAL"): "Authentic image detected",
    ("video", "FAKE"): "Deepfake video detected",
    ("video", "REAL"): "Authentic video detected",
    ("audio", "FAKE"): "AI-generated audio detected",
    ("audio", "REAL"): "Authentic audio detected",
    ("text", "FAKE"): "Fake news detected",
    ("text", "REAL"): "Real news detected",
    ("news", "FAKE"): "Fake news detected",
    ("news", "REAL"): "Real news detected",
}


class ModelUnavailableError(RuntimeError):
    """Raised when a required ML model artifact cannot be loaded."""


class CorruptMediaError(ValueError):
    """Raised when uploaded media bytes cannot be decoded."""


class Prediction(TypedDict):
    result: str
    confidence: float
    message: str


class BinaryWav2Vec2Classifier(nn.Module):
    """Wav2Vec2 encoder + attention pooling + projection MLP + binary REAL/FAKE head."""

    def __init__(self, backbone_config: Wav2Vec2Config, embedding_dim: int = 64):
        super().__init__()
        self.backbone = Wav2Vec2Model(backbone_config)
        hidden = self.backbone.config.hidden_size
        self.attention = nn.Sequential(nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, 1))
        self.projection = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, 2)

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = waveform.squeeze(1)
        mask = torch.ones(x.shape, dtype=torch.long, device=x.device)
        features = self.backbone(x, attention_mask=mask).last_hidden_state
        weights = torch.softmax(self.attention(features), dim=1)
        pooled = torch.sum(features * weights, dim=1)
        emb = F.normalize(self.projection(pooled), dim=1)
        return self.classifier(emb), emb


_load_lock = Lock()
_video_infer_lock = Lock()

_news_bundle: Optional[dict[str, Any]] = None
_image_bundle: Optional[dict[str, Any]] = None
_audio_bundle: Optional[dict[str, Any]] = None
_video_bundle: Optional[dict[str, Any]] = None
_model_errors: dict[str, Optional[str]] = {
    "news": None,
    "image": None,
    "audio": None,
    "video": None,
}


def _clean_news_text(text: str, strip_datelines: bool = True) -> str:
    cleaned = text.strip()
    if strip_datelines:
        cleaned = _REUTERS_DATELINE_RE.sub("", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _format_message(detection_type: str, label: str) -> str:
    return _MESSAGES.get((detection_type, label), f"{label} content detected")


def _load_news_model() -> dict[str, Any]:
    global _news_bundle
    if _news_bundle is not None:
        return _news_bundle
    with _load_lock:
        if _news_bundle is not None:
            return _news_bundle
        if not NEWS_MODEL_PATH.exists():
            raise ModelUnavailableError(f"News model artifact missing: {NEWS_MODEL_PATH}")
        with NEWS_MODEL_PATH.open("rb") as handle:
            pipeline = pickle.load(handle)
        cfg = json.loads(NEWS_CONFIG_PATH.read_text(encoding="utf-8")) if NEWS_CONFIG_PATH.exists() else {}
        _news_bundle = {
            "pipeline": pipeline,
            "strip_datelines": bool(cfg.get("strip_datelines", True)),
        }
        _model_errors["news"] = None
        logger.info("Loaded Fake News model from %s", NEWS_MODEL_PATH)
        return _news_bundle


def _load_image_model() -> dict[str, Any]:
    global _image_bundle
    if _image_bundle is not None:
        return _image_bundle
    with _load_lock:
        if _image_bundle is not None:
            return _image_bundle
        if not (IMAGE_MODEL_DIR / "config.json").exists():
            raise ModelUnavailableError(f"Image model directory missing: {IMAGE_MODEL_DIR}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = ViTImageProcessor.from_pretrained(str(IMAGE_MODEL_DIR), local_files_only=True)
        model = ViTForImageClassification.from_pretrained(str(IMAGE_MODEL_DIR), local_files_only=True).to(device)
        model.eval()
        _image_bundle = {"model": model, "processor": processor, "device": device}
        _model_errors["image"] = None
        logger.info("Loaded Image ViT model from %s on %s", IMAGE_MODEL_DIR, device.type)
        return _image_bundle


def _load_audio_model() -> dict[str, Any]:
    global _audio_bundle
    if _audio_bundle is not None:
        return _audio_bundle
    with _load_lock:
        if _audio_bundle is not None:
            return _audio_bundle
        weights_path = AUDIO_MODEL_DIR / "best_model.pt"
        cfg_path = AUDIO_MODEL_DIR / "model_config.json"
        if not weights_path.exists() or not cfg_path.exists():
            raise ModelUnavailableError(f"Audio model artifacts missing in {AUDIO_MODEL_DIR}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone_cfg = Wav2Vec2Config(**cfg["wav2vec2_config"])
        model = BinaryWav2Vec2Classifier(
            backbone_config=backbone_cfg,
            embedding_dim=int(cfg.get("embedding_dim", 64)),
        ).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        model.eval()
        _audio_bundle = {
            "model": model,
            "device": device,
            "sample_rate": int(cfg.get("sample_rate", 16000)),
            "duration_sec": float(cfg.get("duration_sec", 4.0)),
        }
        _model_errors["audio"] = None
        logger.info("Loaded Audio Wav2Vec2 model from %s on %s", weights_path, device.type)
        return _audio_bundle


def _load_video_model() -> dict[str, Any]:
    global _video_bundle
    if _video_bundle is not None:
        return _video_bundle
    with _load_lock:
        if _video_bundle is not None:
            return _video_bundle
        if not VIDEO_MODEL_PATH.exists():
            raise ModelUnavailableError(f"Video model artifact missing: {VIDEO_MODEL_PATH}")
        model = tf.keras.models.load_model(str(VIDEO_MODEL_PATH), compile=False)
        cfg = json.loads(VIDEO_CONFIG_PATH.read_text(encoding="utf-8")) if VIDEO_CONFIG_PATH.exists() else {}
        _video_bundle = {
            "model": model,
            "frame_count": int(cfg.get("frame_count", 10)),
            "frame_size": int(cfg.get("frame_size", 128)),
        }
        _model_errors["video"] = None
        logger.info("Loaded Video Xception+LSTM model from %s", VIDEO_MODEL_PATH)
        return _video_bundle


def load_all_models() -> dict[str, bool]:
    """Ensure model artifacts exist in ML_MODELS_DIR and preload all four trained models once at startup."""
    sync_result = ensure_models_available(ML_MODELS_DIR)
    if sync_result.get("error"):
        logger.error("Model storage sync reported an error: %s", sync_result["error"])

    loaders = {
        "news": _load_news_model,
        "image": _load_image_model,
        "audio": _load_audio_model,
        "video": _load_video_model,
    }
    status: dict[str, bool] = {}
    for name, loader in loaders.items():
        try:
            loader()
            status[name] = True
        except Exception as exc:
            _model_errors[name] = str(exc)
            status[name] = False
            logger.exception("Failed to load %s model at startup: %s", name, exc)
    return status


def get_model_status() -> dict[str, dict[str, Any]]:
    """Return non-sensitive readiness status for all four modalities."""
    loaded_map = {
        "news": _news_bundle is not None,
        "image": _image_bundle is not None,
        "audio": _audio_bundle is not None,
        "video": _video_bundle is not None,
    }
    return {
        name: {"loaded": loaded, "error": _model_errors.get(name)}
        for name, loaded in loaded_map.items()
    }


def predict_text(text: str, *, detection_type: str = "text") -> Prediction:
    """Classify news text (title and/or article content) as REAL or FAKE."""
    if not text or not text.strip():
        raise CorruptMediaError("News text must not be empty")
    try:
        bundle = _load_news_model()
    except Exception as exc:
        raise ModelUnavailableError("Fake news model could not be loaded") from exc

    cleaned = _clean_news_text(text, strip_datelines=bundle["strip_datelines"])
    if not cleaned:
        raise CorruptMediaError("News text contains no usable tokens after cleaning")

    probs = bundle["pipeline"].predict_proba([cleaned])[0]
    pred_id = int(np.argmax(probs))
    label = DEFAULT_ID2LABEL[pred_id]
    confidence = float(probs[pred_id])
    return {
        "result": label,
        "confidence": confidence,
        "message": _format_message(detection_type, label),
    }


def predict_news(
    *,
    title: Optional[str] = None,
    content: Optional[str] = None,
    text: Optional[str] = None,
) -> Prediction:
    """Classify news combining optional title and article content."""
    parts = [p.strip() for p in (title, content, text) if isinstance(p, str) and p.strip()]
    combined = " ".join(parts).strip()
    return predict_text(combined, detection_type="news")


def predict_image(image_data: bytes) -> Prediction:
    """Classify uploaded image bytes as REAL or FAKE using the trained ViT model."""
    if not image_data:
        raise CorruptMediaError("Uploaded image file is empty")
    try:
        with Image.open(io.BytesIO(image_data)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_data)) as img:
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptMediaError("Corrupted or unreadable image file") from exc

    try:
        bundle = _load_image_model()
    except Exception as exc:
        raise ModelUnavailableError("Image model could not be loaded") from exc

    inputs = bundle["processor"](images=rgb, return_tensors="pt")
    inputs = {k: v.to(bundle["device"]) for k, v in inputs.items()}
    with torch.no_grad():
        logits = bundle["model"](**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    pred_id = int(np.argmax(probs))
    id2label = getattr(bundle["model"].config, "id2label", None) or DEFAULT_ID2LABEL
    label = str(id2label.get(pred_id, id2label.get(str(pred_id), DEFAULT_ID2LABEL[pred_id]))).upper()
    return {
        "result": label,
        "confidence": float(probs[pred_id]),
        "message": _format_message("image", label),
    }


def _decode_audio_bytes(audio_data: bytes, target_sr: int, suffix: str = ".wav") -> torch.Tensor:
    if not audio_data:
        raise CorruptMediaError("Uploaded audio file is empty")

    waveform: Optional[torch.Tensor] = None
    sr: Optional[int] = None

    try:
        data, sr = sf.read(io.BytesIO(audio_data), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T.copy())
    except Exception:
        tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp_path = Path(tmp_file.name)
        try:
            tmp_file.write(audio_data)
            tmp_file.close()
            try:
                waveform, sr = torchaudio.load(str(tmp_path))
                waveform = waveform.float()
            except Exception:
                y, sr = librosa.load(str(tmp_path), sr=target_sr, mono=True)
                waveform = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0)
        except Exception as exc:
            raise CorruptMediaError("Corrupted or unsupported audio file") from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    if waveform is None or waveform.numel() == 0:
        raise CorruptMediaError("Audio file contains no samples")
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr is not None and sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform


def predict_audio(audio_data: bytes, suffix: str = ".wav") -> Prediction:
    """Classify uploaded audio bytes as REAL or FAKE using the trained Wav2Vec2 model."""
    try:
        bundle = _load_audio_model()
    except Exception as exc:
        raise ModelUnavailableError("Audio model could not be loaded") from exc

    target_sr = bundle["sample_rate"]
    num_samples = int(target_sr * bundle["duration_sec"])
    waveform = _decode_audio_bytes(audio_data, target_sr=target_sr, suffix=suffix)

    length = waveform.shape[1]
    if length < num_samples:
        repeat = math.ceil(num_samples / max(length, 1))
        waveform = waveform.repeat(1, repeat)[:, :num_samples]
    elif length > num_samples:
        start = (length - num_samples) // 2
        waveform = waveform[:, start : start + num_samples]

    waveform = (waveform - waveform.mean(dim=-1, keepdim=True)) / (waveform.std(dim=-1, keepdim=True) + 1e-6)
    batch = waveform.unsqueeze(0).to(bundle["device"])

    with torch.no_grad():
        logits, _ = bundle["model"](batch)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    pred_id = int(np.argmax(probs))
    label = DEFAULT_ID2LABEL[pred_id]
    return {
        "result": label,
        "confidence": float(probs[pred_id]),
        "message": _format_message("audio", label),
    }


def _extract_video_frames_from_bytes(
    video_data: bytes,
    frame_count: int,
    frame_size: int,
    suffix: str = ".mp4",
) -> np.ndarray:
    if not video_data:
        raise CorruptMediaError("Uploaded video file is empty")

    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(video_data)
        tmp_file.close()

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            cap.release()
            raise CorruptMediaError("Corrupted or unreadable video file")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        output_size = (frame_size, frame_size)
        frames: list[np.ndarray] = []

        if total_frames > 0:
            for idx in np.linspace(0, max(total_frames - 1, 0), num=frame_count, dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA))
        else:
            raw: list[np.ndarray] = []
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
            raise CorruptMediaError("Video file contains zero readable frames")

        while len(frames) < frame_count:
            frames.append(frames[-1].copy())
        return np.asarray(frames[:frame_count], dtype=np.uint8)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def predict_video(video_data: bytes, suffix: str = ".mp4") -> Prediction:
    """Classify uploaded video bytes as REAL or FAKE using the trained Xception+LSTM model."""
    try:
        bundle = _load_video_model()
    except Exception as exc:
        raise ModelUnavailableError("Video model could not be loaded") from exc

    frames = _extract_video_frames_from_bytes(
        video_data,
        frame_count=bundle["frame_count"],
        frame_size=bundle["frame_size"],
        suffix=suffix,
    )
    batch = tf.keras.applications.xception.preprocess_input(
        np.expand_dims(frames.astype(np.float32), axis=0)
    )
    with _video_infer_lock:
        probs = bundle["model"](batch, training=False).numpy()[0]

    pred_id = int(np.argmax(probs))
    label = DEFAULT_ID2LABEL[pred_id]
    return {
        "result": label,
        "confidence": float(probs[pred_id]),
        "message": _format_message("video", label),
    }
