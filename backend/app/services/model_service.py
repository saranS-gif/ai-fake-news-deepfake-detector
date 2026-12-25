
"""Central ML model loading and inference service for FastAPI.

Models:
- News: TF-IDF + Logistic Regression pipeline
- Image: Hugging Face ViT binary classifier
- Audio: Wav2Vec2 + attention pooling + projection + binary classifier
- Video: Xception + LSTM Keras classifier

Models are loaded lazily to reduce startup memory usage.
"""

from __future__ import annotations

import gc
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

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "matplotlib_cache"),
)
os.environ.setdefault(
    "KERAS_HOME",
    str(Path(tempfile.gettempdir()) / "keras_cache"),
)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Prevent Hugging Face transformers from eagerly importing TensorFlow (~400 MB) at startup
os.environ.setdefault("USE_TF", "0")

import numpy as np

from app.config import ALLOW_HEAVY_MODELS, ML_MODELS_DIR
from app.services.model_storage import ensure_model_available


def _get_tf():
    """Import TensorFlow lazily so non-video requests avoid its ~400 MB startup footprint."""
    import tensorflow as tf

    return tf


def _get_cv2():
    """Import OpenCV lazily so News/Audio/Image requests avoid importing cv2."""
    import cv2

    return cv2


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model paths
# ---------------------------------------------------------------------------

NEWS_MODEL_PATH = (
    ML_MODELS_DIR / "news_model" / "tfidf_logreg_pipeline.pkl"
)

NEWS_CONFIG_PATH = (
    ML_MODELS_DIR / "news_model" / "model_config.json"
)

IMAGE_MODEL_DIR = ML_MODELS_DIR / "image_model"

IMAGE_CONFIG_PATH = (
    IMAGE_MODEL_DIR / "model_config.json"
)

AUDIO_MODEL_DIR = ML_MODELS_DIR / "audio_model"

AUDIO_WEIGHTS_PATH = (
    AUDIO_MODEL_DIR / "best_model.pt"
)

AUDIO_CONFIG_PATH = (
    AUDIO_MODEL_DIR / "model_config.json"
)

VIDEO_MODEL_PATH = (
    ML_MODELS_DIR / "video_model" / "video_xception_lstm.keras"
)

VIDEO_CONFIG_PATH = (
    ML_MODELS_DIR / "video_model" / "model_config.json"
)


DEFAULT_ID2LABEL = {
    0: "REAL",
    1: "FAKE",
}


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_REUTERS_DATELINE_RE = re.compile(
    r"^[A-Z][A-Z\s.,/()-]{1,40}\s+\(Reuters\)\s*[-–—]?\s*",
    flags=re.IGNORECASE,
)

_URL_RE = re.compile(
    r"https?://\S+|www\.\S+",
    flags=re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Exceptions and response schema
# ---------------------------------------------------------------------------

class ModelUnavailableError(RuntimeError):
    """Raised when a required ML model artifact cannot be loaded."""


class CorruptMediaError(ValueError):
    """Raised when uploaded media bytes cannot be decoded."""


class Prediction(TypedDict):
    result: str
    confidence: float
    message: str


# ---------------------------------------------------------------------------
# Audio model architecture (lazy factory to avoid importing torch/transformers at startup)
# ---------------------------------------------------------------------------

_audio_classifier_cls: Optional[type[Any]] = None


def _get_audio_classifier_cls() -> type[Any]:
    """Lazily define BinaryWav2Vec2Classifier so startup skips torch/transformers."""
    global _audio_classifier_cls
    if _audio_classifier_cls is not None:
        return _audio_classifier_cls

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    class BinaryWav2Vec2Classifier(nn.Module):
        """Wav2Vec2 encoder with attention pooling and binary classification."""

        def __init__(
            self,
            backbone_config: Wav2Vec2Config,
            embedding_dim: int = 64,
        ):
            super().__init__()

            self.backbone = Wav2Vec2Model(backbone_config)

            hidden = self.backbone.config.hidden_size

            self.attention = nn.Sequential(
                nn.Linear(hidden, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )

            self.projection = nn.Sequential(
                nn.Linear(hidden, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, embedding_dim),
            )

            self.classifier = nn.Linear(embedding_dim, 2)

        def forward(
            self,
            waveform: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:

            # Expected input: [batch, 1, samples] or [batch, samples]
            if waveform.ndim == 3:
                waveform = waveform.squeeze(1)

            if waveform.ndim != 2:
                raise ValueError(
                    f"Expected audio tensor with 2 dimensions, got {waveform.shape}"
                )

            attention_mask = torch.ones(
                waveform.shape,
                dtype=torch.long,
                device=waveform.device,
            )

            features = self.backbone(
                waveform,
                attention_mask=attention_mask,
            ).last_hidden_state

            weights = torch.softmax(
                self.attention(features),
                dim=1,
            )

            pooled = torch.sum(
                features * weights,
                dim=1,
            )

            embedding = F.normalize(
                self.projection(pooled),
                dim=1,
            )

            logits = self.classifier(embedding)

            return logits, embedding

    _audio_classifier_cls = BinaryWav2Vec2Classifier
    return _audio_classifier_cls


def __getattr__(name: str) -> Any:
    if name == "BinaryWav2Vec2Classifier":
        return _get_audio_classifier_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Global model state
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

_HEAVY_MODELS = {"image", "audio", "video"}


def _ensure_heavy_model_enabled(model_name: str) -> None:
    """Block heavy multimodal inference cleanly on memory-capped Render Free hosting."""
    if model_name in _HEAVY_MODELS and not ALLOW_HEAVY_MODELS:
        raise ModelUnavailableError(
            f"{model_name.capitalize()} detection is unavailable on the 512 MB Render Free tier; "
            "News detection remains active. Upgrade hosting memory or set ALLOW_HEAVY_MODELS=true."
        )


def _read_json_config(path: Path) -> dict[str, Any]:
    """Read a model config file safely."""

    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

    except Exception as exc:
        raise ModelUnavailableError(
            f"Invalid model config file: {path}"
        ) from exc

    if not isinstance(data, dict):
        raise ModelUnavailableError(
            f"Model config must contain a JSON object: {path}"
        )

    return data


def _ensure_model_artifacts(model_name: str) -> None:
    """Prepare only the requested model's artifacts."""

    try:
        result = ensure_model_available(
            model_name,
            ML_MODELS_DIR,
        )

        if not isinstance(result, dict):
            raise ModelUnavailableError(
                f"Invalid model storage response for {model_name}"
            )

        if result.get("status") != "ready":
            details = (
                result.get("error")
                or result.get("missing")
                or result
            )

            raise ModelUnavailableError(
                f"Unable to prepare {model_name} model artifacts: {details}"
            )

        logger.info(
            "Artifacts for %s model are available",
            model_name,
        )

    except ModelUnavailableError:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to prepare %s model artifacts",
            model_name,
        )

        raise ModelUnavailableError(
            f"Unable to prepare {model_name} model artifacts"
        ) from exc


def _normalize_label(value: Any) -> str:
    """Normalize common binary classifier labels."""

    label = str(value).strip().upper()

    if label in {
        "REAL",
        "TRUE",
        "AUTHENTIC",
        "GENUINE",
        "0",
    }:
        return "REAL"

    if label in {
        "FAKE",
        "FALSE",
        "DEEPFAKE",
        "SYNTHETIC",
        "AI",
        "1",
    }:
        return "FAKE"

    return label


def _get_label(
    pred_id: int,
    id2label: Optional[dict[Any, Any]] = None,
) -> str:
    """Get a label from a model config or fallback mapping."""

    mapping = id2label or DEFAULT_ID2LABEL

    label = mapping.get(
        pred_id,
        mapping.get(str(pred_id)),
    )

    if label is None:
        label = DEFAULT_ID2LABEL.get(pred_id, "UNKNOWN")

    return _normalize_label(label)


def _format_message(
    detection_type: str,
    label: str,
) -> str:
    return _MESSAGES.get(
        (detection_type, label),
        f"{label} content detected",
    )


def _make_prediction(
    detection_type: str,
    label: str,
    confidence: float,
) -> Prediction:

    label = _normalize_label(label)

    return {
        "result": label,
        "confidence": float(
            np.clip(confidence, 0.0, 1.0)
        ),
        "message": _format_message(
            detection_type,
            label,
        ),
    }


def _load_torch_weights(
    weights_path: Path,
    device: Any,
) -> dict[str, Any]:
    """Load PyTorch checkpoint with compatibility handling."""
    import torch

    try:
        checkpoint = torch.load(
            weights_path,
            map_location=device,
            weights_only=True,
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            weights_path,
            map_location=device,
        )

    if not isinstance(checkpoint, dict):
        raise ModelUnavailableError(
            "Audio checkpoint is not a state dictionary"
        )

    # Support common checkpoint wrappers.
    for key in (
        "state_dict",
        "model_state_dict",
        "model",
    ):
        if key in checkpoint and isinstance(
            checkpoint[key],
            dict,
        ):
            checkpoint = checkpoint[key]
            break

    return checkpoint


def _load_state_dict_compat(
    model: nn.Module,
    state_dict: dict[str, Any],
) -> None:
    """Load state dict, handling DataParallel prefixes."""

    try:
        model.load_state_dict(
            state_dict,
            strict=True,
        )

    except RuntimeError:
        if not all(
            key.startswith("module.")
            for key in state_dict
        ):
            raise

        cleaned = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

        model.load_state_dict(
            cleaned,
            strict=True,
        )


def _probabilities_from_output(
    output: Any,
    output_type: str = "logits",
) -> np.ndarray:
    """Convert binary model output (Tensor or ndarray) to two class probabilities."""

    if hasattr(output, "detach"):
        arr = output.detach().float().cpu().numpy()
    else:
        arr = np.asarray(output, dtype=np.float32)

    arr = arr.reshape(-1)

    if arr.size == 1:
        logit = float(arr[0])
        if logit >= 0:
            probability_fake = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_x = math.exp(logit)
            probability_fake = exp_x / (1.0 + exp_x)

        return np.asarray(
            [
                1.0 - probability_fake,
                probability_fake,
            ],
            dtype=np.float32,
        )

    if arr.size != 2:
        raise ModelUnavailableError(
            f"Expected binary model output, received shape {arr.shape}"
        )

    if output_type == "probabilities":
        if (
            np.all(arr >= 0)
            and np.all(arr <= 1)
            and np.isclose(arr.sum(), 1.0, atol=1e-3)
        ):
            return arr.astype(np.float32)

    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    return (exp_vals / np.sum(exp_vals)).astype(np.float32)


# ---------------------------------------------------------------------------
# News model loader
# ---------------------------------------------------------------------------

def _load_news_model() -> dict[str, Any]:

    global _news_bundle

    if _news_bundle is not None:
        return _news_bundle

    with _load_lock:

        if _news_bundle is not None:
            return _news_bundle

        _ensure_model_artifacts("news")

        if not NEWS_MODEL_PATH.exists():
            raise ModelUnavailableError(
                f"News model artifact missing: {NEWS_MODEL_PATH}"
            )

        try:
            with NEWS_MODEL_PATH.open("rb") as handle:
                pipeline = pickle.load(handle)

        except Exception as exc:
            raise ModelUnavailableError(
                "Unable to deserialize news model pipeline"
            ) from exc

        cfg = _read_json_config(
            NEWS_CONFIG_PATH
        )

        _news_bundle = {
            "pipeline": pipeline,
            "strip_datelines": bool(
                cfg.get("strip_datelines", True)
            ),
            "id2label": cfg.get("id2label"),
        }

        _model_errors["news"] = None

        logger.info(
            "Loaded news model from %s",
            NEWS_MODEL_PATH,
        )

        return _news_bundle


# ---------------------------------------------------------------------------
# Image model loader
# ---------------------------------------------------------------------------

def _load_image_model() -> dict[str, Any]:

    global _image_bundle

    if _image_bundle is not None:
        return _image_bundle

    _ensure_heavy_model_enabled("image")

    with _load_lock:

        if _image_bundle is not None:
            return _image_bundle

        _ensure_heavy_model_enabled("image")
        _ensure_model_artifacts("image")

        if not (
            IMAGE_MODEL_DIR / "config.json"
        ).exists():
            raise ModelUnavailableError(
                f"Image model directory missing: {IMAGE_MODEL_DIR}"
            )

        import torch
        from transformers import ViTForImageClassification, ViTImageProcessor

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        try:
            processor = ViTImageProcessor.from_pretrained(
                str(IMAGE_MODEL_DIR),
                local_files_only=True,
            )

            model = ViTForImageClassification.from_pretrained(
                str(IMAGE_MODEL_DIR),
                local_files_only=True,
            ).to(device)

        except Exception as exc:
            raise ModelUnavailableError(
                "Unable to load image ViT model or processor"
            ) from exc

        model.eval()

        cfg = _read_json_config(
            IMAGE_CONFIG_PATH
        )

        _image_bundle = {
            "model": model,
            "processor": processor,
            "device": device,
            "id2label": cfg.get("id2label"),
        }

        _model_errors["image"] = None
        gc.collect()

        logger.info(
            "Loaded image ViT model from %s on %s",
            IMAGE_MODEL_DIR,
            device.type,
        )

        return _image_bundle


# ---------------------------------------------------------------------------
# Audio model loader
# ---------------------------------------------------------------------------

def _load_audio_model() -> dict[str, Any]:

    global _audio_bundle

    if _audio_bundle is not None:
        return _audio_bundle

    _ensure_heavy_model_enabled("audio")

    with _load_lock:

        if _audio_bundle is not None:
            return _audio_bundle

        _ensure_heavy_model_enabled("audio")
        _ensure_model_artifacts("audio")

        if (
            not AUDIO_WEIGHTS_PATH.exists()
            or not AUDIO_CONFIG_PATH.exists()
        ):
            raise ModelUnavailableError(
                f"Audio model artifacts missing in {AUDIO_MODEL_DIR}"
            )

        cfg = _read_json_config(
            AUDIO_CONFIG_PATH
        )

        if "wav2vec2_config" not in cfg:
            raise ModelUnavailableError(
                "Audio config is missing wav2vec2_config"
            )

        import torch
        from transformers import Wav2Vec2Config

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        try:
            backbone_cfg = Wav2Vec2Config(
                **cfg["wav2vec2_config"]
            )

            audio_cls = _get_audio_classifier_cls()
            model = audio_cls(
                backbone_config=backbone_cfg,
                embedding_dim=int(
                    cfg.get("embedding_dim", 64)
                ),
            ).to(device)

            state_dict = _load_torch_weights(
                AUDIO_WEIGHTS_PATH,
                device,
            )

            _load_state_dict_compat(
                model,
                state_dict,
            )
            del state_dict
            gc.collect()

        except Exception as exc:
            raise ModelUnavailableError(
                "Unable to initialize or load audio model weights"
            ) from exc

        model.eval()

        _audio_bundle = {
            "model": model,
            "device": device,
            "sample_rate": int(
                cfg.get("sample_rate", 16000)
            ),
            "duration_sec": float(
                cfg.get("duration_sec", 4.0)
            ),
            "id2label": cfg.get("id2label"),
            "output_type": cfg.get("output_type", "logits"),
        }

        if _audio_bundle["sample_rate"] <= 0:
            raise ModelUnavailableError(
                "Audio sample_rate must be positive"
            )

        if _audio_bundle["duration_sec"] <= 0:
            raise ModelUnavailableError(
                "Audio duration_sec must be positive"
            )

        _model_errors["audio"] = None

        logger.info(
            "Loaded audio Wav2Vec2 model from %s on %s",
            AUDIO_WEIGHTS_PATH,
            device.type,
        )

        return _audio_bundle


# ---------------------------------------------------------------------------
# Video model loader
# ---------------------------------------------------------------------------

def _load_video_model() -> dict[str, Any]:

    global _video_bundle

    if _video_bundle is not None:
        return _video_bundle

    _ensure_heavy_model_enabled("video")

    with _load_lock:

        if _video_bundle is not None:
            return _video_bundle

        _ensure_heavy_model_enabled("video")
        _ensure_model_artifacts("video")

        if not VIDEO_MODEL_PATH.exists():
            raise ModelUnavailableError(
                f"Video model artifact missing: {VIDEO_MODEL_PATH}"
            )

        cfg = _read_json_config(
            VIDEO_CONFIG_PATH
        )

        try:
            tf = _get_tf()
            model = tf.keras.models.load_model(
                str(VIDEO_MODEL_PATH),
                compile=False,
            )

        except Exception as exc:
            raise ModelUnavailableError(
                "Unable to load video Keras model"
            ) from exc

        frame_count = int(
            cfg.get("frame_count", 10)
        )

        frame_size = int(
            cfg.get("frame_size", 128)
        )

        if frame_count <= 0 or frame_size <= 0:
            raise ModelUnavailableError(
                "Video frame_count and frame_size must be positive"
            )

        output_type = cfg.get("output_type")
        if not output_type:
            last_layer = model.layers[-1] if getattr(model, "layers", None) else None
            last_activation = getattr(last_layer, "activation", None)
            activation_name = getattr(last_activation, "__name__", "")
            output_type = (
                "probabilities"
                if activation_name in {"softmax", "sigmoid"}
                else "logits"
            )

        _video_bundle = {
            "model": model,
            "frame_count": frame_count,
            "frame_size": frame_size,
            "id2label": cfg.get("id2label"),
            "output_type": output_type,
        }

        _model_errors["video"] = None
        gc.collect()

        logger.info(
            "Loaded video Xception+LSTM model from %s",
            VIDEO_MODEL_PATH,
        )

        return _video_bundle


# ---------------------------------------------------------------------------
# Model preload and status
# ---------------------------------------------------------------------------

_MODEL_LOADERS = {
    "news": _load_news_model,
    "image": _load_image_model,
    "audio": _load_audio_model,
    "video": _load_video_model,
}


def preload_models(
    model_names: Optional[Any] = None,
) -> dict[str, bool]:
    """Preload a requested subset of models safely without aborting startup."""

    if model_names is None:
        return {}

    if isinstance(model_names, str):
        requested = [
            item.strip().lower()
            for item in model_names.split(",")
            if item.strip()
        ]
    else:
        requested = [
            str(item).strip().lower()
            for item in model_names
            if str(item).strip()
        ]

    status: dict[str, bool] = {}

    for name in requested:
        loader = _MODEL_LOADERS.get(name)
        if loader is None:
            logger.warning(
                "Ignoring unknown model name in PRELOAD_MODELS: %s",
                name,
            )
            continue

        logger.info("Preloading %s ML model during startup...", name)
        try:
            loader()
            status[name] = True
            logger.info("Preloaded %s ML model successfully.", name)

        except Exception as exc:
            _model_errors[name] = str(exc)
            status[name] = False
            logger.exception("Failed to preload %s ML model", name)

    return status


def load_all_models() -> dict[str, bool]:
    """Explicitly preload all models.

    Do not call automatically during startup on memory-limited hosting.
    """

    return preload_models(tuple(_MODEL_LOADERS.keys()))


def get_model_status() -> dict[str, dict[str, Any]]:
    """Return readiness status for all four model types."""

    loaded_map = {
        "news": _news_bundle is not None,
        "image": _image_bundle is not None,
        "audio": _audio_bundle is not None,
        "video": _video_bundle is not None,
    }

    return {
        name: {
            "loaded": loaded,
            "error": _model_errors.get(name),
        }
        for name, loaded in loaded_map.items()
    }


# ---------------------------------------------------------------------------
# News prediction
# ---------------------------------------------------------------------------

def _clean_news_text(
    text: str,
    strip_datelines: bool = True,
) -> str:

    cleaned = text.strip()

    if strip_datelines:
        cleaned = _REUTERS_DATELINE_RE.sub(
            "",
            cleaned,
        )

    cleaned = _URL_RE.sub(
        " ",
        cleaned,
    )

    return _WHITESPACE_RE.sub(
        " ",
        cleaned,
    ).strip()


def predict_text(
    text: str,
    *,
    detection_type: str = "text",
) -> Prediction:
    """Classify news text as REAL or FAKE."""

    if not text or not text.strip():
        raise CorruptMediaError(
            "News text must not be empty"
        )

    try:
        bundle = _load_news_model()

    except Exception as exc:
        _model_errors["news"] = str(exc)

        raise ModelUnavailableError(
            "Fake news model could not be loaded"
        ) from exc

    cleaned = _clean_news_text(
        text,
        strip_datelines=bundle["strip_datelines"],
    )

    if not cleaned:
        raise CorruptMediaError(
            "News text contains no usable tokens after cleaning"
        )

    try:
        pipeline = bundle["pipeline"]

        probs = pipeline.predict_proba(
            [cleaned]
        )[0]

        pred_index = int(
            np.argmax(probs)
        )

        classes = getattr(
            pipeline,
            "classes_",
            None,
        )

        if classes is None:
            classes = getattr(
                getattr(pipeline, "named_steps", {}).get(
                    "clf",
                    None,
                ),
                "classes_",
                None,
            )

        if classes is not None and len(classes) == len(probs):
            predicted_class = classes[pred_index]

            label = _normalize_label(
                predicted_class
            )

            if label not in {"REAL", "FAKE"}:
                label = _get_label(
                    pred_index,
                    bundle.get("id2label"),
                )

        else:
            label = _get_label(
                pred_index,
                bundle.get("id2label"),
            )

        return _make_prediction(
            detection_type,
            label,
            float(probs[pred_index]),
        )

    except ModelUnavailableError:
        raise

    except Exception as exc:
        logger.exception(
            "News model inference failed"
        )

        raise ModelUnavailableError(
            "Fake news inference failed"
        ) from exc


def predict_news(
    *,
    title: Optional[str] = None,
    content: Optional[str] = None,
    text: Optional[str] = None,
) -> Prediction:
    """Classify news using title, article content, or text."""

    parts = [
        part.strip()
        for part in (
            title,
            content,
            text,
        )
        if isinstance(part, str) and part.strip()
    ]

    combined = " ".join(parts).strip()

    return predict_text(
        combined,
        detection_type="news",
    )


# ---------------------------------------------------------------------------
# Image prediction
# ---------------------------------------------------------------------------

def predict_image(
    image_data: bytes,
) -> Prediction:
    """Classify uploaded image bytes using trained ViT."""

    if not image_data:
        raise CorruptMediaError(
            "Uploaded image file is empty"
        )

    try:
        _ensure_heavy_model_enabled("image")
    except ModelUnavailableError as exc:
        _model_errors["image"] = str(exc)
        raise

    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(
            io.BytesIO(image_data)
        ) as img:

            img.verify()

        with Image.open(
            io.BytesIO(image_data)
        ) as img:

            rgb = img.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:

        raise CorruptMediaError(
            "Corrupted or unreadable image file"
        ) from exc

    try:
        bundle = _load_image_model()

    except ModelUnavailableError as exc:
        _model_errors["image"] = str(exc)
        raise

    except Exception as exc:
        _model_errors["image"] = str(exc)

        raise ModelUnavailableError(
            "Image model could not be loaded"
        ) from exc

    import torch

    try:
        inputs = bundle["processor"](
            images=rgb,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(bundle["device"])
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            logits = bundle["model"](
                **inputs
            ).logits

            probs = torch.softmax(
                logits,
                dim=-1,
            )[0].cpu().numpy()

        del rgb, inputs, logits

        pred_id = int(
            np.argmax(probs)
        )

        id2label = (
            bundle.get("id2label")
            or getattr(
                bundle["model"].config,
                "id2label",
                None,
            )
            or DEFAULT_ID2LABEL
        )

        label = _get_label(
            pred_id,
            id2label,
        )

        return _make_prediction(
            "image",
            label,
            float(probs[pred_id]),
        )

    except Exception as exc:
        logger.exception(
            "Image model inference failed"
        )

        raise ModelUnavailableError(
            "Image model inference failed"
        ) from exc


# ---------------------------------------------------------------------------
# Audio decoding
# ---------------------------------------------------------------------------

def _decode_audio_bytes(
    audio_data: bytes,
    target_sr: int,
    suffix: str = ".wav",
) -> Any:
    """Decode audio, convert to mono, and resample."""

    if not audio_data:
        raise CorruptMediaError(
            "Uploaded audio file is empty"
        )

    import soundfile as sf
    import torch

    waveform: Optional[torch.Tensor] = None
    sr: Optional[int] = None

    # Preferred decoder: SoundFile.
    try:
        data, sr = sf.read(
            io.BytesIO(audio_data),
            dtype="float32",
            always_2d=True,
        )

        waveform = torch.from_numpy(
            data.T.copy()
        )

    except Exception:
        waveform = None
        sr = None

    # Fallback decoders require a temporary file.
    if waveform is None:

        tmp_path: Optional[Path] = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False,
            ) as tmp_file:

                tmp_file.write(audio_data)
                tmp_path = Path(tmp_file.name)

            try:
                import torchaudio

                waveform, sr = torchaudio.load(
                    str(tmp_path)
                )

                waveform = waveform.float()

            except Exception:
                import librosa

                y, sr = librosa.load(
                    str(tmp_path),
                    sr=None,
                    mono=False,
                )

                y = np.asarray(
                    y,
                    dtype=np.float32,
                )

                if y.ndim == 1:
                    waveform = torch.from_numpy(
                        y
                    ).unsqueeze(0)

                else:
                    waveform = torch.from_numpy(
                        y
                    )

        except Exception as exc:

            raise CorruptMediaError(
                "Corrupted or unsupported audio file"
            ) from exc

        finally:

            if (
                tmp_path is not None
                and tmp_path.exists()
            ):
                try:
                    tmp_path.unlink()

                except OSError:
                    logger.warning(
                        "Could not remove temporary audio file"
                    )

    if waveform is None or waveform.numel() == 0:
        raise CorruptMediaError(
            "Audio file contains no samples"
        )

    waveform = waveform.float()

    # Convert multichannel audio to mono.
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(
            dim=0,
            keepdim=True,
        )

    if sr is None or sr <= 0:
        raise CorruptMediaError(
            "Audio sample rate could not be determined"
        )

    # Resample to the trained model's sample rate.
    if sr != target_sr:

        try:
            import torchaudio

            waveform = torchaudio.functional.resample(
                waveform,
                sr,
                target_sr,
            )

        except Exception:
            import librosa

            y = waveform.squeeze(0).numpy()

            y = librosa.resample(
                y,
                orig_sr=sr,
                target_sr=target_sr,
            )

            waveform = torch.from_numpy(
                np.asarray(
                    y,
                    dtype=np.float32,
                )
            ).unsqueeze(0)

    return waveform


# ---------------------------------------------------------------------------
# Audio prediction
# ---------------------------------------------------------------------------

def predict_audio(
    audio_data: bytes,
    suffix: str = ".wav",
) -> Prediction:
    """Classify uploaded audio using trained Wav2Vec2 model."""

    try:
        bundle = _load_audio_model()

    except ModelUnavailableError as exc:
        _model_errors["audio"] = str(exc)
        raise

    except Exception as exc:
        _model_errors["audio"] = str(exc)

        raise ModelUnavailableError(
            "Audio model could not be loaded"
        ) from exc

    target_sr = bundle["sample_rate"]

    num_samples = int(
        target_sr * bundle["duration_sec"]
    )

    if num_samples <= 0:
        raise ModelUnavailableError(
            "Invalid audio model duration configuration"
        )

    waveform = _decode_audio_bytes(
        audio_data,
        target_sr=target_sr,
        suffix=suffix,
    )

    length = waveform.shape[1]

    if length < num_samples:

        repeat = math.ceil(
            num_samples / max(length, 1)
        )

        waveform = waveform.repeat(
            1,
            repeat,
        )[:, :num_samples]

    elif length > num_samples:

        start = (
            length - num_samples
        ) // 2

        waveform = waveform[
            :,
            start:start + num_samples,
        ]

    # Stable normalization for very short waveforms.
    waveform = (
        waveform - waveform.mean(
            dim=-1,
            keepdim=True,
        )
    ) / (
        waveform.std(
            dim=-1,
            keepdim=True,
            unbiased=False,
        ) + 1e-6
    )

    batch = waveform.unsqueeze(0).to(
        bundle["device"]
    )

    import torch

    try:
        with torch.inference_mode():

            output, _ = bundle["model"](
                batch
            )

            probs = _probabilities_from_output(
                output,
                bundle.get("output_type", "logits"),
            )

        del waveform, batch, output

        pred_id = int(
            np.argmax(probs)
        )

        label = _get_label(
            pred_id,
            bundle.get("id2label"),
        )

        return _make_prediction(
            "audio",
            label,
            float(probs[pred_id]),
        )

    except Exception as exc:
        logger.exception(
            "Audio model inference failed"
        )

        raise ModelUnavailableError(
            "Audio model inference failed"
        ) from exc


# ---------------------------------------------------------------------------
# Video frame extraction
# ---------------------------------------------------------------------------

def _extract_video_frames_from_bytes(
    video_data: bytes,
    frame_count: int,
    frame_size: int,
    suffix: str = ".mp4",
) -> np.ndarray:
    """Extract evenly sampled RGB frames from video bytes."""

    if not video_data:
        raise CorruptMediaError(
            "Uploaded video file is empty"
        )

    if frame_count <= 0 or frame_size <= 0:
        raise CorruptMediaError(
            "Invalid video frame configuration"
        )

    cv2 = _get_cv2()
    tmp_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as tmp_file:

            tmp_file.write(video_data)
            tmp_path = Path(tmp_file.name)

        cap = cv2.VideoCapture(
            str(tmp_path)
        )

        frames: list[np.ndarray] = []

        try:
            if not cap.isOpened():
                raise CorruptMediaError(
                    "Corrupted or unreadable video file"
                )

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            output_size = (
                frame_size,
                frame_size,
            )

            if total_frames > 0:

                indexes = np.linspace(
                    0,
                    max(total_frames - 1, 0),
                    num=frame_count,
                    dtype=int,
                )

                for idx in indexes:

                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        int(idx),
                    )

                    ok, frame = cap.read()

                    if not ok or frame is None:
                        continue

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB,
                    )

                    resized = cv2.resize(
                        rgb,
                        output_size,
                        interpolation=cv2.INTER_AREA,
                    )

                    frames.append(resized)

            else:
                raw_frames: list[np.ndarray] = []

                while True:

                    ok, frame = cap.read()

                    if not ok or frame is None:
                        break

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB,
                    )

                    raw_frames.append(
                        cv2.resize(
                            rgb,
                            output_size,
                            interpolation=cv2.INTER_AREA,
                        )
                    )

                if raw_frames:

                    indexes = np.linspace(
                        0,
                        len(raw_frames) - 1,
                        num=frame_count,
                        dtype=int,
                    )

                    frames = [
                        raw_frames[int(i)]
                        for i in indexes
                    ]

        finally:
            cap.release()

        if not frames:
            raise CorruptMediaError(
                "Video file contains zero readable frames"
            )

        # Pad short extraction results using the final frame.
        while len(frames) < frame_count:

            frames.append(
                frames[-1].copy()
            )

        return np.asarray(
            frames[:frame_count],
            dtype=np.uint8,
        )

    except CorruptMediaError:
        raise

    except Exception as exc:
        raise CorruptMediaError(
            "Unable to extract video frames"
        ) from exc

    finally:

        if (
            tmp_path is not None
            and tmp_path.exists()
        ):
            try:
                tmp_path.unlink()

            except OSError:
                logger.warning(
                    "Could not remove temporary video file"
                )


# ---------------------------------------------------------------------------
# Video prediction
# ---------------------------------------------------------------------------

def predict_video(
    video_data: bytes,
    suffix: str = ".mp4",
) -> Prediction:
    """Classify uploaded video using trained Xception+LSTM model."""

    try:
        bundle = _load_video_model()

    except ModelUnavailableError as exc:
        _model_errors["video"] = str(exc)
        raise

    except Exception as exc:
        _model_errors["video"] = str(exc)

        raise ModelUnavailableError(
            "Video model could not be loaded"
        ) from exc

    frames = _extract_video_frames_from_bytes(
        video_data,
        frame_count=bundle["frame_count"],
        frame_size=bundle["frame_size"],
        suffix=suffix,
    )

    # Preserve the Xception preprocessing expected by this model.
    tf = _get_tf()
    batch = tf.keras.applications.xception.preprocess_input(
        np.expand_dims(
            frames.astype(np.float32),
            axis=0,
        )
    )
    del frames

    try:
        with _video_infer_lock:

            output = bundle["model"](
                batch,
                training=False,
            )

            probs = _probabilities_from_output(
                np.array(output, dtype=np.float32, copy=True),
                bundle.get("output_type", "logits"),
            )

        del batch, output

        pred_id = int(
            np.argmax(probs)
        )

        label = _get_label(
            pred_id,
            bundle.get("id2label"),
        )

        return _make_prediction(
            "video",
            label,
            float(probs[pred_id]),
        )

    except Exception as exc:
        logger.exception(
            "Video model inference failed"
        )

        raise ModelUnavailableError(
            "Video model inference failed"
        ) from exc
