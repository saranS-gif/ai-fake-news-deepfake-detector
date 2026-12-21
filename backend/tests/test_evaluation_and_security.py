"""Phase 9 regression tests: probability normalization, lazy TF memory guard, security, and evaluation consistency."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from fastapi import HTTPException
import pytest
import torch

from app.config import MAX_UPLOAD_SIZE_BYTES
from app.services import model_service
from app.utils.file_validation import validate_uploaded_file

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent


def test_tensorflow_is_not_imported_on_lazy_startup():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import app.services.model_service as ms; print('TF_LOADED=' + str('tensorflow' in sys.modules)); print(ms.get_model_status()['video']['loaded'])",
        ],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.strip().splitlines()
    assert "TF_LOADED=False" in lines
    assert lines[-1] == "False"


def test_probability_normalization_all_modes():
    # Softmax logits
    p_logits = model_service._probabilities_from_output(torch.tensor([0.0, 0.0]), output_type="logits")
    assert p_logits.tolist() == pytest.approx([0.5, 0.5], abs=1e-5)

    # Already-softmaxed probabilities preserved without second softmax
    p_probs = model_service._probabilities_from_output(torch.tensor([0.85, 0.15]), output_type="probabilities")
    assert p_probs.tolist() == pytest.approx([0.85, 0.15], abs=1e-5)

    # Single-logit sigmoid output
    p_single = model_service._probabilities_from_output(torch.tensor([0.0]), output_type="logits")
    assert p_single.tolist() == pytest.approx([0.5, 0.5], abs=1e-5)

    # Video config explicitly specifies probabilities
    video_cfg = json.loads(
        (PROJECT_ROOT / "ml_training" / "models" / "video_model" / "model_config.json").read_text(encoding="utf-8")
    )
    assert video_cfg.get("output_type") == "probabilities"


def test_upload_size_limit_and_extension_security():
    with pytest.raises(HTTPException) as exc_info:
        validate_uploaded_file("large.mp4", "video/mp4", MAX_UPLOAD_SIZE_BYTES + 1, "video")
    assert exc_info.value.status_code == 413

    with pytest.raises(HTTPException) as mime_exc:
        validate_uploaded_file("trick.jpg", "text/html", 1024, "image")
    assert mime_exc.value.status_code == 415


def test_cors_origins_strips_wildcard_when_credentials_enabled(monkeypatch):
    from app import config

    monkeypatch.setenv("CORS_ORIGINS", "*, https://app.example.com/, http://localhost:5173")
    origins = config._read_origins()
    assert "*" not in origins
    assert origins == ("https://app.example.com", "http://localhost:5173")


def test_production_env_disables_api_docs():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; os.environ['ENVIRONMENT']='production'; os.environ.pop('ENABLE_API_DOCS', None); "
                "from app.main import app; print('DOCS=' + str(app.docs_url) + ',DEBUG=' + str(app.debug))"
            ),
        ],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DOCS=None,DEBUG=False" in proc.stdout


def test_evaluation_results_artifact_integrity():
    eval_path = BACKEND_DIR / "model_evaluation_results.json"
    if not eval_path.exists():
        pytest.skip("Run evaluate_production_models.py to generate model_evaluation_results.json")
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    for key in ("news_test", "image_test", "audio_test", "video_test"):
        metrics = data[key]
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["false_positive_rate"] <= 1.0
        assert 0.0 <= metrics["false_negative_rate"] <= 1.0
        assert len(metrics["confusion_matrix"]) == 2


def test_news_prediction_does_not_import_heavy_media_libraries():
    script = (
        "import json, sys; "
        "from app.services import model_service; "
        "pred = model_service.predict_news(title='Federal Reserve policy update', content='The central bank held interest rates steady following Thursday meeting.'); "
        "heavy = {m: (m in sys.modules) for m in ('torch', 'torchaudio', 'librosa', 'soundfile', 'cv2', 'transformers', 'tensorflow')}; "
        "print(json.dumps({'result': pred['result'], 'heavy': heavy}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["result"] in {"REAL", "FAKE"}
    assert all(loaded is False for loaded in payload["heavy"].values()), payload["heavy"]


def test_preload_models_news_only_via_fastapi_lifespan():
    script = "\n".join(
        [
            "import json, os, sys",
            "os.environ['PRELOAD_MODELS'] = 'news,unknown_ignored'",
            "from fastapi.testclient import TestClient",
            "from app.main import app",
            "with TestClient(app) as client:",
            "    resp = client.get('/api/health')",
            "    print(json.dumps({'status_code': resp.status_code, 'body': resp.json(), 'torch_loaded': 'torch' in sys.modules}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["status_code"] == 200
    assert payload["body"]["models_loaded"] == {
        "news": True,
        "image": False,
        "audio": False,
        "video": False,
    }
    assert payload["body"]["all_models_ready"] is False
    assert payload["torch_loaded"] is False
