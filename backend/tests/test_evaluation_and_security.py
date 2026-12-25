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


def test_low_memory_container_detection(tmp_path: Path, monkeypatch):
    from app import config

    mem_low = tmp_path / "memory.max"
    mem_low.write_text(str(512 * 1024 * 1024), encoding="utf-8")
    assert config._detect_low_memory_container(cgroup_paths=(mem_low,)) is True

    mem_standard = tmp_path / "memory_std.max"
    mem_standard.write_text(str(2048 * 1024 * 1024), encoding="utf-8")
    assert config._detect_low_memory_container(cgroup_paths=(mem_standard,)) is False

    mem_max = tmp_path / "memory_unlimited.max"
    mem_max.write_text("max\n", encoding="utf-8")
    assert config._detect_low_memory_container(cgroup_paths=(mem_max,)) is False

    monkeypatch.setenv("ALLOW_HEAVY_MODELS", "false")
    assert config._read_allow_heavy_models() is False
    monkeypatch.setenv("ALLOW_HEAVY_MODELS", "true")
    assert config._read_allow_heavy_models() is True


def test_heavy_models_return_503_with_cors_while_news_keeps_working():
    script = "\n".join(
        [
            "import json, os, sys",
            "os.environ['ALLOW_HEAVY_MODELS'] = 'false'",
            "os.environ['CORS_ORIGINS'] = 'https://ai-fake-news-deepfake-detector.vercel.app'",
            "from fastapi.testclient import TestClient",
            "from app.api import auth_routes, text_routes",
            "from app.main import app",
            "app.dependency_overrides[auth_routes.get_current_user] = lambda: {'uid': 'u1', 'email': 'u@example.com'}",
            "text_routes.save_detection_result = lambda p: {**p, 'result_id': '1'}",
            "text_routes.save_detection_history_firestore = lambda **kw: None",
            "origin = 'https://ai-fake-news-deepfake-detector.vercel.app'",
            "with TestClient(app) as client:",
            "    opt = client.options('/api/detect/audio', headers={'Origin': origin, 'Access-Control-Request-Method': 'POST', 'Access-Control-Request-Headers': 'authorization'})",
            "    news = client.post('/api/detect/news', headers={'Origin': origin}, json={'title': 'Federal Reserve update', 'content': 'The central bank held interest rates steady following Thursday meeting.'})",
            "    aud = client.post('/api/detect/audio', headers={'Origin': origin}, files={'file': ('a.wav', b'RIFF0000WAVE', 'audio/wav')})",
            "    img = client.post('/api/detect/image', headers={'Origin': origin}, files={'file': ('i.jpg', b'\\xff\\xd8\\xff\\xe0', 'image/jpeg')})",
            "    vid = client.post('/api/detect/video', headers={'Origin': origin}, files={'file': ('v.mp4', b'ftypmp42', 'video/mp4')})",
            "print(json.dumps({",
            "    'opt': (opt.status_code, opt.headers.get('access-control-allow-origin')),",
            "    'news': (news.status_code, news.headers.get('access-control-allow-origin'), news.json().get('prediction')),",
            "    'aud': (aud.status_code, aud.headers.get('access-control-allow-origin'), aud.json()),",
            "    'img': (img.status_code, img.headers.get('access-control-allow-origin'), img.json()),",
            "    'vid': (vid.status_code, vid.headers.get('access-control-allow-origin'), vid.json()),",
            "    'torch_loaded': 'torch' in sys.modules,",
            "    'tf_loaded': 'tensorflow' in sys.modules,",
            "}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    origin = "https://ai-fake-news-deepfake-detector.vercel.app"
    assert data["opt"] == [200, origin]
    assert data["news"][0] == 200 and data["news"][1] == origin and data["news"][2] in {"REAL", "FAKE"}
    for key in ("aud", "img", "vid"):
        status_code, acao, body = data[key]
        assert status_code == 503
        assert acao == origin
        assert body["success"] is False
        assert "512 mb render free" in body["error"].lower()
    assert data["torch_loaded"] is False
    assert data["tf_loaded"] is False


def test_outer_cors_headers_preserved_on_unexpected_500_and_401():
    script = "\n".join(
        [
            "import asyncio, json, os",
            "os.environ['ENVIRONMENT'] = 'production'",
            "os.environ['DEBUG'] = 'false'",
            "os.environ['CORS_ORIGINS'] = 'https://ai-fake-news-deepfake-detector.vercel.app'",
            "from fastapi.testclient import TestClient",
            "from app.api import auth_routes",
            "from app.main import app",
            "origin = 'https://ai-fake-news-deepfake-detector.vercel.app'",
            "with TestClient(app) as client:",
            "    unauth = client.post('/api/detect/audio', headers={'Origin': origin}, files={'file': ('a.wav', b'1234', 'audio/wav')})",
            "async def send_500(req_origin):",
            "    msgs = []",
            "    scope = {",
            "        'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',",
            "        'method': 'POST', 'scheme': 'https', 'path': '/api/detect/audio', 'raw_path': b'/api/detect/audio',",
            "        'query_string': b'', 'headers': [(b'origin', req_origin.encode()), (b'authorization', b'Bearer tok')],",
            "        'client': ('127.0.0.1', 12345), 'server': ('testserver', 80),",
            "    }",
            "    async def receive(): return {'type': 'http.request', 'body': b'', 'more_body': False}",
            "    async def send(m): msgs.append(m)",
            "    try:",
            "        await app(scope, receive, send)",
            "    except RuntimeError:",
            "        pass",
            "    start = next(m for m in msgs if m['type'] == 'http.response.start')",
            "    body = b''.join(m.get('body', b'') for m in msgs if m['type'] == 'http.response.body').decode()",
            "    hdrs = {k.decode().lower(): v.decode() for k, v in start['headers']}",
            "    return start['status'], hdrs.get('access-control-allow-origin'), body",
            "auth_routes._verify_id_token = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom'))",
            "allowed_500 = asyncio.run(send_500(origin))",
            "blocked_500 = asyncio.run(send_500('https://evil.example.com'))",
            "print(json.dumps({",
            "    'unauth': (unauth.status_code, unauth.headers.get('access-control-allow-origin')),",
            "    'allowed_500': allowed_500,",
            "    'blocked_500': blocked_500,",
            "}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    origin = "https://ai-fake-news-deepfake-detector.vercel.app"
    assert data["unauth"] == [401, origin]
    assert data["allowed_500"][0] == 500
    assert data["allowed_500"][1] == origin
    assert json.loads(data["allowed_500"][2]) == {"success": False, "error": "Internal server error"}
    assert data["blocked_500"][0] == 500
    assert data["blocked_500"][1] is None
