# AI Fake News & Deepfake Detector Backend

FastAPI backend connecting the React (Vite) frontend, Firebase Authentication, Supabase PostgreSQL & Storage, optional Cloud Firestore REST sync, and four trained ML detection models (`TF-IDF + Logistic Regression`, `ViT`, `Wav2Vec2`, and `Xception + LSTM`).

---

## 1. Model Architecture & Artifact Locations

Default model root is `ml_training/models/` (overridable via `ML_MODELS_DIR`):

| Modality | Architecture | Required Artifacts (`ML_MODELS_DIR`) | Preprocessing Summary |
| --- | --- | --- | --- |
| **Fake News (`news` / `text`)** | TF-IDF Vectorizer + Logistic Regression (`scikit-learn`) | `news_model/tfidf_logreg_pipeline.pkl` (`1.14 MB`), `news_model/model_config.json` | Dateline/URL cleanup, normalized whitespace |
| **Image (`image`)** | `ViTForImageClassification` (Hugging Face Transformers) | `image_model/model.safetensors` (`327.32 MB`), `image_model/config.json`, `image_model/preprocessor_config.json` | `ViTImageProcessor` RGB resize (`224x224`) + rescale/normalize |
| **Audio (`audio`)** | `BinaryWav2Vec2Classifier` (`facebook/wav2vec2-base` + attention pooling + projection MLP) | `audio_model/best_model.pt` (`361.27 MB`), `audio_model/model_config.json` | Mono resample `16 kHz`, pad/crop `4.0s` (`64,000` samples), utterance z-normalization |
| **Video (`video`)** | TimeDistributed `Xception` + `LSTM` + Softmax (`Keras` / `TensorFlow`) | `video_model/video_xception_lstm.keras` (`92.93 MB`), `video_model/model_config.json` (`"output_type": "probabilities"`) | `10` uniform RGB frames (`128x128`), `xception.preprocess_input` (`[-1, 1]`) |

### Lazy Loading Behavior
- Models are **not** preloaded during FastAPI `lifespan` startup (`GET /api/health` starts in `< 2s`).
- `TensorFlow` is deferred inside `_get_tf()` so startup, news, image, and audio requests do not incur TensorFlow's memory overhead until video inference is requested.
- Each model loads once on first request and stays cached (`_news_bundle`, `_image_bundle`, `_audio_bundle`, `_video_bundle`).

---

## 2. Held-Out Test Evaluation Metrics (Production Inference Pipeline)

Evaluated via `evaluate_production_models.py` using the live backend inference functions strictly on held-out `test` splits from `ml_training/results/*/splits_manifest.csv`:

| Model | Test Split (`REAL` / `FAKE`) | Accuracy | Precision | Recall | F1 | Macro-F1 | FPR | FNR | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **News** | `5,865` (`3,180` / `2,685`) | `98.31%` | `0.9883` | `0.9747` | `0.9814` | `0.9830` | `0.97%` | `2.53%` | `[[3149, 31], [68, 2617]]` |
| **Image** | `600` (`300` / `300`) | `64.17%` | `0.7515` | `0.4233` | `0.5416` | `0.6237` | `14.00%` | `57.67%` | `[[258, 42], [173, 127]]` |
| **Audio** | `90` (`45` / `45`) | `96.67%` | `0.9773` | `0.9556` | `0.9663` | `0.9667` | `2.22%` | `4.44%` | `[[44, 1], [2, 43]]` |
| **Video** | `44` (`22` / `22`) | `59.09%` | `0.5769` | `0.6818` | `0.6250` | `0.5875` | `50.00%` | `31.82%` | `[[11, 11], [7, 15]]` |

### Known Model Limitations
- **Video Model:** Trained on a small CPU subset (`213` training videos) using full-frame `128x128` crops rather than face-cropped regions; produces `50.0%` false positive rate on held-out real videos (e.g., `val/real/000.mp4` predicts `FAKE` at `0.5895`). Confidence values are statistical model outputs, never proof of authenticity.
- **Image Model:** Achieves `64.17%` accuracy on the unseen test split (`57.67%` false negative rate on unseen manipulated test faces).
- **Audio Model:** Trained/evaluated on `90` test samples (`45` real / `45` fake); strong on matching voice-clone style clips, unverified on external out-of-distribution codecs/noise.

---

## 3. Measured Memory Profile (Windows Python 3.9, Single Process)

Measured step-by-step after lazy-TF import, loader GC cleanup, and `torch.inference_mode()`:

| Stage | Working Set (MB) | Peak Working Set (MB) |
| --- | --- | --- |
| After lazy backend import (`USE_TF=0`) | `317.39 MB` | `317.39 MB` |
| After News model load + eval *(pre-`USE_TF=0` TF-loaded baseline)* | `519.27 MB` | `519.27 MB` |
| After Image ViT load + eval *(pre-`USE_TF=0` baseline)* | `880.94 MB` | `883.25 MB` |
| After Audio Wav2Vec2 load + eval *(pre-`USE_TF=0` baseline)* | `1630.99 MB` | `1638.55 MB` |
| After Video Xception+LSTM load + eval *(all 4 loaded)* | `1901.48 MB` | `1953.16 MB` |

> **Hosting Advisory:** Because loading all four models sequentially in one worker approaches `~1.91 GiB` peak working set, deploy on Render **Standard (`2 GB RAM`, `--workers 1`)** only for low-concurrency lazy usage or **Pro (`4 GB RAM`)** if all four modalities run heavily on one instance.

---

## 4. API Endpoints & Examples

All endpoints except `/` and `/api/health` validate Firebase ID tokens. Protected routes require `Authorization: Bearer <FIREBASE_ID_TOKEN>`.

| Method | Endpoint | Auth | Request Input | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/health` | None | None | Service health and `models_loaded` / `all_models_ready` map |
| `POST` | `/api/auth/verify` | Body `id_token` | `{"id_token": "..."}` | Verify Firebase ID token & sync Supabase user |
| `GET` | `/api/auth/verify` | Bearer token | None | Verify active Bearer session |
| `POST` | `/api/detect/news` | Bearer token | JSON (`title`, `content`, and/or `text`) | Classify news article as `REAL` or `FAKE` |
| `POST` | `/api/detect/text` | Bearer token | JSON (`text` / `title` / `content`) | Frontend-compatible text alias |
| `POST` | `/api/detect/image` | Bearer token | `multipart/form-data` (`file`) | Classify `.jpg`, `.jpeg`, `.png`, `.webp` |
| `POST` | `/api/detect/audio` | Bearer token | `multipart/form-data` (`file`) | Classify `.wav`, `.mp3`, `.m4a`, `.ogg` |
| `POST` | `/api/detect/video` | Bearer token | `multipart/form-data` (`file`) | Classify `.mp4`, `.mov`, `.webm` |
| `GET` | `/api/history/{user_id}` | Bearer token | Query `limit` (`1..500`) | Fetch caller's own detection history (`403` otherwise) |
| `GET` | `/api/result/{result_id}` | Bearer token | Path `result_id` | Fetch single caller-owned result (`403`/`404`) |

Example detection response:
```json
{
  "success": true,
  "result_id": "17",
  "detection_type": "audio",
  "result": "FAKE",
  "prediction": "FAKE",
  "confidence": 0.9222,
  "message": "AI-generated audio detected",
  "file_name": "sample.wav",
  "file_url": "https://...",
  "created_at": "2026-12-21T02:00:00Z"
}
```

---

## 5. Environment Variables

See `backend/.env.example` for all supported variables:
- **Runtime / Security:** `ENVIRONMENT` (`development` | `production`), `DEBUG` (defaults `false` in production), `ENABLE_API_DOCS` (defaults `false` in production to disable `/docs`, `/redoc`, `/openapi.json`), `LOG_LEVEL`, `MAX_UPLOAD_SIZE_MB` (`100`).
- **CORS:** `CORS_ORIGINS` (comma-separated URLs), `CORS_ORIGIN_REGEX` (e.g., `^https://.*\.vercel\.app$`).
- **Firebase:** `FIREBASE_PROJECT_ID`, `FIREBASE_SERVICE_ACCOUNT_JSON` (production JSON env var) OR `GOOGLE_APPLICATION_CREDENTIALS` (file path / Render Secret File).
- **Supabase:** `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_STORAGE_BUCKET` (`uploads`).
- **Models & Storage:** `ML_MODELS_DIR`, `MODEL_STORAGE_PROVIDER` (`none` | `huggingface` | `supabase`), `AUTO_DOWNLOAD_MODELS` (`true`), `HF_MODEL_REPO_ID`, `HF_MODEL_REVISION`, `HF_TOKEN`, `SUPABASE_MODELS_BUCKET`, `SUPABASE_MODELS_PREFIX`.

---

## 6. Windows PowerShell Setup, Testing & Run Commands

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector\backend

# Activate isolated project virtual environment
.\.venv\Scripts\Activate.ps1

# (Fresh machine setup only)
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1
# python -m pip install --upgrade pip
# python -m pip install -r requirements-dev.txt

# Compile, check dependencies, run full pytest suite, verify lazy status
python -m compileall app
python -m pip check
python -m pytest tests -v
python -c "from app.services.model_service import get_model_status; print(get_model_status())"

# Run full held-out dataset evaluation script
python evaluate_production_models.py

# Start FastAPI backend locally
python -m uvicorn app.main:app --reload
```

---

## 7. Render Deployment Summary & Verification Status Matrix

Configured via root `render.yaml` and `backend/.python-version` (`3.11.11`):
- **Root Directory:** `backend` | **Plan:** `Standard` (`2 GB RAM`, `--workers 1`)
- **Build Command:** `pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --timeout-keep-alive 75`
- **Health Check Path:** `/api/health`

### Verification Status Matrix
- **Locally tested & verified against actual trained artifacts:** Compile checks, `pip check`, lazy `get_model_status()`, all `4` models loaded & evaluated across held-out `test` splits (`5,865` news, `600` images, `90` audio clips, `44` videos), video softmax fix verification, concurrency test, and local `uvicorn --reload` startup.
- **Tested using isolated/mocked DB & auth stubs:** `backend/tests/test_api_endpoints.py` stubs `get_current_user` and Supabase/Storage writes to test FastAPI routes without polluting live cloud tables.
- **Previously verified live (Firebase + Supabase):** End-to-end Firebase ID-token verification and Supabase Storage/DB persistence were verified locally against live Firebase/Supabase in Phases 5–7.
- **Not yet verified:** Live deployment on Render cloud servers (no Render CLI/credentials configured locally). See [PHASE_10_DEPLOYMENT_REPORT.md](../PHASE_10_DEPLOYMENT_REPORT.md) for the live deployment checklist and private Hugging Face storage verification.

### Troubleshooting
- **`ModuleNotFoundError` / global `cv2.pyd` Access Denied:** Always activate `backend\.venv\Scripts\Activate.ps1` before running `python` or `pip` so you never overwrite global system Python packages.
- **Cloud Firestore `403 SERVICE_DISABLED`:** Enable Cloud Firestore API in Google Cloud Console if you want Firestore secondary history mirroring; Supabase persistence works independently.
- **`401 Invalid or expired Firebase ID token` on Render:** Ensure `FIREBASE_PROJECT_ID` (`ai-fake-detection-a56a1`) and `FIREBASE_SERVICE_ACCOUNT_JSON` on Render belong to the **same Firebase project** as `frontend/src/firebase.js`, and never pass placeholder strings in `Authorization: Bearer ...`.

---

## 8. Safe PowerShell Testing with a Real Firebase ID Token

Never hardcode real tokens or private keys in source files. To test `/api/auth/verify` and `/api/detect/news` from PowerShell using your own Firebase user account:

1. **Option A — Browser (via logged-in Frontend):**
   - Sign in on the React frontend, or check the `Test Token with FastAPI` button on `/profile`.
   - From browser DevTools (`Network` tab on any `/api/detect/*` or `/api/auth/verify` request), copy the `Bearer ...` token from `Authorization` request header into a temporary shell variable `$ID_TOKEN`.

2. **Option B — Firebase Auth REST API (PowerShell):**
   ```powershell
   $FIREBASE_WEB_API_KEY = "<your-firebase-web-api-key>"
   $cred = @{
     email = "<your-test-user-email>"
     password = "<your-test-user-password>"
     returnSecureToken = $true
   } | ConvertTo-Json

   $signIn = Invoke-RestMethod `
     -Method Post `
     -Uri "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=$FIREBASE_WEB_API_KEY" `
     -ContentType "application/json" `
     -Body $cred

   $ID_TOKEN = $signIn.idToken
   ```

3. **Verify token and call `/api/detect/news`:**
   ```powershell
   $API_BASE = "https://ai-fake-news-deepfake-backend-5it1.onrender.com" # or http://127.0.0.1:8000

   # 1. Verify ID token
   Invoke-RestMethod `
     -Method Post `
     -Uri "$API_BASE/api/auth/verify" `
     -ContentType "application/json" `
     -Body (@{ id_token = $ID_TOKEN } | ConvertTo-Json)

   # 2. Run authenticated News detection
   Invoke-RestMethod `
     -Method Post `
     -Uri "$API_BASE/api/detect/news" `
     -Headers @{ Authorization = "Bearer $ID_TOKEN" } `
     -ContentType "application/json" `
     -Body (@{
       title = "Scientists discover a new planet"
       content = "Researchers announce a new discovery and are conducting further studies to verify the findings."
     } | ConvertTo-Json)
   ```
