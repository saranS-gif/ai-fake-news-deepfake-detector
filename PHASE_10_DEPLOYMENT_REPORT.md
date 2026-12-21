# Phase 10 — Live Render Deployment & Production Integration Report

**Project:** AI Fake News & Deepfake Detector  
**Branch:** `main.my-web-site` (`origin`: `https://github.com/saranS-gif/ai-fake-news-deepfake-detector.git`)  
**Scope:** Production audit, private Hugging Face storage verification, CORS/security hardening, Render/Vercel configuration validation, and complete deployment runbook.

---

## 1. Deployment Status Overview

| Component / Platform | Status | Honest Evidence |
| --- | --- | --- |
| **Backend Code & Config (`backend/`, `render.yaml`)** | **Verified Locally** | `compileall`, `pip check`, lazy `get_model_status()`, live `uvicorn --reload` `/api/health`, and `pytest` suite passing locally |
| **Private Hugging Face Storage (`MohamedThariqN/ai-fake-news-deepfake-models`)** | **Verified Live** | Verified private repo (`HF_PRIVATE: True`) contains all model weights (`782.68 MB` total); live `ensure_model_available("news")` downloaded `tfidf_logreg_pipeline.pkl` (`1,196,333 bytes`) + `model_config.json` (`176 bytes`) cleanly into temp storage |
| **Frontend Vite Production Build (`frontend/`)** | **Verified Locally** | Configured with `vercel.json` SPA rewrites, `VITE_API_BASE_URL`, `401` forced Firebase token refresh, and no localhost URLs in production `dist/` |
| **Live Render Cloud Deploy** | **Blocked / Awaiting User Action** | No Render CLI (`render`) or `RENDER_API_KEY` is configured on this machine; unpushed Phase 8–10 backend commits must first be pushed to GitHub (`main.my-web-site`) and deployed from Render Dashboard |
| **Live Vercel Cloud Deploy** | **Blocked / Awaiting User Action** | No Vercel CLI (`vercel`) or `VERCEL_TOKEN` is configured on this machine; deploy from Vercel Dashboard once Render URL is live |

---

## 2. Changes Made in Phase 10

1. **`backend/app/config.py`**
   - Filtered wildcard `"*"` out of `CORS_ORIGINS` (`allow_credentials=True` must never pair with unrestricted wildcard origins).
   - Added `_clean_env()` to trim accidental whitespace/quotes around `MODEL_STORAGE_PROVIDER`, `HF_MODEL_REPO_ID`, `HF_MODEL_REVISION`, `HF_TOKEN`, `SUPABASE_MODELS_BUCKET`, and `SUPABASE_MODELS_PREFIX`.
   - Added `MODEL_DOWNLOAD_MAX_RETRIES` (default `3`) and `MODEL_DOWNLOAD_RETRY_DELAY` (default `2.0s`).
2. **`backend/app/services/model_storage.py`**
   - Updated `find_missing_files()` / `find_missing_model_files()` to treat **0-byte truncated/corrupt artifacts** (`st_size == 0`) as missing so partial failed downloads recover automatically.
   - Added exponential/linear backoff retries (`MODEL_DOWNLOAD_MAX_RETRIES`) for transient Hugging Face and Supabase network failures while skipping retries on `401`/`403`/`404`/missing-repo errors and cleaning 0-byte placeholders before retry.
   - Avoided logging sensitive tokens or raw exception strings containing credentials externally.
3. **`render.yaml` & `backend/.env.example`**
   - Replaced permissive `CORS_ORIGIN_REGEX: "^https://.*\\.vercel\\.app$"` in `render.yaml` with `sync: false` (explicitly configure `CORS_ORIGINS` or a project-scoped regex in Render Dashboard rather than allowing arbitrary `*.vercel.app` origins).
   - Preserved `plan: free` from commit `f17a40b` with explicit inline warning noting its `512 MB RAM` limit vs Image/Audio/Video requirements (`Standard 2 GB` / `Pro 4 GB`).
4. **Tests (`backend/tests/test_artifacts_and_storage.py`, `backend/tests/test_evaluation_and_security.py`)**
   - Added unit regression tests for `0`-byte recovery, transient HF download retry/recovery, and wildcard `*` stripping in `CORS_ORIGINS`.

---

## 3. Private Model Storage Audit & Artifact Sizes

Inspected `MohamedThariqN/ai-fake-news-deepfake-models` (`private = True`) and local `ml_training/models/`:

| Modality | Files | Disk Size | Status on Private HF Repo |
| --- | --- | --- | --- |
| **News** | `tfidf_logreg_pipeline.pkl`, `model_config.json` | `1.14 MB` | Present (`1,196,333` + `176` bytes); live download tested & passed |
| **Image** | `model.safetensors`, `config.json`, `preprocessor_config.json` (+ training metadata) | `327.33 MB` | Present (`343,223,968` bytes weights) |
| **Audio** | `best_model.pt`, `model_config.json` | `361.28 MB` | Present (`378,823,214` bytes weights) |
| **Video** | `video_xception_lstm.keras`, `model_config.json` | `92.93 MB` | Present (`97,446,049` bytes weights); updated `model_config.json` (`"output_type": "probabilities"`) is kept in Git and auto-detected by `model_service.py` |
| **Total** | — | **`782.68 MB`** | Too large for regular Git (`>100 MB` files); excluded by `.gitignore` and fetched cleanly via HF Hub |

---

## 4. Render Memory & Plan Evaluation

Measured locally on Windows Python `3.9.6` (`backend/.venv`, `--workers 1`, lazy TensorFlow loading):

| Runtime Stage | Measured Working Set | Measured Peak Working Set | Render `free` (`512 MB`) | Render `standard` (`2 GB`) | Render `pro` (`4 GB`) |
| --- | --- | --- | --- | --- | --- |
| Startup + `/api/health` (`USE_TF=0`) | `317.39 MB` | `317.39 MB` | Fits (`<512 MB`) | Fits | Fits |
| After News (`TF-IDF+LR`) | `~355 MB` est. (`+37.45 MB` delta) | `~355 MB` est. | Tight (~`150 MB` left) | Fits comfortably | Fits comfortably |
| After Image (`ViT`) | `~716 MB` est. (`880.94 MB` pre-`USE_TF=0`) | `~719 MB` est. | **OOM (>512 MB)** | Fits comfortably | Fits comfortably |
| After Audio (`Wav2Vec2`) | `~1,466 MB` est. (`1,630.99 MB` pre-`USE_TF=0`) | `~1,474 MB` est. | **OOM (>512 MB)** | Tight under load | Fits comfortably |
| After Video (`Xception+LSTM`, all 4 loaded) | `1,901.48 MB` | `1,953.16 MB` (`~1.91 GiB`) | **OOM (>512 MB)** | **Very tight (`~95 MB` headroom)** | **Recommended (`~2 GB` headroom)** |

**Conclusion:**
- `plan: free` (`512 MB`) can boot `/api/health` and potentially execute News-only requests, but **will crash with Out-Of-Memory (Exit 137) when Image, Audio, or Video endpoints are called**.
- `plan: standard` (`2 GB`, `--workers 1`) can handle limited sequential requests if all 4 models stay within `1.91 GiB`, though concurrent heavy Video+Audio uploads risk hitting `2 GB`.
- `plan: pro` (`4 GB`, `--workers 1`) is recommended for reliable production execution across all four modalities.

---

## 5. Held-Out Model Accuracy Summary & Limitations

From `backend/model_evaluation_results.json` (actual `model_service` execution on unseen `test` splits):

- **News (`5,865` test samples):** `98.31%` accuracy (`FPR=0.97%`, `FNR=2.53%`, `eval=16.06s`)
- **Audio (`90` test samples):** `96.67%` accuracy (`FPR=2.22%`, `FNR=4.44%`, `eval=40.20s`)
- **Image (`600` test samples):** `64.17%` accuracy (`FPR=14.00%`, `FNR=57.67%`, `eval=151.84s`) — *experimental; not production-accurate*
- **Video (`44` test samples):** `59.09%` accuracy (`FPR=50.00%`, `FNR=31.82%`, `eval=125.18s`) — *experimental; high false-positive rate on held-out real videos*

All outputs remain probabilistic AI predictions and must never be presented as guaranteed truth.

---

## 6. Render Environment Variable Checklist

Set these exact variables in Render (`Root Directory: backend`, `Start Command: uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --timeout-keep-alive 75`):

| Variable Name | Required | Example / Recommended Value |
| --- | --- | --- |
| `PYTHON_VERSION` | Yes | `3.11.11` |
| `ENVIRONMENT` | Yes | `production` |
| `DEBUG` | Yes | `false` |
| `ENABLE_API_DOCS` | Yes | `false` |
| `LOG_LEVEL` | Yes | `INFO` |
| `ML_MODELS_DIR` | Yes | `/opt/render/project/src/ml_training/models` |
| `MODEL_STORAGE_PROVIDER` | Yes | `huggingface` |
| `AUTO_DOWNLOAD_MODELS` | Yes | `true` |
| `HF_MODEL_REPO_ID` | Yes | `MohamedThariqN/ai-fake-news-deepfake-models` |
| `HF_MODEL_REVISION` | Yes | `main` |
| `HF_TOKEN` | Yes | *(Hugging Face Read Token `hf_...` — set as secret in Render Dashboard)* |
| `FIREBASE_PROJECT_ID` | Yes | `<your-firebase-project-id>` |
| `FIREBASE_SERVICE_ACCOUNT_JSON` | Yes | *(Single-line JSON of Firebase Admin service account — OR Render Secret File + `GOOGLE_APPLICATION_CREDENTIALS`)* |
| `SUPABASE_URL` | Yes | `https://<your-project>.supabase.co` |
| `SUPABASE_SERVICE_ROLE_KEY` | Yes | *(Supabase `service_role` secret key)* |
| `SUPABASE_STORAGE_BUCKET` | Yes | `uploads` |
| `CORS_ORIGINS` | Yes | `https://your-vercel-app.vercel.app` |
| `CORS_ORIGIN_REGEX` | Optional | *(Leave blank, or use project-scoped preview regex such as `^https://your-vercel-app(-[a-z0-9-]+)?\.vercel\.app$`)* |
| `MAX_UPLOAD_SIZE_MB` | Yes | `100` |

---

## 7. Required User Actions to Go Live

1. **Review & Push Safe Changes to GitHub (`main.my-web-site`):**
   ```powershell
   cd C:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector
   git status --short
   git add .gitignore README.md render.yaml backend ml_training
   git status --short
   # Verify NO .env, NO *service-account*.json, NO .venv, NO ml_training/datasets, NO *.safetensors/*.pt/*.keras/*.pkl are staged
   git commit -m "Harden Phase 9-10 evaluation, memory, model storage retry, and CORS"
   git push origin main.my-web-site
   ```
   *(Do not stage `backend/firebase-service-account.json*` or `backend/.env` — `.gitignore` excludes them.)*
2. **Deploy Backend on Render:**
   - Create/update Web Service from `render.yaml` (or Root Directory `backend`) on branch `main.my-web-site`.
   - Upgrade **Instance Type** from `Free` (`512 MB`) to **`Standard` (`2 GB`)** or **`Pro` (`4 GB`)** before testing Image/Audio/Video endpoints.
   - Populate all secret env vars from Section 6 in Render Dashboard and trigger **Manual Deploy**.
3. **Verify Live Render Service:**
   - `GET https://<YOUR-RENDER-URL>/api/health` -> verify HTTP `200`, `all_models_ready` boolean.
   - Test `/api/auth/verify` (invalid/valid Firebase token) and run one real request on `/api/detect/news`, `/api/detect/image`, `/api/detect/audio`, `/api/detect/video` while monitoring Render Memory metrics.
4. **Deploy Frontend on Vercel & Finalize Auth/CORS:**
   - Deploy `frontend/` on Vercel with `VITE_API_BASE_URL=https://<YOUR-RENDER-URL>` (no trailing slash).
   - Add `<your-app>.vercel.app` to **Firebase Console -> Authentication -> Settings -> Authorized domains**.
   - Set `CORS_ORIGINS=https://<your-app>.vercel.app` on Render.

---

## 8. Verification Summary (Local Run)

- `python -m compileall app`: Passed
- `python -m pip check`: Passed (`No broken requirements found.`)
- `python -m pytest tests -v`: Passed (`24/24` tests, including private HF retry recovery, 0-byte artifact recovery, CORS wildcard strip, lazy TF guard, confidence normalization, real model inference, concurrency, and endpoint security)
- `from app.services.model_service import get_model_status`: Passed (`loaded: False` lazy state confirmed)
- Live private HF Hub download (`ensure_model_available("news")`): Passed (`2.46s`, `1,196,333 bytes`)
- Live `uvicorn app.main:app --reload` `/api/health`: Passed (`200 OK`)
- Live Render / Vercel cloud URLs: **Not yet verified** (pending user GitHub push & cloud dashboard deployment).
