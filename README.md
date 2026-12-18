# AI Fake News & Deepfake Detector

Multi-modal deepfake and fake-news verification platform built with **React (Vite)**, **FastAPI**, **Firebase Authentication**, **Supabase (PostgreSQL & Storage)**, and four trained ML models (`TF-IDF + Logistic Regression`, `ViT`, `Wav2Vec2`, and `Xception + LSTM`).

---

## Architecture Overview

- **Frontend (`frontend/`):** React `19` + Vite `8` + React Router (`vercel.json` SPA rewrites) -> deployed on **Vercel**
- **Backend (`backend/`):** FastAPI + Uvicorn (`--workers 1`) -> deployed on **Render Standard (2 GB RAM)**
- **ML Models (`ml_training/models/`):** Loaded into memory once at startup via `ML_MODELS_DIR` (~`782.7 MB` on disk, ~`1.59 GB` peak RSS). Large binaries are excluded from regular GitHub commits and automatically fetched from private **Hugging Face Hub** (or **Supabase Storage**) on deployment startup when missing.
- **Auth & Persistence:** Firebase Authentication ID tokens verified server-side; detection metadata & media uploads saved in Supabase (with optional Firestore REST sync).

---

## Local Development

### 1. Backend (`http://127.0.0.1:8000`)

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (`http://localhost:5173`)

```powershell
cd frontend
npm run dev
```

---

## Production Deployment Guide (Vercel + Render)

### Step 1: Upload Trained Models to Private Hugging Face Hub

Because `image_model/model.safetensors` (`327.3 MB`) and `audio_model/best_model.pt` (`361.3 MB`) exceed GitHub's `100 MB` file limit:

1. Create a **private** Hugging Face Model repository (e.g. `your-username/ai-fake-news-deepfake-models`).
2. Create a Hugging Face **Read** access token (`Settings -> Access Tokens`).
3. Upload the contents of `ml_training/models/` preserving the exact subfolder layout:
   - `news_model/` (`tfidf_logreg_pipeline.pkl`, `model_config.json`)
   - `image_model/` (`config.json`, `model.safetensors`, `preprocessor_config.json`)
   - `audio_model/` (`best_model.pt`, `model_config.json`)
   - `video_model/` (`video_xception_lstm.keras`, `model_config.json`)
4. Example upload using `huggingface_hub`:
   ```powershell
   .\backend\.venv\Scripts\python.exe -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='ml_training/models', repo_id='YOUR_USERNAME/ai-fake-news-deepfake-models', repo_type='model', token='YOUR_HF_WRITE_TOKEN')"
   ```

### Step 2: Deploy FastAPI Backend on Render

Use the included [`render.yaml`](render.yaml) Blueprint or create a **Web Service** manually in Render:

- **Plan:** `Standard` (`2 GB RAM`, `1 CPU`) — required for TensorFlow + PyTorch + all 4 models (~`1.59 GB` peak RSS).
- **Root Directory:** `backend`
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
  ```
- **Start Command:**
  ```bash
  uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --timeout-keep-alive 75
  ```
- **Health Check Path:** `/api/health`
- **Required Render Environment Variables:**
  - `PYTHON_VERSION` = `3.11.11`
  - `FIREBASE_PROJECT_ID` = your Firebase project ID
  - `FIREBASE_SERVICE_ACCOUNT_JSON` = minified JSON string of your Firebase service account (or upload a Render Secret File and set `GOOGLE_APPLICATION_CREDENTIALS=/etc/secrets/firebase-service-account.json`)
  - `SUPABASE_URL` = `https://<project>.supabase.co`
  - `SUPABASE_SERVICE_ROLE_KEY` = your Supabase service role key
  - `SUPABASE_STORAGE_BUCKET` = `uploads`
  - `CORS_ORIGINS` = `https://your-app.vercel.app`
  - `CORS_ORIGIN_REGEX` = `^https://.*\.vercel\.app$`
  - `ML_MODELS_DIR` = `/opt/render/project/src/ml_training/models`
  - `MODEL_STORAGE_PROVIDER` = `huggingface`
  - `AUTO_DOWNLOAD_MODELS` = `true`
  - `HF_MODEL_REPO_ID` = `your-username/ai-fake-news-deepfake-models`
  - `HF_MODEL_REVISION` = `main`
  - `HF_TOKEN` = your Hugging Face Read token

### Step 3: Deploy React + Vite Frontend on Vercel

1. Import the GitHub repository in **Vercel -> Add New Project**.
2. Configure:
   - **Framework Preset:** `Vite`
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Add Vercel Environment Variable:
   - `VITE_API_BASE_URL` = `https://YOUR-BACKEND.onrender.com`
4. Deploy. [`frontend/vercel.json`](frontend/vercel.json) handles React Router SPA refreshes automatically.

### Step 4: Authorize Vercel Domain in Firebase & Update Render CORS

1. Open **Firebase Console -> Authentication -> Settings -> Authorized domains** and add your Vercel domain (e.g. `your-app.vercel.app`).
2. Confirm `CORS_ORIGINS` in Render includes your exact Vercel URL (`https://your-app.vercel.app`), then verify `https://YOUR-BACKEND.onrender.com/api/health` returns `"all_models_ready": true`.
