# AI Fake News & Deepfake Detector Backend

FastAPI backend connecting the React frontend, Firebase Authentication, Supabase PostgreSQL & Storage, optional Cloud Firestore history logging, and the four trained ML models under `ml_training/models/`.

## Architecture

```text
React frontend -> FastAPI routes -> Firebase Admin (ID-token verification)
                              ├-> model_service.py -> ml_training/models/ (News, Image, Audio, Video)
                              ├-> Supabase (PostgreSQL + Storage)
                              └-> Firestore REST API (best-effort detection_history sync)
```

All detection and history endpoints require a Firebase ID token in the `Authorization: Bearer <token>` header. Uploaded media is stored in Supabase Storage; PostgreSQL contains metadata and detection results. Models are loaded once at application startup via `lifespan` in `app/main.py` and executed inside FastAPI's threadpool.

## Folder structure

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── firebase.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── image_routes.py
│   │   ├── video_routes.py
│   │   ├── audio_routes.py
│   │   ├── text_routes.py
│   │   ├── auth_routes.py
│   │   └── history_routes.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── firebase_service.py
│   │   ├── supabase_service.py
│   │   ├── storage_service.py
│   │   └── model_service.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── request_models.py
│   │   └── response_models.py
│   └── utils/
│       ├── __init__.py
│       ├── file_validation.py
│       └── helpers.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
└── README.md
```

## Install and run (PowerShell)

From `c:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector\backend`:

```powershell
# Using the preconfigured backend virtual environment:
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Or create a fresh environment from requirements.txt:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

> **Startup Note:** Loading all four ML models (`TF-IDF+LR`, `ViT`, `Wav2Vec2`, and `Xception+LSTM`) once at startup takes ~35–45 seconds on CPU before `/api/health` begins serving. Swagger UI is at `http://127.0.0.1:8000/docs`.

## Firebase & Supabase setup

1. Create a Firebase project and enable Authentication. If using Firestore history sync (`detection_history` collection), also enable the **Cloud Firestore API** in Google Cloud Console for your Firebase project.
2. Create a Supabase project and a Storage bucket matching `SUPABASE_STORAGE_BUCKET` in `backend/.env`.
3. Place your Firebase service account JSON at `backend/firebase-service-account.json` (local dev) or set `FIREBASE_SERVICE_ACCOUNT_JSON` / Render Secret File `GOOGLE_APPLICATION_CREDENTIALS` in production (never commit credentials to Git).
4. Set `FIREBASE_PROJECT_ID`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_STORAGE_BUCKET`, `CORS_ORIGINS`, and (for Render) `ML_MODELS_DIR`, `MODEL_STORAGE_PROVIDER`, `HF_MODEL_REPO_ID`, and `HF_TOKEN`. See `backend/.env.example` and the root `README.md` for full Render deployment instructions.
5. Create these PostgreSQL tables in Supabase:

```sql
create table public.users (
  firebase_uid text primary key,
  name text,
  email text,
  created_at timestamptz not null default now()
);

create table public.detection_results (
  id uuid primary key default gen_random_uuid(),
  firebase_uid text not null references public.users(firebase_uid),
  file_name text,
  file_url text,
  storage_path text,
  detection_type text not null check (detection_type in ('image', 'video', 'audio', 'text')),
  result text not null check (result in ('REAL', 'FAKE', 'AI_GENERATED', 'UNCERTAIN')),
  confidence double precision not null check (confidence >= 0 and confidence <= 1),
  status text not null,
  created_at timestamptz not null default now()
);

create index detection_results_user_created_at_idx
  on public.detection_results (firebase_uid, created_at desc);
```

## API endpoints

| Method | Endpoint | Authentication | Purpose |
| --- | --- | --- | --- |
| GET | `/api/health` | None | Health status and `models_loaded` readiness map |
| POST | `/api/auth/verify` | Firebase ID token | Verify token and sync user profile |
| POST | `/api/detect/news` | Bearer ID token | Classify news `title`/`content` or `text` as `REAL` or `FAKE` |
| POST | `/api/detect/text` | Bearer ID token | Classify news `text` (frontend-compatible alias) |
| POST | `/api/detect/image` | Bearer ID token | Classify uploaded image (`.jpg`, `.jpeg`, `.png`, `.webp`) |
| POST | `/api/detect/audio` | Bearer ID token | Classify uploaded audio (`.wav`, `.mp3`, `.m4a`, `.ogg`) |
| POST | `/api/detect/video` | Bearer ID token | Classify uploaded video (`.mp4`, `.mov`, `.webm`) |
| GET | `/api/history/{user_id}` | Bearer ID token | List the caller's own history (`403` for other users) |
| GET | `/api/result/{result_id}` | Bearer ID token | Fetch one caller-owned result (`403` for other users) |

## Example response

```json
{
  "success": true,
  "result_id": "17",
  "detection_type": "audio",
  "result": "FAKE",
  "prediction": "FAKE",
  "confidence": 0.9222,
  "message": "AI-generated audio detected",
  "file_name": "fake_sample.wav",
  "file_url": "https://...",
  "created_at": "2026-12-16T13:12:00Z"
}
```
