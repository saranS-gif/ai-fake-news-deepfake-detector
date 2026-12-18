# FastAPI Integration Guide (`ml_training` → `backend`)

All four trained models under `ml_training/models/` are now integrated into `backend/app/services/model_service.py` and preloaded at FastAPI startup via `lifespan` in `backend/app/main.py`.

> **Security & Separation Rules**
> - `ml_training/` remains strictly separated from `backend/` credentials (`firebase-service-account.json`, `firebase-key.json`, `.env`).
> - Model loading and inference stay inside `backend/app/services/model_service.py`.

---

## 1. Integrated Model Artifacts & Preprocessing Parity

| Modality | Model Artifact | Architecture | Backend Preprocessing |
| --- | --- | --- | --- |
| **Fake News** | `ml_training/models/news_model/tfidf_logreg_pipeline.pkl` | `TfidfVectorizer` + `LogisticRegression` | Combines optional `title`, `content`, `text`; strips Reuters datelines & URLs; `predict_proba` |
| **Image** | `ml_training/models/image_model/` | `ViTForImageClassification` (`model.safetensors`) | PIL validation + RGB conversion + `ViTImageProcessor` (`224×224` resize & normalize) |
| **Audio** | `ml_training/models/audio_model/best_model.pt` | `BinaryWav2Vec2Classifier` (`facebook/wav2vec2-base`) | Mono conversion, resample to `16 kHz`, circular pad/crop to `4.0 s` (`64,000` samples), utterance standardization |
| **Video** | `ml_training/models/video_model/video_xception_lstm.keras` | `TimeDistributed(Xception)` + `GAP` + `LSTM(128)` | Temp file decode with OpenCV, `10` uniform RGB `128×128` frames, `xception.preprocess_input` (`[-1, 1]`) |

---

## 2. Integrated FastAPI Endpoints

All detection endpoints require `Authorization: Bearer <firebase-id-token>`:

- `POST /api/detect/news` — Accepts `{"title": "...", "content": "..."}` or `{"text": "..."}`
- `POST /api/detect/text` — Accepts `{"text": "..."}` (preserved for frontend compatibility)
- `POST /api/detect/image` — Accepts `multipart/form-data` (`file`: `.jpg`, `.jpeg`, `.png`, `.webp`)
- `POST /api/detect/audio` — Accepts `multipart/form-data` (`file`: `.wav`, `.mp3`, `.m4a`, `.ogg`)
- `POST /api/detect/video` — Accepts `multipart/form-data` (`file`: `.mp4`, `.mov`, `.webm`)
- `GET /api/health` — Returns backend status and `models_loaded` boolean flags for `news`, `image`, `audio`, and `video`

### Response Structure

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

---

## 3. Running the Integrated Backend (PowerShell)

From `c:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector\backend`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Startup takes ~35–45 seconds on CPU to preload all four models into memory once; subsequent detection requests reuse the loaded models without reloading.
