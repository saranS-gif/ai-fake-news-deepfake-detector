# Frontend Integration Guide – AI Fake News & Deepfake Detector API

This guide documents the complete REST API contract, Firebase authentication requirements, CORS setup, request/response schemas, error formats, and browser `fetch()` examples for integrating the React frontend with the FastAPI backend.

---

## 1. Backend Base URL & Startup Commands

### Base URL (Local Development)

- **API Base URL:** `http://127.0.0.1:8000` (or `http://localhost:8000`)
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

### Start the Backend (Windows PowerShell)

```powershell
cd c:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Or without activating the virtual environment:

```powershell
cd c:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

> **Startup Readiness Note:** At server startup (`lifespan` in `app/main.py`), all four ML models (`TF-IDF+LR`, `ViT`, `Wav2Vec2`, and `Xception+LSTM`) are loaded into memory once. On CPU, startup takes approximately **30–45 seconds** before `/api/health` responds.

---

## 2. CORS Configuration & Local Development

CORS is configured in `backend/app/main.py` using `CORS_ORIGINS` from `backend/app/config.py` / `backend/.env`:

- **Default Allowed Origins:** `http://localhost:3000`, `http://localhost:5173`
- **Allowed Credentials:** `true`
- **Allowed Methods:** `*`
- **Allowed Headers:** `*`

If your Vite/React dev server runs on `http://127.0.0.1:5173` or another origin/port, add it to `CORS_ORIGINS` in `backend/.env`:

```env
CORS_ORIGINS=http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173
```

---

## 3. Authentication Requirements (Firebase ID Token)

All detection, history, and single-result endpoints require a valid **Firebase Authentication ID token** in the HTTP `Authorization` header:

```text
Authorization: Bearer <firebase_id_token>
```

The backend verifies tokens using `firebase_admin.auth.verify_id_token(id_token, check_revoked=True, clock_skew_seconds=10)` and automatically syncs the authenticated user's profile (`firebase_uid`, `name`, `email`) into Supabase.

In the Firebase Web SDK (v9+ modular), retrieve the fresh ID token before making API requests:

```javascript
import { getAuth } from "firebase/auth";

async function getAuthHeaders(extraHeaders = {}) {
  const user = getAuth().currentUser;
  if (!user) {
    throw new Error("User is not signed in");
  }
  const idToken = await user.getIdToken();
  return {
    Authorization: `Bearer ${idToken}`,
    ...extraHeaders,
  };
}
```

> **Note:** Do **not** manually set the `Content-Type` header when sending `FormData` with `fetch()`. The browser must automatically set `multipart/form-data; boundary=...`.

---

## 4. Common Response & Error Formats

### Standard Detection Response (`DetectionResponse`)

Returned by `/api/detect/news`, `/api/detect/text`, `/api/detect/image`, `/api/detect/audio`, `/api/detect/video`, and `/api/result/{result_id}`:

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
  "file_url": "https://<project>.supabase.co/storage/v1/object/public/uploads/...",
  "created_at": "2026-12-16T13:12:00.123456+00:00"
}
```

Field reference:
- `success` (`boolean`): Always `true` on `200 OK`.
- `result_id` (`string`): Database record identifier.
- `detection_type` (`"image" | "video" | "audio" | "text" | "news"`).
- `result` & `prediction` (`"REAL" | "FAKE" | "AI_GENERATED" | "UNCERTAIN"`): Both carry the predicted class label (`REAL` or `FAKE` for the four current models).
- `confidence` (`number`, `0.0` to `1.0`): Model probability for the predicted class (not proof of truth/authenticity).
- `message` (`string`): Human-readable summary (e.g., `"Fake news detected"`, `"Authentic image detected"`).
- `file_name` (`string | null`): Original filename for media uploads; `null` for text/news.
- `file_url` (`string | null`): Public Supabase Storage URL for uploaded media; `null` for text/news or fallback mode.
- `created_at` (`string`, ISO-8601 UTC timestamp).

### Standard Error Responses

All exceptions are normalized by `app/main.py`:

- **Standard HTTP Errors (`400`, `401`, `403`, `404`, `413`, `415`, `500`, `502`, `503`):**
  ```json
  {
    "success": false,
    "error": "Invalid or expired Firebase ID token"
  }
  ```
- **Request Schema Validation Errors (`422`):**
  ```json
  {
    "success": false,
    "error": "Invalid request",
    "details": [
      {
        "type": "value_error",
        "loc": ["body"],
        "msg": "Value error, Provide non-empty 'text' or news 'title'/'content'"
      }
    ]
  }
  ```

---

## 5. Complete API Endpoint Reference

### Summary Table

| Method | Endpoint | Auth Required | Input Format |
| --- | --- | --- | --- |
| `GET` | `/api/health` | No | None |
| `POST` | `/api/auth/verify` | Firebase ID token in JSON body | `application/json` |
| `GET` | `/api/auth/verify` | Bearer token in header | None |
| `POST` | `/api/detect/news` | Bearer token in header | `application/json` |
| `POST` | `/api/detect/text` | Bearer token in header | `application/json` |
| `POST` | `/api/detect/image` | Bearer token in header | `multipart/form-data` (`file`) |
| `POST` | `/api/detect/audio` | Bearer token in header | `multipart/form-data` (`file`) |
| `POST` | `/api/detect/video` | Bearer token in header | `multipart/form-data` (`file`) |
| `GET` | `/api/history/{user_id}` | Bearer token in header | Query param `limit` (`1..500`, default `100`) |
| `GET` | `/api/result/{result_id}` | Bearer token in header | Path param `result_id` |

---

### 5.1 Health Check — `GET /api/health`

Checks backend availability and confirms whether all four ML models loaded at startup.

- **Authentication:** None
- **200 OK Response:**
  ```json
  {
    "status": "success",
    "message": "AI Fake Detection Backend is running",
    "models_loaded": {
      "news": true,
      "image": true,
      "audio": true,
      "video": true
    }
  }
  ```

```javascript
const res = await fetch("http://127.0.0.1:8000/api/health");
const health = await res.json();
```

---

### 5.2 Verify Firebase Token — `POST /api/auth/verify`

Verifies a Firebase ID token, syncs the user into Supabase `users`, and returns the verified `user_id` and `email`.

- **Authentication:** `id_token` inside JSON request body (or use `GET /api/auth/verify` with `Authorization: Bearer <id_token>`)
- **Request Body (`application/json`):**
  - `id_token` (`string`, required, `min_length=1`)
  ```json
  {
    "id_token": "<firebase_id_token>"
  }
  ```
- **200 OK Response:**
  ```json
  {
    "success": true,
    "user_id": "IIxob7rNdvUWYmAYlfm1AZ3nOZk1",
    "email": "user@example.com"
  }
  ```
- **Possible Errors:** `401` (invalid/expired/revoked token), `422` (missing/empty `id_token`), `503` (Firebase unavailable).

```javascript
const user = getAuth().currentUser;
const idToken = await user.getIdToken();

const res = await fetch("http://127.0.0.1:8000/api/auth/verify", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ id_token: idToken }),
});
const authData = await res.json();
```

---

### 5.3 Fake News / Text Detection — `POST /api/detect/news` & `POST /api/detect/text`

Both endpoints run the trained TF-IDF + Logistic Regression fake news model (`ml_training/models/news_model/tfidf_logreg_pipeline.pkl`).

- `/api/detect/news` returns `"detection_type": "news"`.
- `/api/detect/text` returns `"detection_type": "text"` (preserved for existing frontend compatibility).

- **Authentication:** `Authorization: Bearer <firebase_id_token>`
- **Request Body (`application/json`):**
  At least one non-empty string field is required (`TextDetectionRequest`). Maximum combined length is `100,000` characters:
  - `title` (`string | null`, optional, max `2,000` chars)
  - `content` (`string | null`, optional, max `100,000` chars)
  - `text` (`string | null`, optional, max `100,000` chars)

  Example payloads:
  ```json
  {
    "title": "Breaking Headline Here",
    "content": "Full news article body text here..."
  }
  ```
  or
  ```json
  {
    "text": "Combined news headline or article body..."
  }
  ```
- **200 OK Response (`/api/detect/news`):**
  ```json
  {
    "success": true,
    "result_id": "12",
    "detection_type": "news",
    "result": "FAKE",
    "prediction": "FAKE",
    "confidence": 0.9922,
    "message": "Fake news detected",
    "file_name": null,
    "file_url": null,
    "created_at": "2026-12-16T13:12:00.123456+00:00"
  }
  ```
- **Possible Errors:**
  - `400`: Text contains no usable tokens after preprocessing.
  - `401`: Missing, invalid, expired, or revoked Firebase Bearer token.
  - `422`: Empty payload or combined text > `100,000` characters.
  - `502`: Model inference failure.
  - `503`: Model unavailable / Firebase service error.

```javascript
async function detectNews({ title, content, text }) {
  const headers = await getAuthHeaders({ "Content-Type": "application/json" });
  const res = await fetch("http://127.0.0.1:8000/api/detect/news", {
    method: "POST",
    headers,
    body: JSON.stringify({ title, content, text }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "News detection failed");
  return data;
}
```

*(Replace `/api/detect/news` with `/api/detect/text` if using `detection_type: "text"`.)*

---

### 5.4 Image Deepfake Detection — `POST /api/detect/image`

Runs the trained Vision Transformer (`ViTForImageClassification`) model.

- **Authentication:** `Authorization: Bearer <firebase_id_token>`
- **Request Format:** `multipart/form-data`
- **Required Form Field:** `file`
- **Accepted Extensions & MIME Types (`MAX_UPLOAD_SIZE_MB = 100`):**
  - `.jpg`, `.jpeg` (`image/jpeg`)
  - `.png` (`image/png`)
  - `.webp` (`image/webp`)
- **200 OK Response:**
  ```json
  {
    "success": true,
    "result_id": "15",
    "detection_type": "image",
    "result": "FAKE",
    "prediction": "FAKE",
    "confidence": 0.7199,
    "message": "Deepfake image detected",
    "file_name": "face_sample.jpg",
    "file_url": "https://<project>.supabase.co/storage/v1/object/public/uploads/...",
    "created_at": "2026-12-16T13:12:00.123456+00:00"
  }
  ```
- **Possible Errors:**
  - `400`: Uploaded file is empty (`0 bytes`) or corrupted/unreadable image.
  - `401`: Missing/invalid Firebase Bearer token.
  - `413`: File exceeds `100 MB`.
  - `415`: Unsupported file extension or MIME type mismatch with extension.
  - `422`: Missing `file` form field.
  - `502` / `503`: Inference failure / model or Firebase unavailable.

```javascript
async function detectImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const headers = await getAuthHeaders();
  const res = await fetch("http://127.0.0.1:8000/api/detect/image", {
    method: "POST",
    headers,
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Image detection failed");
  return data;
}
```

---

### 5.5 Audio Deepfake Detection — `POST /api/detect/audio`

Runs the trained PyTorch `BinaryWav2Vec2Classifier` model (`16 kHz`, `4.0s` window).

- **Authentication:** `Authorization: Bearer <firebase_id_token>`
- **Request Format:** `multipart/form-data`
- **Required Form Field:** `file`
- **Accepted Extensions & MIME Types (`MAX_UPLOAD_SIZE_MB = 100`):**
  - `.wav` (`audio/wav`, `audio/x-wav`)
  - `.mp3` (`audio/mpeg`, `audio/mp3`)
  - `.m4a` (`audio/mp4`, `audio/x-m4a`)
  - `.ogg` (`audio/ogg`, `application/ogg`)
- **200 OK Response:**
  ```json
  {
    "success": true,
    "result_id": "17",
    "detection_type": "audio",
    "result": "FAKE",
    "prediction": "FAKE",
    "confidence": 0.9222,
    "message": "AI-generated audio detected",
    "file_name": "voice_clip.wav",
    "file_url": "https://<project>.supabase.co/storage/v1/object/public/uploads/...",
    "created_at": "2026-12-16T13:12:00.123456+00:00"
  }
  ```
- **Possible Errors:** `400` (empty/corrupt audio), `401`, `413`, `415`, `422`, `502`, `503`.

```javascript
async function detectAudio(file) {
  const formData = new FormData();
  formData.append("file", file);

  const headers = await getAuthHeaders();
  const res = await fetch("http://127.0.0.1:8000/api/detect/audio", {
    method: "POST",
    headers,
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Audio detection failed");
  return data;
}
```

---

### 5.6 Video Deepfake Detection — `POST /api/detect/video`

Runs the trained Keras `Xception + LSTM` model (`10` sampled frames resized to `128x128`).

- **Authentication:** `Authorization: Bearer <firebase_id_token>`
- **Request Format:** `multipart/form-data`
- **Required Form Field:** `file`
- **Accepted Extensions & MIME Types (`MAX_UPLOAD_SIZE_MB = 100`):**
  - `.mp4` (`video/mp4`)
  - `.mov` (`video/quicktime`)
  - `.webm` (`video/webm`)
- **200 OK Response:**
  ```json
  {
    "success": true,
    "result_id": "19",
    "detection_type": "video",
    "result": "FAKE",
    "prediction": "FAKE",
    "confidence": 0.51,
    "message": "Deepfake video detected",
    "file_name": "clip.mp4",
    "file_url": "https://<project>.supabase.co/storage/v1/object/public/uploads/...",
    "created_at": "2026-12-16T13:12:00.123456+00:00"
  }
  ```
- **Possible Errors:** `400` (empty/corrupt video or zero readable frames), `401`, `413`, `415`, `422`, `502`, `503`.

```javascript
async function detectVideo(file) {
  const formData = new FormData();
  formData.append("file", file);

  const headers = await getAuthHeaders();
  const res = await fetch("http://127.0.0.1:8000/api/detect/video", {
    method: "POST",
    headers,
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Video detection failed");
  return data;
}
```

---

### 5.7 Detection History — `GET /api/history/{user_id}`

Returns the authenticated user's newest detection records first. Callers can only request their own `user_id` (`uid`).

- **Authentication:** `Authorization: Bearer <firebase_id_token>`
- **Path Parameter:** `user_id` (must match the caller's Firebase `uid`)
- **Query Parameter:** `limit` (optional integer, `1 <= limit <= 500`, default `100`)
- **200 OK Response (`HistoryResponse`):**
  ```json
  {
    "success": true,
    "results": [
      {
        "success": true,
        "result_id": "19",
        "detection_type": "video",
        "result": "FAKE",
        "prediction": "FAKE",
        "confidence": 0.51,
        "message": "Deepfake video detected",
        "file_name": "clip.mp4",
        "file_url": "https://<project>.supabase.co/storage/v1/object/public/uploads/...",
        "created_at": "2026-12-16T13:12:00.123456+00:00"
      }
    ]
  }
  ```
- **Possible Errors:**
  - `401`: Missing or invalid Firebase Bearer token.
  - `403`: `"You can only access your own history"` when `user_id !== caller.uid`.
  - `422`: `limit` out of bounds (`< 1` or `> 500`).

```javascript
async function fetchDetectionHistory(limit = 100) {
  const user = getAuth().currentUser;
  const headers = await getAuthHeaders();
  const res = await fetch(
    `http://127.0.0.1:8000/api/history/${encodeURIComponent(user.uid)}?limit=${limit}`,
    { headers }
  );
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to fetch history");
  return data.results;
}
```

---

### 5.8 Single Detection Result — `GET /api/result/{result_id}`

Fetches a single detection record owned by the authenticated user.

- **Authentication:** `Authorization: Bearer <firebase_id_token>`
- **Path Parameter:** `result_id`
- **200 OK Response:** `DetectionResponse`
- **Possible Errors:**
  - `401`: Missing or invalid Firebase Bearer token.
  - `403`: `"You can only access your own results"` when the record belongs to another user.
  - `404`: `"Detection result not found"`.

```javascript
async function fetchDetectionResult(resultId) {
  const headers = await getAuthHeaders();
  const res = await fetch(
    `http://127.0.0.1:8000/api/result/${encodeURIComponent(resultId)}`,
    { headers }
  );
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to fetch result");
  return data;
}
```

---

## 6. Database & History Persistence Notes

- **Primary Database & Storage:** Detection records are persisted in Supabase `public.detection_results` and uploaded media files are stored in the Supabase Storage bucket `uploads`. Note: `/api/detect/news` persists `detection_type: "text"` in `public.detection_results` to match its PostgreSQL `CHECK` constraint while returning `detection_type: "news"` in the API response. Immediate media upload responses include `file_name` and the Supabase Storage `file_url`; if your Supabase `public.detection_results` table only contains core columns (without `file_name` and `file_url`), subsequent `GET /api/history/{user_id}` and `GET /api/result/{result_id}` responses will return `null` for `file_name` and `file_url` until those columns are added to the table.
- **Fallback Store:** If Supabase is temporarily unreachable or paused, detections fall back seamlessly to a local temporary store (`ai_detector_history_fallback.json` in the OS temp folder) so frontend testing is not blocked.
- **Cloud Firestore (`detection_history` collection):** Best-effort Firestore REST persistence is wired in `app/services/firebase_service.py`, with automatic fail-fast fallback if the API is not enabled. To enable Firestore history sync in Google Cloud:
  1. Open Google Cloud Console for the Firebase project and enable the **Cloud Firestore API**.
  2. Create the `(default)` Firestore database in Native mode.
  3. Ensure the backend service account has `Cloud Datastore User` (`roles/datastore.user`) permissions.
