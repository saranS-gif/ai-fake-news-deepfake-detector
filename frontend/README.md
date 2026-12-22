# AI Fake News & Deepfake Detector - Frontend

A production-ready React + Vite frontend for multi-modal fake news and deepfake detection across images, videos, audio tracks, and textual claims.

---

## 1. Project Description

The **AI Fake News & Deepfake Detector** provides an intuitive, high-integrity dashboard for digital forensics investigators, journalists, and researchers. It enables users to submit media files or text statements, which are securely verified and passed to a FastAPI backend. The FastAPI backend orchestrates file storage in Supabase and invokes deep learning models to assess whether content is authentic (`REAL`), manipulated (`FAKE`), or synthetically generated (`AI_GENERATED`).

---

## 2. Technology Stack

- **Framework**: React 19 + Vite (JavaScript, JSX)
- **Styling**: Modern Vanilla CSS with CSS custom properties (Design System)
- **Routing**: React Router v7 (`react-router-dom`)
- **HTTP Client**: Axios (with Bearer Token request interceptor & normalized error handling)
- **Authentication**: Firebase Authentication (SDK v12, email/password, ID token verification)
- **Backend API**: Python FastAPI (`http://127.0.0.1:8000`)
- **Database & Storage (Backend-managed)**: Supabase PostgreSQL & Supabase Storage (accessed exclusively via FastAPI, never directly from React)

---

## 3. Architecture & Data Flow

```text
USER (React Frontend)
  ↓
Firebase Authentication (User Login/Register)
  ↓
Firebase ID Token (Bearer Token)
  ↓
FastAPI Backend (POST/GET /api/...)
  ↓
┌───────────────────────┬──────────────────────┐
↓                       ↓                      ↓
Supabase PostgreSQL     Supabase Storage       AI/ML Inference Model
(User & Scan Records)   (Uploaded Media)       (Feature Extraction & Classification)
↓                       ↓                      ↓
└───────────────────────┴──────────────────────┘
  ↓
FastAPI Response (JSON)
  ↓
React ResultCard (Probabilistic Verdict & Confidence Score)
```

> **Strict Security Separation**:
> - React **never** connects directly to Supabase.
> - No database credentials, Supabase service keys, or private Firebase Admin keys exist in the frontend.
> - Passwords are never stored anywhere in state or local storage.
> - Detection predictions are never faked or hardcoded in React; they strictly display genuine FastAPI backend responses.

---

## 4. Frontend Setup & Installation

### Prerequisites
- Node.js (v18+ or v20+)
- npm (v9+)

### Installation
From the repository root:
```bash
cd frontend
npm install
```

### Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Contents of `.env`:
```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

---

## 5. Run Commands

To start the Vite development server:
```bash
npm run dev
```
The frontend will run at: **http://localhost:5173**

To build for production:
```bash
npm run build
```

To preview the production build:
```bash
npm run preview
```

---

## 6. Folder Structure

```text
frontend/
├── public/
│   └── favicon.svg
├── src/
│   ├── assets/
│   ├── components/
│   │   ├── DetectionCard.jsx      # Visual card linking to detection modalities
│   │   ├── ErrorMessage.jsx       # User-friendly error alert banner with retry/dismiss
│   │   ├── FileUpload.jsx         # Drag & drop, validation, preview, and removal
│   │   ├── LoadingSpinner.jsx     # Configurable loading indicator
│   │   ├── Navbar.jsx             # Top bar with responsive mobile navigation drawer
│   │   ├── ProtectedRoute.jsx     # Route guard with session verification
│   │   ├── ResultCard.jsx         # Verdict, confidence gauge, and metadata card
│   │   └── Sidebar.jsx            # App navigation sidebar
│   ├── context/
│   │   └── AuthContext.jsx        # Firebase auth listener and session state
│   ├── hooks/
│   │   └── useAuth.js             # Hook exposing user, loading, and logout
│   ├── pages/
│   │   ├── AudioDetectionPage.jsx # Audio/voice clone detection (/detect/audio)
│   │   ├── DashboardPage.jsx      # Overview with backend-driven statistics (/dashboard)
│   │   ├── HistoryPage.jsx        # Audit log of past scans (/history)
│   │   ├── ImageDetectionPage.jsx # Deepfake image detection (/detect/image)
│   │   ├── LandingPage.jsx        # Product landing page (/)
│   │   ├── LoginPage.jsx          # Firebase sign-in (/login)
│   │   ├── ProfilePage.jsx        # Account details & token verification (/profile)
│   │   ├── RegisterPage.jsx       # Account registration (/register)
│   │   ├── TextDetectionPage.jsx  # Fake news NLP detection (/detect/text)
│   │   └── VideoDetectionPage.jsx # Deepfake video detection (/detect/video)
│   ├── services/
│   │   ├── api.js                 # Axios instance with Bearer auth & error normalization
│   │   ├── authService.js         # Firebase Auth integration
│   │   └── detectionService.js    # API service calls matching FastAPI endpoints
│   ├── utils/
│   │   ├── constants.js           # API URLs, types, allowed file formats
│   │   └── validators.js          # Client-side form & file validators
│   ├── firebase.js                # Firebase app initialization (Auth only)
│   ├── App.jsx                    # App root, routes, and auth providers
│   ├── main.jsx                   # React DOM entry point
│   └── index.css                  # Production design system & responsive styling
├── .env
├── .env.example
├── .gitignore
├── index.html
├── package.json
└── README.md
```

---

## 7. Backend API Endpoints

The frontend strictly interfaces with the following FastAPI endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Backend service health check |
| `GET` / `POST` | `/api/auth/verify` | Verifies Firebase ID Token and syncs user |
| `POST` | `/api/detect/image` | Analyzes image (`multipart/form-data`) |
| `POST` | `/api/detect/video` | Analyzes video (`multipart/form-data`) |
| `POST` | `/api/detect/audio` | Analyzes audio (`multipart/form-data`) |
| `POST` | `/api/detect/text` | Analyzes text (`application/json: {"text": "..."}`) |
| `GET` | `/api/history/{firebase_uid}` | Retrieves authenticated user's scan history |
| `GET` | `/api/result/{result_id}` | Retrieves details for a specific detection record |

---

## 8. Authentication & Security Highlights

1. **Firebase Authentication Only**:
   - `createUserWithEmailAndPassword()`
   - `signInWithEmailAndPassword()`
   - `signOut()`
   - `onAuthStateChanged()`
2. **Token-Based Communication**:
   - On every authenticated call, Axios retrieves `await auth.currentUser.getIdToken()` and sets `Authorization: Bearer <token>`.
3. **Responsible AI Disclaimers**:
   - The platform avoids unrealistic "100% accurate" or "guaranteed" labels. Confidence is presented as a probabilistic score (e.g. 91%).
4. **Resilient Error Handling**:
   - Handles network downtime, 400, 401, 403, 404, 413 (file too large), and 500 cleanly with dismissible alerts.

---

## 9. Vercel Production Deployment

`frontend/vercel.json` configures Vite build settings and React Router SPA rewrites (`/(.*) -> /index.html`).

- **Root Directory**: `frontend`
- **Framework Preset**: `Vite`
- **Build Command**: `npm run build`
- **Output Directory**: `dist`
- **Environment Variable**:
  - `VITE_API_BASE_URL=https://ai-fake-news-deepfake-backend-5it1.onrender.com`
- **Post-Deploy Checklist**:
  1. Add your deployed Vercel URL (`https://<your-project>.vercel.app`) to Render's `CORS_ORIGINS` environment variable (and optionally `CORS_ORIGIN_REGEX` for preview URLs).
  2. Add `<your-project>.vercel.app` to Firebase Console -> **Authentication -> Settings -> Authorized domains**.
