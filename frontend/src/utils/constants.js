const rawApiBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim();

if (import.meta.env.PROD && !rawApiBaseUrl) {
  console.error(
    "VITE_API_BASE_URL is missing in production. Configure it in Vercel Environment Variables."
  );
}

export const API_BASE_URL = (
  rawApiBaseUrl || (import.meta.env.DEV ? "http://127.0.0.1:8000" : "")
).replace(/\/+$/, "");

export const DETECTION_TYPES = {
  IMAGE: "image",
  VIDEO: "video",
  AUDIO: "audio",
  TEXT: "text",
  NEWS: "news",
};

export const RESULT_TYPES = {
  REAL: "REAL",
  FAKE: "FAKE",
  AI_GENERATED: "AI_GENERATED",
  UNCERTAIN: "UNCERTAIN",
};

export const STATUS_TYPES = {
  PROCESSING: "processing",
  COMPLETED: "completed",
  FAILED: "failed",
};

export const ALLOWED_EXTENSIONS = {
  IMAGE: [".jpg", ".jpeg", ".png", ".webp"],
  VIDEO: [".mp4", ".mov", ".webm"],
  AUDIO: [".mp3", ".wav", ".m4a", ".ogg"],
};

export const MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024; // 100MB matching backend config
