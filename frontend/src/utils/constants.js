export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export const DETECTION_TYPES = {
  IMAGE: "image",
  VIDEO: "video",
  AUDIO: "audio",
  TEXT: "text",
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
  VIDEO: [".mp4", ".mov", ".avi", ".mkv", ".webm"],
  AUDIO: [".mp3", ".wav", ".m4a", ".ogg"],
};

export const MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024; // 100MB matching backend config
