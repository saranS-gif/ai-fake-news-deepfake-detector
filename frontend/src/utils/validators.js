import { ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES } from "./constants";

export function validateEmail(email) {
  if (!email || typeof email !== "string") {
    return { isValid: false, error: "Email is required." };
  }
  const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
  if (!emailRegex.test(email.trim())) {
    return { isValid: false, error: "Please enter a valid email address." };
  }
  return { isValid: true, error: null };
}

export function validatePassword(password) {
  if (!password || typeof password !== "string") {
    return { isValid: false, error: "Password is required." };
  }
  if (password.length < 6) {
    return { isValid: false, error: "Password must be at least 6 characters." };
  }
  return { isValid: true, error: null };
}

export function validateConfirmPassword(password, confirmPassword) {
  if (!confirmPassword) {
    return { isValid: false, error: "Please confirm your password." };
  }
  if (password !== confirmPassword) {
    return { isValid: false, error: "Passwords do not match." };
  }
  return { isValid: true, error: null };
}

function getFileExtension(filename) {
  if (!filename) return "";
  const lastDotIndex = filename.lastIndexOf(".");
  return lastDotIndex !== -1 ? filename.slice(lastDotIndex).toLowerCase() : "";
}

function validateFile(file, allowedList, typeName) {
  if (!file) {
    return { isValid: false, error: `Please select an ${typeName} file.` };
  }
  const ext = getFileExtension(file.name);
  if (!allowedList.includes(ext)) {
    return {
      isValid: false,
      error: `Invalid file type "${ext}". Allowed types: ${allowedList.join(", ")}`,
    };
  }
  if (file.size === 0) {
    return {
      isValid: false,
      error: `Selected ${typeName} file is empty (0 bytes).`,
    };
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return {
      isValid: false,
      error: `File is too large (${(file.size / (1024 * 1024)).toFixed(1)}MB). Maximum allowed is 100MB.`,
    };
  }
  return { isValid: true, error: null };
}

export function validateImageFile(file) {
  return validateFile(file, ALLOWED_EXTENSIONS.IMAGE, "image");
}

export function validateVideoFile(file) {
  return validateFile(file, ALLOWED_EXTENSIONS.VIDEO, "video");
}

export function validateAudioFile(file) {
  return validateFile(file, ALLOWED_EXTENSIONS.AUDIO, "audio");
}

export function validateText(text) {
  if (!text || typeof text !== "string" || !text.trim()) {
    return { isValid: false, error: "Text content is required." };
  }
  if (text.trim().length < 10) {
    return { isValid: false, error: "Please enter at least 10 characters for meaningful analysis." };
  }
  if (text.trim().length > 100000) {
    return { isValid: false, error: "Text exceeds maximum length of 100,000 characters." };
  }
  return { isValid: true, error: null };
}

export function validateNewsInput({ title = "", content = "", text = "" }) {
  const cleanTitle = typeof title === "string" ? title.trim() : "";
  const cleanContent = typeof content === "string" ? content.trim() : "";
  const cleanText = typeof text === "string" ? text.trim() : "";
  const combined = [cleanTitle, cleanContent, cleanText].filter(Boolean).join(" ").trim();

  if (!combined) {
    return { isValid: false, error: "Please enter a news title or article content." };
  }
  if (cleanTitle.length > 2000) {
    return { isValid: false, error: "News title exceeds maximum length of 2,000 characters." };
  }
  if (combined.length < 10) {
    return { isValid: false, error: "Please enter at least 10 characters for meaningful analysis." };
  }
  if (combined.length > 100000) {
    return { isValid: false, error: "Combined news text exceeds maximum length of 100,000 characters." };
  }
  return { isValid: true, error: null };
}
