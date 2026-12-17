import { apiGet, apiPost, apiPostFormData } from "./api";

function buildProgressConfig(onUploadProgress) {
  if (typeof onUploadProgress !== "function") {
    return {};
  }
  return {
    onUploadProgress: (progressEvent) => {
      if (!progressEvent.total) return;
      const percent = Math.min(100, Math.round((progressEvent.loaded * 100) / progressEvent.total));
      onUploadProgress(percent);
    },
  };
}

/**
 * Uploads an image to FastAPI for fake/deepfake detection.
 * @param {File} file
 * @param {{ onUploadProgress?: (percent: number) => void }} [options]
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectImage(file, options = {}) {
  const formData = new FormData();
  formData.append("file", file);
  return await apiPostFormData(
    "/api/detect/image",
    formData,
    buildProgressConfig(options.onUploadProgress)
  );
}

/**
 * Uploads a video to FastAPI for deepfake detection.
 * @param {File} file
 * @param {{ onUploadProgress?: (percent: number) => void }} [options]
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectVideo(file, options = {}) {
  const formData = new FormData();
  formData.append("file", file);
  return await apiPostFormData(
    "/api/detect/video",
    formData,
    buildProgressConfig(options.onUploadProgress)
  );
}

/**
 * Uploads an audio file to FastAPI for AI-voice detection.
 * @param {File} file
 * @param {{ onUploadProgress?: (percent: number) => void }} [options]
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectAudio(file, options = {}) {
  const formData = new FormData();
  formData.append("file", file);
  return await apiPostFormData(
    "/api/detect/audio",
    formData,
    buildProgressConfig(options.onUploadProgress)
  );
}

/**
 * Sends news title and/or article content to FastAPI for fake news detection.
 * @param {{ title?: string, content?: string, text?: string }} payload
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectNews({ title, content, text } = {}) {
  return await apiPost("/api/detect/news", {
    title: title?.trim() || null,
    content: content?.trim() || null,
    text: text?.trim() || null,
  });
}

/**
 * Sends raw text to FastAPI for fake news detection.
 * @param {string} text
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectText(text) {
  return await apiPost("/api/detect/text", { text });
}

/**
 * Retrieves the detection history for a user from FastAPI.
 * @param {string} firebaseUid
 * @returns {Promise<Array>} List of detection records
 */
export async function getHistory(firebaseUid) {
  const data = await apiGet(`/api/history/${encodeURIComponent(firebaseUid)}`);
  return data?.results || [];
}

/**
 * Retrieves a single detection result by ID from FastAPI.
 * @param {string} resultId
 * @returns {Promise<Object>} DetectionResponse
 */
export async function getResult(resultId) {
  return await apiGet(`/api/result/${encodeURIComponent(resultId)}`);
}

/**
 * Checks FastAPI backend health and loaded models status.
 * @returns {Promise<Object>}
 */
export async function checkBackendHealth() {
  return await apiGet("/api/health");
}
