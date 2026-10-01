import api from "./api";

/**
 * Uploads an image to FastAPI for fake/deepfake detection.
 * @param {File} file
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/api/detect/image", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
}

/**
 * Uploads a video to FastAPI for deepfake detection.
 * @param {File} file
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectVideo(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/api/detect/video", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
}

/**
 * Uploads an audio file to FastAPI for AI-voice detection.
 * @param {File} file
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectAudio(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/api/detect/audio", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
}

/**
 * Sends text to FastAPI for fake news detection.
 * @param {string} text
 * @returns {Promise<Object>} DetectionResponse
 */
export async function detectText(text) {
  const response = await api.post("/api/detect/text", { text });
  return response.data;
}

/**
 * Retrieves the detection history for a user from FastAPI.
 * @param {string} firebaseUid
 * @returns {Promise<Array>} List of detection records
 */
export async function getHistory(firebaseUid) {
  const response = await api.get(`/api/history/${firebaseUid}`);
  return response.data?.results || [];
}

/**
 * Retrieves a single detection result by ID from FastAPI.
 * @param {string} resultId
 * @returns {Promise<Object>} DetectionResponse
 */
export async function getResult(resultId) {
  const response = await api.get(`/api/result/${resultId}`);
  return response.data;
}

/**
 * Checks FastAPI backend health.
 * @returns {Promise<Object>}
 */
export async function checkBackendHealth() {
  const response = await api.get("/api/health");
  return response.data;
}
