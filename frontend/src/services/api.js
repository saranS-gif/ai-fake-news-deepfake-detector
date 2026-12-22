import axios from "axios";
import { auth } from "../firebase";
import { API_BASE_URL } from "../utils/constants";

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
});

function setAuthorizationHeader(config, token) {
  if (!config || !token) return;
  if (!config.headers) {
    config.headers = {};
  }
  if (typeof config.headers.set === "function") {
    config.headers.set("Authorization", `Bearer ${token}`);
  } else {
    config.headers.Authorization = `Bearer ${token}`;
  }
}

async function waitForAuthReady() {
  if (typeof auth.authStateReady === "function") {
    await auth.authStateReady();
  }
}

api.interceptors.request.use(
  async (config) => {
    try {
      if (!config._retriedWithFreshToken) {
        await waitForAuthReady();
        if (auth.currentUser) {
          const token = await auth.currentUser.getIdToken();
          if (token) {
            setAuthorizationHeader(config, token);
          }
        }
      }
    } catch {
      // Proceed without token if retrieval fails
    }

    // Never manually override Content-Type for FormData so the browser supplies the boundary
    if (config.data instanceof FormData && config.headers) {
      if (typeof config.headers.delete === "function") {
        config.headers.delete("Content-Type");
        config.headers.delete("content-type");
      } else {
        delete config.headers["Content-Type"];
        delete config.headers["content-type"];
      }
    }

    return config;
  },
  (error) => Promise.reject(error)
);

api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalConfig = error.config;

    // If a cached Firebase ID token expired right before the request, force-refresh once and retry
    if (
      error.response?.status === 401 &&
      originalConfig &&
      !originalConfig._retriedWithFreshToken
    ) {
      await waitForAuthReady().catch(() => {});
      if (auth.currentUser) {
        originalConfig._retriedWithFreshToken = true;
        try {
          const freshToken = await auth.currentUser.getIdToken(true);
          if (freshToken) {
            setAuthorizationHeader(originalConfig, freshToken);
            return await api.request(originalConfig);
          }
        } catch {
          // Fall through to standard 401 error message
        }
      }
    }

    let friendlyMessage = "An unexpected error occurred. Please try again.";

    if (!error.response) {
      if (!API_BASE_URL) {
        friendlyMessage =
          "Backend API URL is not configured. Set VITE_API_BASE_URL in your deployment environment.";
      } else if (error.code === "ECONNABORTED") {
        friendlyMessage = "Request timed out. Please try again.";
      } else {
        friendlyMessage = `Backend service is unavailable (${API_BASE_URL}). Please try again shortly.`;
      }
    } else {
      const status = error.response.status;
      const data = error.response.data;

      if (status === 422 && Array.isArray(data?.details) && data.details[0]?.msg) {
        friendlyMessage = data.details[0].msg;
      } else if (data && typeof data.error === "string") {
        friendlyMessage = data.error;
      } else if (data && typeof data.detail === "string") {
        friendlyMessage = data.detail;
      } else {
        switch (status) {
          case 400:
            friendlyMessage = "Bad request. Please check your file or text submission.";
            break;
          case 401:
            friendlyMessage = "Authentication failed or session expired. Please sign in again.";
            break;
          case 403:
            friendlyMessage = "Access denied. You do not have permission for this resource.";
            break;
          case 404:
            friendlyMessage = "Requested resource was not found.";
            break;
          case 413:
            friendlyMessage = "File is too large. Maximum allowed size is 100MB.";
            break;
          case 415:
            friendlyMessage = "Unsupported file format or content type mismatch.";
            break;
          case 422:
            friendlyMessage = "Validation error. Please verify the submitted data.";
            break;
          case 500:
            friendlyMessage = "Internal server error. Please try again later.";
            break;
          case 502:
          case 503:
            friendlyMessage = "Service temporarily unavailable. Please try again later.";
            break;
          default:
            friendlyMessage = `Request failed with status code ${status}.`;
        }
      }
    }

    const cleanError = new Error(friendlyMessage);
    cleanError.status = error.response?.status;
    cleanError.originalError = error;
    return Promise.reject(cleanError);
  }
);

export async function apiGet(url, config = {}) {
  const response = await api.get(url, config);
  return response.data;
}

export async function apiPost(url, data, config = {}) {
  const response = await api.post(url, data, config);
  return response.data;
}

export async function apiPostFormData(url, formData, config = {}) {
  const response = await api.post(url, formData, config);
  return response.data;
}

export default api;
