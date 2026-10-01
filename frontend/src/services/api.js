import axios from "axios";
import { auth } from "../firebase";
import { API_BASE_URL } from "../utils/constants";

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

api.interceptors.request.use(
  async (config) => {
    try {
      if (auth.currentUser) {
        const token = await auth.currentUser.getIdToken();
        if (token) {
          config.headers = config.headers || {};
          config.headers.Authorization = `Bearer ${token}`;
        }
      }
    } catch {
      // Proceed without token if retrieval fails
    }
    return config;
  },
  (error) => Promise.reject(error)
);

api.interceptors.response.use(
  (response) => response,
  (error) => {
    let friendlyMessage = "An unexpected error occurred. Please try again.";

    if (!error.response) {
      if (error.code === "ECONNABORTED") {
        friendlyMessage = "Request timed out. Please try again.";
      } else {
        friendlyMessage =
          "Backend service is unavailable. Please verify the FastAPI server is running on " +
          API_BASE_URL;
      }
    } else {
      const status = error.response.status;
      const data = error.response.data;

      if (data && typeof data.error === "string") {
        friendlyMessage = data.error;
      } else if (data && typeof data.detail === "string") {
        friendlyMessage = data.detail;
      } else {
        switch (status) {
          case 400:
            friendlyMessage = "Bad request. Please check your submission.";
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

export default api;
