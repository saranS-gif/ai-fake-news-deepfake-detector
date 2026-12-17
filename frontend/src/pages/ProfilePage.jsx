import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import Sidebar from "../components/Sidebar";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import { useAuth } from "../hooks/useAuth";
import { checkBackendHealth } from "../services/detectionService";
import api from "../services/api";

export default function ProfilePage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [tokenVerified, setTokenVerified] = useState(null);
  const [loadingVerify, setLoadingVerify] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Check backend health & token verification
    async function checkStatus() {
      try {
        const health = await checkBackendHealth();
        const loadedMap = health?.models_loaded;
        if (loadedMap && typeof loadedMap === "object") {
          const total = Object.keys(loadedMap).length;
          const ready = Object.values(loadedMap).filter(Boolean).length;
          setBackendStatus(`${health.message || "Online"} (${ready}/${total} models loaded)`);
        } else {
          setBackendStatus(health.message || "Online");
        }
      } catch {
        setBackendStatus("Backend unreachable");
      }
    }
    checkStatus();
  }, []);

  const handleVerifySession = async () => {
    setLoadingVerify(true);
    setError(null);
    try {
      // GET /api/auth/verify
      const res = await api.get("/api/auth/verify");
      setTokenVerified(res.data?.success ? "Active & Verified by FastAPI" : "Failed");
    } catch (err) {
      setError(err.message || "Verification failed");
      setTokenVerified("Verification Error");
    } finally {
      setLoadingVerify(false);
    }
  };

  const handleLogout = async () => {
    try {
      await logout();
      navigate("/login");
    } catch (err) {
      setError(err.message || "Failed to log out");
    }
  };

  const createdDate = user?.metadata?.creationTime
    ? new Date(user.metadata.creationTime).toLocaleString(undefined, {
        dateStyle: "long",
        timeStyle: "short",
      })
    : "Unknown";

  const lastSignIn = user?.metadata?.lastSignInTime
    ? new Date(user.metadata.lastSignInTime).toLocaleString(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      })
    : "Unknown";

  return (
    <div className="app-shell-layout">
      <Sidebar />
      <main className="app-main-content">
        <div className="page-container max-w-4xl">
          <div className="page-header">
            <div className="header-meta">
              <span className="page-eyebrow">Account</span>
              <h1 className="page-title">User Profile</h1>
              <p className="page-subtitle">
                Manage your credentials, Firebase UID, and verify your authenticated session with FastAPI.
              </p>
            </div>
          </div>

          {error && (
            <ErrorMessage
              message={error}
              onDismiss={() => setError(null)}
            />
          )}

          <div className="profile-card card">
            <div className="profile-avatar-row">
              <div className="profile-avatar-large">
                {(user?.displayName || user?.email || "U").charAt(0).toUpperCase()}
              </div>
              <div className="profile-avatar-meta">
                <h2 className="profile-display-name">
                  {user?.displayName || "Investigator"}
                </h2>
                <span className="profile-role-pill">Authenticated Investigator</span>
              </div>
            </div>

            <div className="profile-info-grid">
              <div className="profile-field-item">
                <span className="profile-field-label">Full Name</span>
                <span className="profile-field-value">
                  {user?.displayName || "Not specified"}
                </span>
              </div>

              <div className="profile-field-item">
                <span className="profile-field-label">Email Address</span>
                <span className="profile-field-value">{user?.email || "-"}</span>
              </div>

              <div className="profile-field-item">
                <span className="profile-field-label">Firebase UID</span>
                <span className="profile-field-value font-mono uid-value">
                  {user?.uid || "-"}
                </span>
              </div>

              <div className="profile-field-item">
                <span className="profile-field-label">Account Created Date</span>
                <span className="profile-field-value">{createdDate}</span>
              </div>

              <div className="profile-field-item">
                <span className="profile-field-label">Last Sign-In</span>
                <span className="profile-field-value">{lastSignIn}</span>
              </div>

              <div className="profile-field-item">
                <span className="profile-field-label">FastAPI Backend Status</span>
                <span className="profile-field-value">
                  <span className="status-dot-inline" /> {backendStatus}
                </span>
              </div>
            </div>

            <div className="profile-session-box">
              <div className="session-box-text">
                <h3 className="session-box-title">FastAPI Token Verification</h3>
                <p className="session-box-desc">
                  Confirm your Firebase ID Token is securely authenticated by the FastAPI backend.
                </p>
                {tokenVerified && (
                  <span className="token-verified-badge">{tokenVerified}</span>
                )}
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleVerifySession}
                disabled={loadingVerify}
              >
                {loadingVerify ? (
                  <div className="btn-spinner-row">
                    <LoadingSpinner size="sm" message="" />
                    <span>Verifying...</span>
                  </div>
                ) : (
                  "Test Token with FastAPI"
                )}
              </button>
            </div>

            <div className="profile-actions-bar">
              <button
                type="button"
                className="btn btn-outline-danger"
                onClick={handleLogout}
              >
                Sign Out
              </button>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
