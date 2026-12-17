import { useState, useEffect, useCallback } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";
import { getHistory } from "../services/detectionService";
import DetectionCard from "../components/DetectionCard";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import Sidebar from "../components/Sidebar";

export default function DashboardPage() {
  const { user } = useAuth();
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchDashboardData = useCallback(async () => {
    if (!user?.uid) return;
    setLoading(true);
    setError(null);
    try {
      const data = await getHistory(user.uid);
      setHistory(Array.isArray(data) ? data : []);
    } catch (err) {
      setError(err.message || "Failed to load dashboard data from backend.");
    } finally {
      setLoading(false);
    }
  }, [user?.uid]);

  useEffect(() => {
    fetchDashboardData();
  }, [fetchDashboardData]);

  // Derive stats strictly from backend history (NEVER hard-coded fake stats)
  const totalScans = history.length;
  const imageScans = history.filter((h) => h.detection_type === "image").length;
  const videoScans = history.filter((h) => h.detection_type === "video").length;
  const audioScans = history.filter((h) => h.detection_type === "audio").length;
  const textScans = history.filter(
    (h) => h.detection_type === "text" || h.detection_type === "news"
  ).length;
  const recentScans = history.slice(0, 5);

  const userName = user?.displayName || user?.email?.split("@")[0] || "Investigator";

  return (
    <div className="app-shell-layout">
      <Sidebar />
      <main className="app-main-content">
        <div className="page-container">
          {/* Welcome Banner */}
          <div className="dashboard-welcome-banner">
            <div className="welcome-text-col">
              <h1 className="dashboard-title">Welcome, {userName}!</h1>
              <p className="dashboard-subtitle">
                Inspect files and statements using our multi-modal AI detection pipelines.
              </p>
            </div>
            <div className="welcome-action-col">
              <Link to="/detect/image" className="btn btn-primary">
                + New Analysis
              </Link>
            </div>
          </div>

          {error && (
            <ErrorMessage
              message={error}
              onRetry={fetchDashboardData}
              onDismiss={() => setError(null)}
            />
          )}

          {/* Real Statistics from Backend */}
          <section className="dashboard-stats-grid">
            <div className="stat-card">
              <span className="stat-label">Total Scans</span>
              <span className="stat-value">{loading ? "-" : totalScans}</span>
              <span className="stat-sub">Across all modalities</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Images Verified</span>
              <span className="stat-value">{loading ? "-" : imageScans}</span>
              <span className="stat-sub">JPG, PNG, WebP</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Videos Verified</span>
              <span className="stat-value">{loading ? "-" : videoScans}</span>
              <span className="stat-sub">MP4, MOV, WebM</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Audio & Text Verified</span>
              <span className="stat-value">{loading ? "-" : audioScans + textScans}</span>
              <span className="stat-sub">Voice clips & articles</span>
            </div>
          </section>

          {/* Detection Hub Cards */}
          <section className="dashboard-section">
            <h2 className="section-heading">Available Detection Pipelines</h2>
            <div className="grid-4">
              <DetectionCard
                title="Image Detection"
                description="Detect synthetic facial generation, GAN artifacts, and diffusion modifications."
                to="/detect/image"
                acceptedTypes=".JPG, .PNG, .WEBP"
                badgeText="Visual"
                icon={
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                    <circle cx="8.5" cy="8.5" r="1.5" />
                    <polyline points="21 15 16 10 5 21" />
                  </svg>
                }
              />

              <DetectionCard
                title="Video Detection"
                description="Analyze frame temporal consistency, facial warping, and lip-sync anomalies."
                to="/detect/video"
                acceptedTypes=".MP4, .MOV, .WEBM"
                badgeText="Motion"
                icon={
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <polygon points="23 7 16 12 23 17 23 7" />
                    <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
                  </svg>
                }
              />

              <DetectionCard
                title="Audio Detection"
                description="Scan audio recordings for synthetic vocoder footprints and cloned voice markers."
                to="/detect/audio"
                acceptedTypes=".MP3, .WAV, .M4A, .OGG"
                badgeText="Acoustic"
                icon={
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
                    <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                    <line x1="12" y1="19" x2="12" y2="23" />
                    <line x1="8" y1="23" x2="16" y2="23" />
                  </svg>
                }
              />

              <DetectionCard
                title="Text Detection"
                description="Analyze written claims and news copy against stylistic and synthetic patterns."
                to="/detect/text"
                acceptedTypes="Text Articles"
                badgeText="NLP"
                icon={
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                    <line x1="16" y1="13" x2="8" y2="13" />
                    <line x1="16" y1="17" x2="8" y2="17" />
                    <polyline points="10 9 9 9 8 9" />
                  </svg>
                }
              />
            </div>
          </section>

          {/* Recent Scans Section */}
          <section className="dashboard-section">
            <div className="section-title-row">
              <h2 className="section-heading">Recent Scans</h2>
              {history.length > 0 && (
                <Link to="/history" className="view-all-link">
                  View Full History &rarr;
                </Link>
              )}
            </div>

            {loading ? (
              <div className="card loading-card-wrapper">
                <LoadingSpinner message="Loading recent scans from backend..." />
              </div>
            ) : history.length === 0 ? (
              <div className="empty-state-card">
                <div className="empty-state-icon">
                  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                    <circle cx="12" cy="12" r="10" />
                    <line x1="12" y1="8" x2="12" y2="12" />
                    <line x1="12" y1="16" x2="12.01" y2="16" />
                  </svg>
                </div>
                <h3 className="empty-state-title">No detection history yet.</h3>
                <p className="empty-state-text">Start your first analysis.</p>
                <div className="empty-state-actions">
                  <Link to="/detect/image" className="btn btn-primary">
                    Analyze Image
                  </Link>
                  <Link to="/detect/text" className="btn btn-outline-primary">
                    Analyze Text
                  </Link>
                </div>
              </div>
            ) : (
              <div className="table-responsive card">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Modality</th>
                      <th>Reference / File</th>
                      <th>Verdict</th>
                      <th>Confidence</th>
                      <th>Status</th>
                      <th>Date</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recentScans.map((item) => {
                      const confPercent =
                        typeof item.confidence === "number"
                          ? (item.confidence <= 1 ? Math.round(item.confidence * 100) : Math.round(item.confidence))
                          : 0;

                      return (
                        <tr key={item.result_id}>
                          <td>
                            <span className="table-type-badge">
                              {item.detection_type}
                            </span>
                          </td>
                          <td className="cell-truncate">
                            {item.file_name ||
                              (item.detection_type === "news"
                                ? "News Article"
                                : item.detection_type === "text"
                                ? "Direct Text"
                                : "Uploaded File")}
                          </td>
                          <td>
                            <span
                              className={`result-tag ${
                                item.result === "FAKE"
                                  ? "badge-danger"
                                  : item.result === "AI_GENERATED"
                                  ? "badge-warning"
                                  : item.result === "REAL"
                                  ? "badge-success"
                                  : "badge-neutral"
                              }`}
                            >
                              {item.result}
                            </span>
                          </td>
                          <td>{confPercent}%</td>
                          <td>
                            <span className={`status-pill status-${(item.status || "completed").toLowerCase()}`}>
                              {item.status || "completed"}
                            </span>
                          </td>
                          <td className="cell-date">
                            {item.created_at
                              ? new Date(item.created_at).toLocaleDateString()
                              : "-"}
                          </td>
                          <td>
                            <Link
                              to={`/history?selected=${item.result_id}`}
                              className="btn btn-sm btn-ghost"
                            >
                              Details
                            </Link>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}
