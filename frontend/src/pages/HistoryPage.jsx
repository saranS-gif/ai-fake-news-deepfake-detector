import { useState, useEffect, useCallback } from "react";
import { useSearchParams, Link } from "react-router-dom";
import Sidebar from "../components/Sidebar";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import ResultCard from "../components/ResultCard";
import { useAuth } from "../hooks/useAuth";
import { getHistory, getResult } from "../services/detectionService";

export default function HistoryPage() {
  const { user } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedParamId = searchParams.get("selected");

  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const [selectedResult, setSelectedResult] = useState(null);
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [activeFilter, setActiveFilter] = useState("all");

  const loadHistory = useCallback(async () => {
    if (!user?.uid) return;
    setLoading(true);
    setError(null);
    try {
      const data = await getHistory(user.uid);
      setHistory(Array.isArray(data) ? data : []);
    } catch (err) {
      setError(err.message || "Failed to load detection history.");
    } finally {
      setLoading(false);
    }
  }, [user?.uid]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  // Fetch individual result from GET /api/result/{result_id} whenever selectedParamId changes
  useEffect(() => {
    if (!selectedParamId) {
      setSelectedResult(null);
      setLoadingDetails(false);
      return;
    }

    let isActive = true;
    setLoadingDetails(true);
    getResult(selectedParamId)
      .then((res) => {
        if (isActive) setSelectedResult(res);
      })
      .catch((err) => {
        if (!isActive) return;
        console.error("Failed to load result:", err);
        setSelectedResult(null);
        setError(err.message || "Result not found");
      })
      .finally(() => {
        if (isActive) setLoadingDetails(false);
      });

    return () => {
      isActive = false;
    };
  }, [selectedParamId]);

  const handleSelectResult = (item) => {
    setSelectedResult(item);
    setSearchParams({ selected: item.result_id });
  };

  const handleCloseDetails = () => {
    setSelectedResult(null);
    setSearchParams({});
  };

  const filteredHistory = history.filter((item) => {
    if (activeFilter === "all") return true;
    if (activeFilter === "text") {
      return item.detection_type === "text" || item.detection_type === "news";
    }
    return item.detection_type === activeFilter;
  });

  return (
    <div className="app-shell-layout">
      <Sidebar />
      <main className="app-main-content">
        <div className="page-container">
          <div className="page-header">
            <div className="header-meta">
              <span className="page-eyebrow">Audit Log</span>
              <h1 className="page-title">Detection History</h1>
              <p className="page-subtitle">
                Access your past multi-modal scan records, confidence evaluations, and verified file references.
              </p>
            </div>
            <div className="header-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={loadHistory}
                disabled={loading}
              >
                Refresh Log
              </button>
            </div>
          </div>

          {error && (
            <ErrorMessage
              message={error}
              onRetry={loadHistory}
              onDismiss={() => setError(null)}
            />
          )}

          {/* Filter Pills */}
          <div className="filter-pill-bar">
            {["all", "image", "video", "audio", "text"].map((filter) => (
              <button
                key={filter}
                type="button"
                className={`filter-pill ${activeFilter === filter ? "active" : ""}`}
                onClick={() => setActiveFilter(filter)}
              >
                {filter.charAt(0).toUpperCase() + filter.slice(1)}
              </button>
            ))}
          </div>

          {loading ? (
            <div className="card loading-card-wrapper">
              <LoadingSpinner message="Loading history from backend..." />
            </div>
          ) : filteredHistory.length === 0 ? (
            <div className="empty-state-card">
              <div className="empty-state-icon">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <circle cx="12" cy="12" r="10" />
                  <polyline points="12 6 12 12 16 14" />
                </svg>
              </div>
              <h3 className="empty-state-title">No detection history yet.</h3>
              <p className="empty-state-text">Start your first analysis.</p>
              <div className="empty-state-actions">
                <Link to="/detect/image" className="btn btn-primary">
                  Start Analysis
                </Link>
              </div>
            </div>
          ) : (
            <div className="history-content-layout">
              <div className="card table-responsive">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Type</th>
                      <th>File / Source</th>
                      <th>Result</th>
                      <th>Confidence</th>
                      <th>Status</th>
                      <th>Date</th>
                      <th>Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredHistory.map((item) => {
                      const isSelected = selectedResult?.result_id === item.result_id;
                      const confPercent =
                        typeof item.confidence === "number"
                          ? (item.confidence <= 1 ? Math.round(item.confidence * 100) : Math.round(item.confidence))
                          : 0;

                      return (
                        <tr
                          key={item.result_id}
                          className={isSelected ? "row-selected" : ""}
                        >
                          <td>
                            <span className="table-type-badge">
                              {item.detection_type}
                            </span>
                          </td>
                          <td className="cell-truncate" title={item.file_name || "Text analysis"}>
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
                            <button
                              type="button"
                              className={`btn btn-sm ${isSelected ? "btn-primary" : "btn-secondary"}`}
                              onClick={() => handleSelectResult(item)}
                            >
                              View
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Detail Modal / Panel */}
              {(selectedParamId || selectedResult) && (
                <div className="history-detail-overlay">
                  <div className="history-detail-modal">
                    <div className="modal-top-bar">
                      <h3>Analysis Details</h3>
                      <button
                        type="button"
                        className="modal-close-btn"
                        onClick={handleCloseDetails}
                        aria-label="Close details"
                      >
                        &times;
                      </button>
                    </div>
                    {loadingDetails ? (
                      <LoadingSpinner message="Fetching result details..." />
                    ) : (
                      selectedResult && (
                        <ResultCard
                          resultData={selectedResult}
                          fileName={selectedResult.file_name}
                        />
                      )
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
