export default function ResultCard({
  resultData,
  fileName,
  onReset,
}) {
  if (!resultData) return null;

  const {
    detection_type = "unknown",
    result: rawResult,
    prediction,
    confidence = 0,
    status = "completed",
    message,
    created_at,
    file_url,
    result_id,
  } = resultData;

  const result = prediction || rawResult || "UNCERTAIN";
  const isTextOrNews = detection_type === "text" || detection_type === "news";

  const displayFileName =
    resultData.file_name ||
    fileName ||
    (detection_type === "news"
      ? "News Article Input"
      : isTextOrNews
      ? "Direct Text Input"
      : "Uploaded File");

  const formattedDate = created_at
    ? new Date(created_at).toLocaleString(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      })
    : "Just now";

  const confidencePercent =
    typeof confidence === "number"
      ? (confidence <= 1 ? Math.round(confidence * 100) : Math.round(confidence))
      : 0;

  const getResultBadgeClass = (res) => {
    switch (res) {
      case "FAKE":
        return "badge-danger";
      case "AI_GENERATED":
        return "badge-warning";
      case "REAL":
        return "badge-success";
      case "UNCERTAIN":
      default:
        return "badge-neutral";
    }
  };

  const getResultDescription = (res) => {
    switch (res) {
      case "FAKE":
        return "The analysis indicates strong markers typical of manipulated or fabricated media.";
      case "AI_GENERATED":
        return "The analysis indicates statistical characteristics commonly found in synthetically generated media.";
      case "REAL":
        return "The analysis indicates characteristics consistent with authentic, unmanipulated media.";
      case "UNCERTAIN":
      default:
        return "The analysis is inconclusive. Additional manual inspection is recommended.";
    }
  };

  return (
    <div className="result-card">
      <div className="result-card-header">
        <div className="result-header-text">
          <span className="result-subtitle">Detection Result</span>
          <h3 className="result-title">
            Type: {detection_type.charAt(0).toUpperCase() + detection_type.slice(1)}
          </h3>
        </div>
        <span className={`status-pill status-${status.toLowerCase()}`}>
          Status: {status}
        </span>
      </div>

      <div className="result-main-grid">
        <div className="result-indicator-box">
          <span className="indicator-label">Classification</span>
          <div className="indicator-value-row">
            <span className={`result-tag ${getResultBadgeClass(result)}`}>
              {result}
            </span>
          </div>
          <p className="result-verdict-desc">
            {message ? `${message}. ` : ""}
            {getResultDescription(result)}
          </p>
        </div>

        <div className="result-confidence-box">
          <div className="confidence-top">
            <span className="indicator-label">Confidence Score</span>
            <span className="confidence-number">{confidencePercent}%</span>
          </div>
          <div className="confidence-meter-track" role="progressbar" aria-valuenow={confidencePercent} aria-valuemin="0" aria-valuemax="100">
            <div
              className={`confidence-meter-fill ${getResultBadgeClass(result)}`}
              style={{ width: `${Math.min(100, Math.max(5, confidencePercent))}%` }}
            />
          </div>
          <span className="confidence-note">
            Model estimation likelihood
          </span>
        </div>
      </div>

      <div className="result-metadata-table">
        <div className="metadata-row">
          <span className="metadata-key">File</span>
          <span className="metadata-value file-value" title={displayFileName}>
            {displayFileName}
          </span>
        </div>
        <div className="metadata-row">
          <span className="metadata-key">Created Date</span>
          <span className="metadata-value">{formattedDate}</span>
        </div>
        {result_id && (
          <div className="metadata-row">
            <span className="metadata-key">Result ID</span>
            <span className="metadata-value font-mono">{result_id}</span>
          </div>
        )}
        {file_url && (
          <div className="metadata-row">
            <span className="metadata-key">Storage Reference</span>
            <a
              href={file_url}
              target="_blank"
              rel="noopener noreferrer"
              className="metadata-link"
            >
              View Stored File &rarr;
            </a>
          </div>
        )}
      </div>

      <div className="result-disclaimer">
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
        >
          <circle cx="12" cy="12" r="10" />
          <line x1="12" y1="16" x2="12" y2="12" />
          <line x1="12" y1="8" x2="12.01" y2="8" />
        </svg>
        <span>
          Notice: AI classification is probabilistic. Outputs represent model statistical predictions and should not be taken as absolute guarantees.
        </span>
      </div>

      {onReset && (
        <div className="result-actions">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onReset}
          >
            Analyze Another
          </button>
        </div>
      )}
    </div>
  );
}
