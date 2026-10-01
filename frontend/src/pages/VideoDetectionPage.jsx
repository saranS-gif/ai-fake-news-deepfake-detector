import { useState } from "react";
import Sidebar from "../components/Sidebar";
import FileUpload from "../components/FileUpload";
import ResultCard from "../components/ResultCard";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import { detectVideo } from "../services/detectionService";

export default function VideoDetectionPage() {
  const [file, setFile] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleFileSelect = (selectedFile) => {
    setFile(selectedFile);
    setError(null);
    setResult(null);
  };

  const handleFileRemove = () => {
    setFile(null);
    setError(null);
    setResult(null);
  };

  const handleAnalyze = async () => {
    if (!file) {
      setError("Please select a video file to analyze.");
      return;
    }

    setAnalyzing(true);
    setError(null);
    setResult(null);

    try {
      const response = await detectVideo(file);
      setResult(response);
    } catch (err) {
      setError(err.message || "Failed to analyze video. Please try again.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setResult(null);
    setError(null);
  };

  return (
    <div className="app-shell-layout">
      <Sidebar />
      <main className="app-main-content">
        <div className="page-container max-w-4xl">
          <div className="page-header">
            <div className="header-meta">
              <span className="page-eyebrow">Temporal Forensics</span>
              <h1 className="page-title">Deepfake Video Detection</h1>
              <p className="page-subtitle">
                Inspect video recordings (.mp4, .mov, .avi, .mkv) for facial warps, lip synchronization mismatches, and inter-frame artifacts.
              </p>
            </div>
          </div>

          {error && (
            <ErrorMessage
              message={error}
              onDismiss={() => setError(null)}
              onRetry={file ? handleAnalyze : null}
            />
          )}

          {!result ? (
            <div className="analysis-panel card">
              <FileUpload
                type="video"
                accept=".mp4,.mov,.avi,.mkv,.webm"
                selectedFile={file}
                onFileSelect={handleFileSelect}
                onFileRemove={handleFileRemove}
                disabled={analyzing}
                error={error}
                onError={setError}
              />

              <div className="panel-actions">
                <button
                  type="button"
                  className="btn btn-primary btn-lg"
                  onClick={handleAnalyze}
                  disabled={!file || analyzing}
                >
                  {analyzing ? (
                    <div className="btn-spinner-row">
                      <LoadingSpinner size="sm" message="" />
                      <span>Analyzing video...</span>
                    </div>
                  ) : (
                    "Analyze Video"
                  )}
                </button>
              </div>

              {analyzing && (
                <div className="analysis-progress-card">
                  <LoadingSpinner
                    message="Extracting video frames & evaluating temporal neural consistency..."
                    size="md"
                  />
                </div>
              )}
            </div>
          ) : (
            <ResultCard
              resultData={result}
              fileName={file?.name}
              onReset={handleReset}
            />
          )}
        </div>
      </main>
    </div>
  );
}
