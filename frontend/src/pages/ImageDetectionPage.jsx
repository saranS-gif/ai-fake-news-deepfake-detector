import { useState } from "react";
import Sidebar from "../components/Sidebar";
import FileUpload from "../components/FileUpload";
import ResultCard from "../components/ResultCard";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import { detectImage } from "../services/detectionService";

export default function ImageDetectionPage() {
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
      setError("Please select an image file to analyze.");
      return;
    }

    setAnalyzing(true);
    setError(null);
    setResult(null);

    try {
      // Backend handles validation, storage, AI model, prediction, database
      const response = await detectImage(file);
      setResult(response);
    } catch (err) {
      setError(err.message || "Failed to analyze image. Please try again.");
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
              <span className="page-eyebrow">Visual Forensics</span>
              <h1 className="page-title">Deepfake Image Detection</h1>
              <p className="page-subtitle">
                Upload images (.jpg, .jpeg, .png, .webp) to analyze for facial manipulation, synthetic diffusion, and generative GAN artifacts.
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
                type="image"
                accept=".jpg,.jpeg,.png,.webp"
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
                      <span>Analyzing image...</span>
                    </div>
                  ) : (
                    "Analyze Image"
                  )}
                </button>
              </div>

              {analyzing && (
                <div className="analysis-progress-card">
                  <LoadingSpinner
                    message="Sending image to FastAPI & running neural detection model..."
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
