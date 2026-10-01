import { useState } from "react";
import Sidebar from "../components/Sidebar";
import ResultCard from "../components/ResultCard";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import { validateText } from "../utils/validators";
import { detectText } from "../services/detectionService";

export default function TextDetectionPage() {
  const [text, setText] = useState("");
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const characterCount = text.length;
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;

  const handleClear = () => {
    setText("");
    setError(null);
    setResult(null);
  };

  const handleAnalyze = async () => {
    const val = validateText(text);
    if (!val.isValid) {
      setError(val.error);
      return;
    }

    setAnalyzing(true);
    setError(null);
    setResult(null);

    try {
      // Send JSON: { "text": "user entered text" } to POST /api/detect/text
      const response = await detectText(text.trim());
      setResult(response);
    } catch (err) {
      setError(err.message || "Failed to analyze text. Please try again.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleReset = () => {
    setText("");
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
              <span className="page-eyebrow">NLP & Stylometric Forensics</span>
              <h1 className="page-title">AI Fake News & Text Detector</h1>
              <p className="page-subtitle">
                Paste articles, statements, or social posts to scan for synthetic text patterns, AI hallucination artifacts, and disinformation rhetoric.
              </p>
            </div>
          </div>

          {error && (
            <ErrorMessage
              message={error}
              onDismiss={() => setError(null)}
              onRetry={text ? handleAnalyze : null}
            />
          )}

          {!result ? (
            <div className="analysis-panel card">
              <div className="textarea-wrapper">
                <textarea
                  className="analysis-textarea"
                  rows={9}
                  placeholder="Paste news article, statement, social post, or headline text here..."
                  value={text}
                  onChange={(e) => {
                    setText(e.target.value);
                    if (error) setError(null);
                  }}
                  disabled={analyzing}
                  aria-label="Text for fake news analysis"
                />

                <div className="textarea-footer">
                  <div className="text-counts">
                    <span>{characterCount} characters</span>
                    <span className="dot-sep">&bull;</span>
                    <span>{wordCount} words</span>
                  </div>

                  <div className="text-actions">
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={handleClear}
                      disabled={!text || analyzing}
                    >
                      Clear
                    </button>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={handleAnalyze}
                      disabled={!text.trim() || analyzing}
                    >
                      {analyzing ? (
                        <div className="btn-spinner-row">
                          <LoadingSpinner size="sm" message="" />
                          <span>Analyzing text...</span>
                        </div>
                      ) : (
                        "Analyze Text"
                      )}
                    </button>
                  </div>
                </div>
              </div>

              {analyzing && (
                <div className="analysis-progress-card">
                  <LoadingSpinner
                    message="Evaluating stylometric patterns & neural perplexity..."
                    size="md"
                  />
                </div>
              )}
            </div>
          ) : (
            <ResultCard
              resultData={result}
              fileName="Direct Text Snippet"
              onReset={handleReset}
            />
          )}
        </div>
      </main>
    </div>
  );
}
