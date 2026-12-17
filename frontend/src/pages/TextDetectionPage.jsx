import { useState } from "react";
import Sidebar from "../components/Sidebar";
import ResultCard from "../components/ResultCard";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";
import { validateNewsInput, validateText } from "../utils/validators";
import { detectNews, detectText } from "../services/detectionService";

export default function TextDetectionPage() {
  const [mode, setMode] = useState("news"); // "news" -> /api/detect/news, "text" -> /api/detect/text
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const combinedInput = mode === "news" && title.trim() ? `${title.trim()} ${text}` : text;
  const characterCount = combinedInput.length;
  const wordCount = combinedInput.trim() ? combinedInput.trim().split(/\s+/).length : 0;

  const handleClear = () => {
    setTitle("");
    setText("");
    setError(null);
    setResult(null);
  };

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setError(null);
    setResult(null);
  };

  const handleAnalyze = async () => {
    const val =
      mode === "news"
        ? validateNewsInput({ title, content: text })
        : validateText(text);

    if (!val.isValid) {
      setError(val.error);
      return;
    }

    setAnalyzing(true);
    setError(null);
    setResult(null);

    try {
      const response =
        mode === "news"
          ? await detectNews({ title, content: text })
          : await detectText(text.trim());
      setResult(response);
    } catch (err) {
      setError(err.message || "Failed to analyze text. Please try again.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleReset = () => {
    setTitle("");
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
                Paste news headlines, full articles, or standalone statements to verify credibility using our trained fake-news classification pipeline.
              </p>
            </div>
          </div>

          <div className="filter-pill-bar" role="tablist" aria-label="Detection mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "news"}
              className={`filter-pill ${mode === "news" ? "active" : ""}`}
              onClick={() => handleModeChange("news")}
              disabled={analyzing}
            >
              News Article
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "text"}
              className={`filter-pill ${mode === "text" ? "active" : ""}`}
              onClick={() => handleModeChange("text")}
              disabled={analyzing}
            >
              Direct Text
            </button>
          </div>

          {error && (
            <ErrorMessage
              message={error}
              onDismiss={() => setError(null)}
              onRetry={combinedInput.trim() ? handleAnalyze : null}
            />
          )}

          {!result ? (
            <div className="analysis-panel card">
              {mode === "news" && (
                <div className="form-group" style={{ marginBottom: "1rem" }}>
                  <label htmlFor="news-title-input" className="form-label">
                    News Headline / Title (Optional)
                  </label>
                  <input
                    id="news-title-input"
                    type="text"
                    className="form-input"
                    placeholder="Enter the news headline..."
                    value={title}
                    onChange={(e) => {
                      setTitle(e.target.value);
                      if (error) setError(null);
                    }}
                    disabled={analyzing}
                    maxLength={2000}
                  />
                </div>
              )}

              <div className="textarea-wrapper">
                <textarea
                  className="analysis-textarea"
                  rows={9}
                  placeholder={
                    mode === "news"
                      ? "Paste the news article body or full story text here..."
                      : "Paste statement, social post, or text snippet here..."
                  }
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
                      disabled={(!text && !title) || analyzing}
                    >
                      Clear
                    </button>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={handleAnalyze}
                      disabled={!combinedInput.trim() || analyzing}
                    >
                      {analyzing ? (
                        <div className="btn-spinner-row">
                          <LoadingSpinner size="sm" message="" />
                          <span>Analyzing...</span>
                        </div>
                      ) : mode === "news" ? (
                        "Analyze News"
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
                    message="Evaluating stylometric patterns & TF-IDF classification..."
                    size="md"
                  />
                </div>
              )}
            </div>
          ) : (
            <ResultCard
              resultData={result}
              fileName={mode === "news" && title.trim() ? title.trim() : undefined}
              onReset={handleReset}
            />
          )}
        </div>
      </main>
    </div>
  );
}
