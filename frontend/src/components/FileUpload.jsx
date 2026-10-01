import { useState, useRef, useEffect } from "react";
import { validateImageFile, validateVideoFile, validateAudioFile } from "../utils/validators";

export default function FileUpload({
  type = "image", // "image" | "video" | "audio"
  accept = "*",
  selectedFile = null,
  onFileSelect,
  onFileRemove,
  disabled = false,
  error = null,
  onError,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState(null);
  const fileInputRef = useRef(null);

  // Manage object URL for previews
  useEffect(() => {
    if (!selectedFile) {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        setPreviewUrl(null);
      }
      return;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);

    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [selectedFile]);

  const handleValidation = (file) => {
    let result = { isValid: true, error: null };
    if (type === "image") {
      result = validateImageFile(file);
    } else if (type === "video") {
      result = validateVideoFile(file);
    } else if (type === "audio") {
      result = validateAudioFile(file);
    }

    if (!result.isValid) {
      if (onError) onError(result.error);
      return false;
    }
    if (onError) onError(null);
    return true;
  };

  const handleFile = (file) => {
    if (!file) return;
    if (handleValidation(file)) {
      onFileSelect(file);
    }
  };

  const onDragOver = (e) => {
    e.preventDefault();
    if (!disabled) setIsDragging(true);
  };

  const onDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const onBrowseClick = () => {
    if (!disabled && fileInputRef.current) {
      fileInputRef.current.click();
    }
  };

  const formatFileSize = (bytes) => {
    if (!bytes || bytes === 0) return "0 B";
    const k = 1024;
    const sizes = ["B", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
  };

  return (
    <div className="file-upload-container">
      <input
        ref={fileInputRef}
        type="file"
        accept={accept}
        onChange={(e) => {
          if (e.target.files && e.target.files[0]) {
            handleFile(e.target.files[0]);
          }
        }}
        style={{ display: "none" }}
        disabled={disabled}
        id={`file-input-${type}`}
      />

      {!selectedFile ? (
        <div
          className={`dropzone ${isDragging ? "dropzone-active" : ""} ${
            disabled ? "dropzone-disabled" : ""
          }`}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          onClick={onBrowseClick}
          role="button"
          tabIndex={0}
          aria-label={`Upload ${type} file`}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              onBrowseClick();
            }
          }}
        >
          <div className="dropzone-icon">
            <svg
              width="44"
              height="44"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
          </div>
          <p className="dropzone-title">
            Drag & drop your {type} file here, or{" "}
            <span className="dropzone-link">browse</span>
          </p>
          <p className="dropzone-hint">
            Accepted formats: {accept.replace(/\./g, "").toUpperCase()} (Max 100MB)
          </p>
        </div>
      ) : (
        <div className="file-preview-card">
          <div className="file-preview-media">
            {type === "image" && previewUrl && (
              <img
                src={previewUrl}
                alt="Upload preview"
                className="preview-image"
              />
            )}
            {type === "video" && previewUrl && (
              <video
                src={previewUrl}
                controls
                className="preview-video"
              >
                Your browser does not support the video tag.
              </video>
            )}
            {type === "audio" && previewUrl && (
              <div className="preview-audio-wrapper">
                <div className="audio-icon-badge">
                  <svg
                    width="32"
                    height="32"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                  >
                    <path d="M9 18V5l12-2v13" />
                    <circle cx="6" cy="18" r="3" />
                    <circle cx="18" cy="16" r="3" />
                  </svg>
                </div>
                <audio src={previewUrl} controls className="preview-audio">
                  Your browser does not support audio playback.
                </audio>
              </div>
            )}
          </div>

          <div className="file-info-row">
            <div className="file-metadata">
              <span className="file-name" title={selectedFile.name}>
                {selectedFile.name}
              </span>
              <span className="file-size">{formatFileSize(selectedFile.size)}</span>
            </div>
            {!disabled && (
              <button
                type="button"
                className="btn btn-sm btn-ghost-danger"
                onClick={onFileRemove}
                title="Remove file"
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <polyline points="3 6 5 6 21 6" />
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                  <line x1="10" y1="11" x2="10" y2="17" />
                  <line x1="14" y1="11" x2="14" y2="17" />
                </svg>
                Remove
              </button>
            )}
          </div>
        </div>
      )}

      {error && <p className="field-error-message">{error}</p>}
    </div>
  );
}
