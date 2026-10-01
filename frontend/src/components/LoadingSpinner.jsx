export default function LoadingSpinner({
  message = "Loading...",
  fullScreen = false,
  size = "md",
}) {
  const spinnerElement = (
    <div className={`spinner-container ${size}`}>
      <div className="spinner-ring" aria-label="Loading indicator" />
      {message && <p className="spinner-message">{message}</p>}
    </div>
  );

  if (fullScreen) {
    return (
      <div className="spinner-fullscreen-overlay">
        {spinnerElement}
      </div>
    );
  }

  return spinnerElement;
}
