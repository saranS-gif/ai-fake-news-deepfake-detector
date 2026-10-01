import { Link } from "react-router-dom";

export default function DetectionCard({
  title,
  description,
  to,
  icon,
  acceptedTypes,
  badgeText,
}) {
  return (
    <div className="detection-hub-card">
      <div className="detection-card-top">
        <div className="detection-card-icon" aria-hidden="true">
          {icon}
        </div>
        {badgeText && <span className="detection-card-badge">{badgeText}</span>}
      </div>

      <h3 className="detection-card-title">{title}</h3>
      <p className="detection-card-desc">{description}</p>

      {acceptedTypes && (
        <div className="detection-card-types">
          <span className="types-label">Supported:</span>
          <span className="types-value">{acceptedTypes}</span>
        </div>
      )}

      <div className="detection-card-footer">
        <Link to={to} className="btn btn-outline-primary btn-block">
          Start Analysis &rarr;
        </Link>
      </div>
    </div>
  );
}
