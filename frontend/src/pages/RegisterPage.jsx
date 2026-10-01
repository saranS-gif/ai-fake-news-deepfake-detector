import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { registerUser } from "../services/authService";
import {
  validateEmail,
  validatePassword,
  validateConfirmPassword,
} from "../utils/validators";
import ErrorMessage from "../components/ErrorMessage";
import LoadingSpinner from "../components/LoadingSpinner";

export default function RegisterPage() {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");

  const [formErrors, setFormErrors] = useState({});
  const [serverError, setServerError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const navigate = useNavigate();

  const handleValidation = () => {
    const errors = {};

    if (!name.trim()) {
      errors.name = "Full name is required.";
    }

    const emailVal = validateEmail(email);
    if (!emailVal.isValid) {
      errors.email = emailVal.error;
    }

    const passwordVal = validatePassword(password);
    if (!passwordVal.isValid) {
      errors.password = passwordVal.error;
    }

    const confirmVal = validateConfirmPassword(password, confirmPassword);
    if (!confirmVal.isValid) {
      errors.confirmPassword = confirmVal.error;
    }

    setFormErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setServerError("");

    if (!handleValidation()) {
      return;
    }

    setSubmitting(true);
    try {
      await registerUser(name, email, password);
      // Clean up sensitive state immediately
      setPassword("");
      setConfirmPassword("");
      navigate("/dashboard");
    } catch (err) {
      setServerError(err.message || "Failed to create account. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-page-container">
      <div className="auth-card">
        <div className="auth-header">
          <Link to="/" className="auth-logo-badge">
            <svg
              width="28"
              height="28"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
            >
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
              <path d="M9 12l2 2 4-4" />
            </svg>
          </Link>
          <h2 className="auth-title">Create an Account</h2>
          <p className="auth-subtitle">
            Join the AI Fake News & Deepfake verification platform
          </p>
        </div>

        {serverError && (
          <ErrorMessage
            message={serverError}
            onDismiss={() => setServerError("")}
          />
        )}

        <form onSubmit={handleSubmit} className="auth-form" noValidate>
          <div className="form-group">
            <label htmlFor="reg-name" className="form-label">
              Full Name
            </label>
            <input
              id="reg-name"
              type="text"
              className={`form-input ${formErrors.name ? "input-error" : ""}`}
              placeholder="e.g. Alex Morgan"
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                if (formErrors.name) setFormErrors({ ...formErrors, name: null });
              }}
              disabled={submitting}
              autoComplete="name"
            />
            {formErrors.name && (
              <p className="field-error-message">{formErrors.name}</p>
            )}
          </div>

          <div className="form-group">
            <label htmlFor="reg-email" className="form-label">
              Email Address
            </label>
            <input
              id="reg-email"
              type="email"
              className={`form-input ${formErrors.email ? "input-error" : ""}`}
              placeholder="alex@example.com"
              value={email}
              onChange={(e) => {
                setEmail(e.target.value);
                if (formErrors.email) setFormErrors({ ...formErrors, email: null });
              }}
              disabled={submitting}
              autoComplete="email"
            />
            {formErrors.email && (
              <p className="field-error-message">{formErrors.email}</p>
            )}
          </div>

          <div className="form-group">
            <label htmlFor="reg-password" className="form-label">
              Password (Min. 6 characters)
            </label>
            <input
              id="reg-password"
              type="password"
              className={`form-input ${formErrors.password ? "input-error" : ""}`}
              placeholder="••••••••"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (formErrors.password) setFormErrors({ ...formErrors, password: null });
              }}
              disabled={submitting}
              autoComplete="new-password"
            />
            {formErrors.password && (
              <p className="field-error-message">{formErrors.password}</p>
            )}
          </div>

          <div className="form-group">
            <label htmlFor="reg-confirm-password" className="form-label">
              Confirm Password
            </label>
            <input
              id="reg-confirm-password"
              type="password"
              className={`form-input ${
                formErrors.confirmPassword ? "input-error" : ""
              }`}
              placeholder="••••••••"
              value={confirmPassword}
              onChange={(e) => {
                setConfirmPassword(e.target.value);
                if (formErrors.confirmPassword)
                  setFormErrors({ ...formErrors, confirmPassword: null });
              }}
              disabled={submitting}
              autoComplete="new-password"
            />
            {formErrors.confirmPassword && (
              <p className="field-error-message">{formErrors.confirmPassword}</p>
            )}
          </div>

          <button
            type="submit"
            className="btn btn-primary btn-block btn-lg"
            disabled={submitting}
          >
            {submitting ? (
              <div className="btn-spinner-row">
                <LoadingSpinner size="sm" message="" />
                <span>Creating account...</span>
              </div>
            ) : (
              "Create Account"
            )}
          </button>
        </form>

        <div className="auth-footer-prompt">
          <span>Already have an account?</span>{" "}
          <Link to="/login" className="auth-link">
            Sign In
          </Link>
        </div>
      </div>
    </div>
  );
}
