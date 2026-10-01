import { useState } from "react";
import { Link, useNavigate, useLocation } from "react-router-dom";
import { loginUser } from "../services/authService";
import { validateEmail, validatePassword } from "../utils/validators";
import ErrorMessage from "../components/ErrorMessage";
import LoadingSpinner from "../components/LoadingSpinner";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [formErrors, setFormErrors] = useState({});
  const [serverError, setServerError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const navigate = useNavigate();
  const location = useLocation();
  const from = location.state?.from?.pathname || "/dashboard";

  const handleValidation = () => {
    const errors = {};

    const emailVal = validateEmail(email);
    if (!emailVal.isValid) {
      errors.email = emailVal.error;
    }

    const passwordVal = validatePassword(password);
    if (!passwordVal.isValid) {
      errors.password = passwordVal.error;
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
      await loginUser(email, password);
      // Immediately clear sensitive password state
      setPassword("");
      navigate(from, { replace: true });
    } catch (err) {
      setServerError(err.message || "Failed to sign in. Please verify your credentials.");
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
          <h2 className="auth-title">Welcome Back</h2>
          <p className="auth-subtitle">
            Sign in to access your detection dashboard & history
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
            <label htmlFor="login-email" className="form-label">
              Email Address
            </label>
            <input
              id="login-email"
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
            <label htmlFor="login-password" className="form-label">
              Password
            </label>
            <input
              id="login-password"
              type="password"
              className={`form-input ${formErrors.password ? "input-error" : ""}`}
              placeholder="••••••••"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (formErrors.password) setFormErrors({ ...formErrors, password: null });
              }}
              disabled={submitting}
              autoComplete="current-password"
            />
            {formErrors.password && (
              <p className="field-error-message">{formErrors.password}</p>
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
                <span>Signing in...</span>
              </div>
            ) : (
              "Sign In"
            )}
          </button>
        </form>

        <div className="auth-footer-prompt">
          <span>Don't have an account?</span>{" "}
          <Link to="/register" className="auth-link">
            Create an Account
          </Link>
        </div>
      </div>
    </div>
  );
}
