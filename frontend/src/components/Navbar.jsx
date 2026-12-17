import { useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";

export default function Navbar() {
  const { user, isAuthenticated, logout } = useAuth();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [detectDropdownOpen, setDetectDropdownOpen] = useState(false);
  const navigate = useNavigate();

  const handleLogout = async () => {
    try {
      await logout();
      setMobileMenuOpen(false);
      navigate("/login");
    } catch (err) {
      console.error("Logout failed:", err);
    }
  };

  const closeMobileMenu = () => {
    setMobileMenuOpen(false);
    setDetectDropdownOpen(false);
  };

  return (
    <header className="navbar-header">
      <div className="navbar-container">
        <Link to={isAuthenticated ? "/dashboard" : "/"} className="navbar-brand" onClick={closeMobileMenu}>
          <div className="brand-logo-icon">
            <svg
              width="24"
              height="24"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
              <path d="M9 12l2 2 4-4" />
            </svg>
          </div>
          <span className="brand-title">AI Fake Detector</span>
        </Link>

        {/* Desktop Nav */}
        <nav className="desktop-nav" aria-label="Main Navigation">
          {isAuthenticated ? (
            <>
              <NavLink
                to="/dashboard"
                className={({ isActive }) =>
                  `nav-link ${isActive ? "active" : ""}`
                }
              >
                Dashboard
              </NavLink>

              <div
                className="nav-dropdown"
                onMouseEnter={() => setDetectDropdownOpen(true)}
                onMouseLeave={() => setDetectDropdownOpen(false)}
              >
                <button
                  type="button"
                  className="nav-link dropdown-toggle"
                  onClick={() => setDetectDropdownOpen((prev) => !prev)}
                  aria-expanded={detectDropdownOpen}
                >
                  Detect
                  <svg
                    width="14"
                    height="14"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    className={`dropdown-arrow ${detectDropdownOpen ? "open" : ""}`}
                  >
                    <polyline points="6 9 12 15 18 9" />
                  </svg>
                </button>

                {detectDropdownOpen && (
                  <div className="dropdown-menu">
                    <Link
                      to="/detect/image"
                      className="dropdown-item"
                      onClick={() => setDetectDropdownOpen(false)}
                    >
                      <span className="dropdown-item-title">Image Detection</span>
                      <span className="dropdown-item-sub">JPG, PNG, WebP</span>
                    </Link>
                    <Link
                      to="/detect/video"
                      className="dropdown-item"
                      onClick={() => setDetectDropdownOpen(false)}
                    >
                      <span className="dropdown-item-title">Video Detection</span>
                      <span className="dropdown-item-sub">MP4, MOV, WebM</span>
                    </Link>
                    <Link
                      to="/detect/audio"
                      className="dropdown-item"
                      onClick={() => setDetectDropdownOpen(false)}
                    >
                      <span className="dropdown-item-title">Audio Detection</span>
                      <span className="dropdown-item-sub">MP3, WAV, M4A, OGG</span>
                    </Link>
                    <Link
                      to="/detect/text"
                      className="dropdown-item"
                      onClick={() => setDetectDropdownOpen(false)}
                    >
                      <span className="dropdown-item-title">Text News Detection</span>
                      <span className="dropdown-item-sub">Articles & Claims</span>
                    </Link>
                  </div>
                )}
              </div>

              <NavLink
                to="/history"
                className={({ isActive }) =>
                  `nav-link ${isActive ? "active" : ""}`
                }
              >
                History
              </NavLink>

              <NavLink
                to="/profile"
                className={({ isActive }) =>
                  `nav-link ${isActive ? "active" : ""}`
                }
              >
                Profile
              </NavLink>

              <button
                type="button"
                className="btn btn-sm btn-outline-danger nav-logout-btn"
                onClick={handleLogout}
              >
                Logout
              </button>
            </>
          ) : (
            <>
              <Link to="/login" className="nav-link">
                Login
              </Link>
              <Link to="/register" className="btn btn-sm btn-primary">
                Register
              </Link>
            </>
          )}
        </nav>

        {/* Mobile menu button */}
        <button
          type="button"
          className="mobile-toggle-btn"
          onClick={() => setMobileMenuOpen((prev) => !prev)}
          aria-label="Toggle navigation menu"
          aria-expanded={mobileMenuOpen}
        >
          <svg
            width="24"
            height="24"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            {mobileMenuOpen ? (
              <>
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </>
            ) : (
              <>
                <line x1="3" y1="12" x2="21" y2="12" />
                <line x1="3" y1="6" x2="21" y2="6" />
                <line x1="3" y1="18" x2="21" y2="18" />
              </>
            )}
          </svg>
        </button>
      </div>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="mobile-drawer">
          <div className="mobile-drawer-content">
            {isAuthenticated ? (
              <>
                <div className="mobile-user-greeting">
                  <span className="greeting-label">Signed in as</span>
                  <span className="greeting-name">
                    {user?.displayName || user?.email}
                  </span>
                </div>

                <div className="mobile-links-section">
                  <NavLink
                    to="/dashboard"
                    className="mobile-link"
                    onClick={closeMobileMenu}
                  >
                    Dashboard
                  </NavLink>

                  <div className="mobile-category-title">Detection Types</div>
                  <NavLink
                    to="/detect/image"
                    className="mobile-sublink"
                    onClick={closeMobileMenu}
                  >
                    Image Detection
                  </NavLink>
                  <NavLink
                    to="/detect/video"
                    className="mobile-sublink"
                    onClick={closeMobileMenu}
                  >
                    Video Detection
                  </NavLink>
                  <NavLink
                    to="/detect/audio"
                    className="mobile-sublink"
                    onClick={closeMobileMenu}
                  >
                    Audio Detection
                  </NavLink>
                  <NavLink
                    to="/detect/text"
                    className="mobile-sublink"
                    onClick={closeMobileMenu}
                  >
                    Text News Detection
                  </NavLink>

                  <div className="mobile-divider" />

                  <NavLink
                    to="/history"
                    className="mobile-link"
                    onClick={closeMobileMenu}
                  >
                    History
                  </NavLink>
                  <NavLink
                    to="/profile"
                    className="mobile-link"
                    onClick={closeMobileMenu}
                  >
                    Profile
                  </NavLink>
                </div>

                <div className="mobile-drawer-footer">
                  <button
                    type="button"
                    className="btn btn-outline-danger btn-block"
                    onClick={handleLogout}
                  >
                    Logout
                  </button>
                </div>
              </>
            ) : (
              <div className="mobile-guest-links">
                <Link
                  to="/"
                  className="mobile-link"
                  onClick={closeMobileMenu}
                >
                  Home
                </Link>
                <Link
                  to="/login"
                  className="mobile-link"
                  onClick={closeMobileMenu}
                >
                  Login
                </Link>
                <Link
                  to="/register"
                  className="btn btn-primary btn-block"
                  onClick={closeMobileMenu}
                >
                  Register
                </Link>
              </div>
            )}
          </div>
        </div>
      )}
    </header>
  );
}
