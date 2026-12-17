import { Link } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";

export default function LandingPage() {
  const { isAuthenticated } = useAuth();

  return (
    <div className="landing-page">
      {/* Hero Section */}
      <section className="hero-section">
        <div className="hero-content">
          <div className="hero-badge">
            <span className="badge-pulse" />
            Next-Gen Multi-Modal Detection Platform
          </div>
          <h1 className="hero-title">
            AI Fake News & <span className="text-gradient">Deepfake Detector</span>
          </h1>
          <p className="hero-subtitle">
            Uncover digital deception with multi-modal deep learning analysis. Inspect news articles,
            synthetic imagery, manipulated video, and cloned synthetic audio with high-precision neural models.
          </p>
          <div className="hero-cta-group">
            {isAuthenticated ? (
              <Link to="/dashboard" className="btn btn-lg btn-primary">
                Go to Dashboard &rarr;
              </Link>
            ) : (
              <>
                <Link to="/register" className="btn btn-lg btn-primary">
                  Create Account
                </Link>
                <Link to="/login" className="btn btn-lg btn-outline-dark">
                  Sign In
                </Link>
              </>
            )}
          </div>
          <div className="hero-trust-bar">
            <span>Powered by PyTorch Deep Models</span>
            <span className="dot-sep">&bull;</span>
            <span>FastAPI REST Architecture</span>
            <span className="dot-sep">&bull;</span>
            <span>Probabilistic Confidence Scoring</span>
          </div>
        </div>
      </section>

      {/* Problem Section */}
      <section className="landing-section bg-surface">
        <div className="section-container">
          <div className="section-header text-center">
            <span className="section-eyebrow">The Challenge</span>
            <h2 className="section-title">The Rising Tide of Digital Disinformation</h2>
            <p className="section-description">
              Generative AI tools enable bad actors to forge synthetic media and hyper-realistic fake news
              at unprecedented scale, threatening media integrity and public trust.
            </p>
          </div>

          <div className="grid-3">
            <div className="feature-card">
              <div className="card-icon text-danger">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                  <line x1="12" y1="9" x2="12" y2="13" />
                  <line x1="12" y1="17" x2="12.01" y2="17" />
                </svg>
              </div>
              <h3 className="card-title">Facial & Frame Synthesis</h3>
              <p className="card-body">
                Diffusion and GAN models alter faces and expressions in videos and photos, deceiving viewers and bypassing conventional verification.
              </p>
            </div>

            <div className="feature-card">
              <div className="card-icon text-warning">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                  <path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07" />
                </svg>
              </div>
              <h3 className="card-title">Voice Clones & Spoofs</h3>
              <p className="card-body">
                Neural audio synthesis mimics vocal cadences and timbres to create convincing audio hoaxes and impersonation attacks.
              </p>
            </div>

            <div className="feature-card">
              <div className="card-icon text-primary">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                  <line x1="16" y1="13" x2="8" y2="13" />
                  <line x1="16" y1="17" x2="8" y2="17" />
                  <polyline points="10 9 9 9 8 9" />
                </svg>
              </div>
              <h3 className="card-title">Automated Fake News</h3>
              <p className="card-body">
                LLMs churn out believable fabrications and clickbait narratives designed to spread rapidly across social channels.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Solution Section */}
      <section className="landing-section">
        <div className="section-container">
          <div className="solution-layout">
            <div className="solution-text">
              <span className="section-eyebrow">The Solution</span>
              <h2 className="section-title">Multi-Modal Neural Verification Engine</h2>
              <p className="section-description">
                Our platform delivers specialized forensic classifiers tailored for each medium. Each submitted artifact is analyzed by
                deep feature extraction networks that identify artifacts invisible to the naked human eye.
              </p>
              <ul className="solution-checklist">
                <li>
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><polyline points="20 6 9 17 4 12" /></svg>
                  <span><strong>Probabilistic Confidence Scores:</strong> Nuanced metric outputs rather than simplistic binary claims.</span>
                </li>
                <li>
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><polyline points="20 6 9 17 4 12" /></svg>
                  <span><strong>Unified Investigation Dashboard:</strong> Inspect images, video clips, audio tracks, and text statements in one place.</span>
                </li>
                <li>
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><polyline points="20 6 9 17 4 12" /></svg>
                  <span><strong>Audit History & Storage:</strong> Keep an auditable forensic log of all past analyses with persistent references.</span>
                </li>
              </ul>
            </div>
            <div className="solution-visual">
              <div className="forensic-preview-card">
                <div className="forensic-card-header">
                  <span className="status-indicator-live" />
                  <span>Real-Time Inference Engine</span>
                </div>
                <div className="forensic-metrics">
                  <div className="metric-row">
                    <span>Modality</span>
                    <span className="badge-primary">Image Forensic</span>
                  </div>
                  <div className="metric-row">
                    <span>Model Verdict</span>
                    <span className="badge-danger">FAKE (Manipulated)</span>
                  </div>
                  <div className="metric-row">
                    <span>Confidence</span>
                    <span className="metric-num">91%</span>
                  </div>
                  <div className="metric-row">
                    <span>Artifact Check</span>
                    <span className="metric-ok">Frequency Anomaly Detected</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Detection Types Section */}
      <section className="landing-section bg-surface">
        <div className="section-container">
          <div className="section-header text-center">
            <span className="section-eyebrow">Capabilities</span>
            <h2 className="section-title">Four Specialized Detection Modalities</h2>
            <p className="section-description">
              Comprehensive protection across the four dominant forms of synthetic and deceptive media.
            </p>
          </div>

          <div className="grid-4">
            <div className="modality-card">
              <div className="modality-icon image-accent">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                  <circle cx="8.5" cy="8.5" r="1.5" />
                  <polyline points="21 15 16 10 5 21" />
                </svg>
              </div>
              <h3 className="modality-title">Deepfake Image</h3>
              <p className="modality-desc">
                Spots diffusion blending, frequency distortions, and facial boundary seam inconsistencies.
              </p>
              <div className="modality-badge">JPG &bull; PNG &bull; WebP</div>
            </div>

            <div className="modality-card">
              <div className="modality-icon video-accent">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polygon points="23 7 16 12 23 17 23 7" />
                  <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
                </svg>
              </div>
              <h3 className="modality-title">Deepfake Video</h3>
              <p className="modality-desc">
                Detects inter-frame jitter, unnatural eye blinking rates, and temporal warp anomalies.
              </p>
              <div className="modality-badge">MP4 &bull; MOV &bull; WebM</div>
            </div>

            <div className="modality-card">
              <div className="modality-icon audio-accent">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
                  <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                  <line x1="12" y1="19" x2="12" y2="23" />
                  <line x1="8" y1="23" x2="16" y2="23" />
                </svg>
              </div>
              <h3 className="modality-title">AI Voice & Audio</h3>
              <p className="modality-desc">
                Examines spectral acoustic continuity and robotic vocoder phase fingerprints.
              </p>
              <div className="modality-badge">MP3 &bull; WAV &bull; M4A &bull; OGG</div>
            </div>

            <div className="modality-card">
              <div className="modality-icon text-accent">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                  <line x1="16" y1="13" x2="8" y2="13" />
                  <line x1="16" y1="17" x2="8" y2="17" />
                  <polyline points="10 9 9 9 8 9" />
                </svg>
              </div>
              <h3 className="modality-title">Fake News Text</h3>
              <p className="modality-desc">
                Scans stylometric features, rhetorical exaggeration, and statistical synthetic token patterns.
              </p>
              <div className="modality-badge">Direct Text Input</div>
            </div>
          </div>
        </div>
      </section>

      {/* How It Works Section */}
      <section className="landing-section">
        <div className="section-container">
          <div className="section-header text-center">
            <span className="section-eyebrow">Workflow</span>
            <h2 className="section-title">How Verification Works</h2>
            <p className="section-description">
              A transparent, high-integrity architecture designed for speed and forensic traceability.
            </p>
          </div>

          <div className="steps-timeline">
            <div className="step-card">
              <div className="step-number">1</div>
              <h3 className="step-title">Submit Media or Text</h3>
              <p className="step-desc">
                Drop your target file or paste text snippets into our secure, authenticated interface.
              </p>
            </div>

            <div className="step-card">
              <div className="step-number">2</div>
              <h3 className="step-title">FastAPI & Storage Pipeline</h3>
              <p className="step-desc">
                FastAPI validates the token, secures the media in Supabase Storage, and schedules inference.
              </p>
            </div>

            <div className="step-card">
              <div className="step-number">3</div>
              <h3 className="step-title">Deep Learning Inference</h3>
              <p className="step-desc">
                Trained neural classifiers evaluate artifacts, compute probability scores, and classify the sample.
              </p>
            </div>

            <div className="step-card">
              <div className="step-number">4</div>
              <h3 className="step-title">Forensic Assessment</h3>
              <p className="step-desc">
                View detailed confidence scores, result labels (REAL, FAKE, AI_GENERATED), and save to history.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="landing-section bg-surface">
        <div className="section-container">
          <div className="section-header text-center">
            <span className="section-eyebrow">Enterprise-Ready Architecture</span>
            <h2 className="section-title">Built with Security & Transparency First</h2>
          </div>

          <div className="grid-3">
            <div className="feature-card">
              <h3 className="card-title">Token-Based Verification</h3>
              <p className="card-body">
                Strict Firebase ID Token bearer authentication protects all detection endpoints from unauthorized access.
              </p>
            </div>
            <div className="feature-card">
              <h3 className="card-title">Responsible AI Disclosure</h3>
              <p className="card-body">
                Clear probabilistic disclosures avoid misleading "100% accurate" claims, empowering researchers with realistic evidence.
              </p>
            </div>
            <div className="feature-card">
              <h3 className="card-title">Audit History Log</h3>
              <p className="card-body">
                Every past scan is securely cataloged in Supabase PostgreSQL, accessible exclusively to the authenticated author.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="cta-banner-section">
        <div className="cta-banner-inner">
          <h2 className="cta-title">Ready to Verify Content with Confidence?</h2>
          <p className="cta-subtitle">
            Create your account today and start scanning text, images, videos, and audio clips.
          </p>
          <div className="cta-buttons">
            <Link to="/register" className="btn btn-lg btn-light">
              Create Free Account
            </Link>
            <Link to="/login" className="btn btn-lg btn-outline-light">
              Sign In
            </Link>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="landing-footer">
        <div className="footer-container">
          <div className="footer-brand">
            <span className="footer-logo">AI Fake News & Deepfake Detector</span>
            <p className="footer-tagline">
              Multi-modal forensic detection powered by deep learning and FastAPI.
            </p>
          </div>
          <div className="footer-meta">
            <p className="footer-copy">
              &copy; {new Date().getFullYear()} AI Fake News & Deepfake Detector. Developed for academic & hackathon demonstration.
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}
