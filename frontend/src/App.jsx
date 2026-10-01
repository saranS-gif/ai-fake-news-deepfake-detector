import { BrowserRouter as Router, Routes, Route, Navigate } from "react-router-dom";
import { AuthProvider } from "./context/AuthContext";
import Navbar from "./components/Navbar";
import ProtectedRoute from "./components/ProtectedRoute";

// Pages
import LandingPage from "./pages/LandingPage";
import LoginPage from "./pages/LoginPage";
import RegisterPage from "./pages/RegisterPage";
import DashboardPage from "./pages/DashboardPage";
import ImageDetectionPage from "./pages/ImageDetectionPage";
import VideoDetectionPage from "./pages/VideoDetectionPage";
import AudioDetectionPage from "./pages/AudioDetectionPage";
import TextDetectionPage from "./pages/TextDetectionPage";
import HistoryPage from "./pages/HistoryPage";
import ProfilePage from "./pages/ProfilePage";

export default function App() {
  return (
    <AuthProvider>
      <Router>
        <div className="app-container">
          <Navbar />
          <Routes>
            {/* Public routes */}
            <Route path="/" element={<LandingPage />} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />

            {/* Protected routes */}
            <Route
              path="/dashboard"
              element={
                <ProtectedRoute>
                  <DashboardPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/detect/image"
              element={
                <ProtectedRoute>
                  <ImageDetectionPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/detect/video"
              element={
                <ProtectedRoute>
                  <VideoDetectionPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/detect/audio"
              element={
                <ProtectedRoute>
                  <AudioDetectionPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/detect/text"
              element={
                <ProtectedRoute>
                  <TextDetectionPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/history"
              element={
                <ProtectedRoute>
                  <HistoryPage />
                </ProtectedRoute>
              }
            />
            <Route
              path="/profile"
              element={
                <ProtectedRoute>
                  <ProfilePage />
                </ProtectedRoute>
              }
            />

            {/* Fallback */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </div>
      </Router>
    </AuthProvider>
  );
}
