import { getApp, getApps, initializeApp } from "firebase/app";
import { getAuth } from "firebase/auth";

const firebaseConfig = {
  apiKey: import.meta.env.VITE_FIREBASE_API_KEY || "AIzaSyC7s9hkJcYNPV9tO312nTn_f4SASF1RCNM",
  authDomain: import.meta.env.VITE_FIREBASE_AUTH_DOMAIN || "ai-fake-detection-a56a1.firebaseapp.com",
  projectId: import.meta.env.VITE_FIREBASE_PROJECT_ID || "ai-fake-detection-a56a1",
  storageBucket:
    import.meta.env.VITE_FIREBASE_STORAGE_BUCKET || "ai-fake-detection-a56a1.firebasestorage.app",
  messagingSenderId: import.meta.env.VITE_FIREBASE_MESSAGING_SENDER_ID || "912605282500",
  appId: import.meta.env.VITE_FIREBASE_APP_ID || "1:912605282500:web:19939deec0e0884371c991",
  measurementId: import.meta.env.VITE_FIREBASE_MEASUREMENT_ID || "G-9HV04XX720",
};

const app = getApps().length > 0 ? getApp() : initializeApp(firebaseConfig);
export const auth = getAuth(app);
export default app;
