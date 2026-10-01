import { initializeApp } from "firebase/app";
import { getAuth } from "firebase/auth";

const firebaseConfig = {
  apiKey: "AIzaSyC7s9hkJcYNPV9tO312nTn_f4SASF1RCNM",
  authDomain: "ai-fake-detection-a56a1.firebaseapp.com",
  projectId: "ai-fake-detection-a56a1",
  storageBucket: "ai-fake-detection-a56a1.firebasestorage.app",
  messagingSenderId: "912605282500",
  appId: "1:912605282500:web:19939deec0e0884371c991",
  measurementId: "G-9HV04XX720",
};

const app = initializeApp(firebaseConfig);
export const auth = getAuth(app);
export default app;
