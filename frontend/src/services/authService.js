import {
  createUserWithEmailAndPassword,
  signInWithEmailAndPassword,
  signOut,
  updateProfile,
} from "firebase/auth";
import { auth } from "../firebase";
import { apiPost } from "./api";

export async function verifyBackendToken(idToken) {
  if (!idToken) return null;
  return await apiPost("/api/auth/verify", { id_token: idToken });
}

function formatFirebaseError(error) {
  if (!error) return "An unexpected error occurred.";
  const code = error.code || "";
  switch (code) {
    case "auth/email-already-in-use":
      return "An account with this email already exists. Please log in.";
    case "auth/invalid-email":
      return "The email address is invalid.";
    case "auth/operation-not-allowed":
      return "Email/password accounts are not enabled in Firebase.";
    case "auth/weak-password":
      return "Password must be at least 6 characters long.";
    case "auth/user-disabled":
      return "This user account has been disabled.";
    case "auth/user-not-found":
      return "No user found with this email address.";
    case "auth/wrong-password":
    case "auth/invalid-credential":
      return "Invalid email or password.";
    case "auth/too-many-requests":
      return "Too many failed attempts. Please wait and try again.";
    case "auth/network-request-failed":
      return "Network error. Please check your internet connection.";
    default:
      return error.message || "Authentication failed. Please try again.";
  }
}

export async function registerUser(name, email, password) {
  try {
    const userCredential = await createUserWithEmailAndPassword(
      auth,
      email.trim(),
      password
    );

    if (name && userCredential.user) {
      await updateProfile(userCredential.user, {
        displayName: name.trim(),
      });
    }

    const token = await userCredential.user.getIdToken(true);

    // Notify FastAPI backend so it creates/updates the user profile in Supabase PostgreSQL
    try {
      await verifyBackendToken(token);
    } catch (syncError) {
      if (syncError?.status === 401 || syncError?.status === 403) {
        await signOut(auth).catch(() => {});
        throw syncError;
      }
      console.warn("Backend user profile sync warning:", syncError.message);
      // Non-blocking for registration if backend is momentarily unreachable
    }

    return userCredential.user;
  } catch (error) {
    if (error?.status === 401 || error?.status === 403) {
      throw error;
    }
    throw new Error(formatFirebaseError(error));
  }
}

export async function loginUser(email, password) {
  try {
    const userCredential = await signInWithEmailAndPassword(
      auth,
      email.trim(),
      password
    );
    try {
      const token = await userCredential.user.getIdToken();
      await verifyBackendToken(token);
    } catch (syncError) {
      if (syncError?.status === 401 || syncError?.status === 403) {
        await signOut(auth).catch(() => {});
        throw syncError;
      }
      console.warn("Backend auth verification warning:", syncError.message);
    }
    return userCredential.user;
  } catch (error) {
    if (error?.status === 401 || error?.status === 403) {
      throw error;
    }
    throw new Error(formatFirebaseError(error));
  }
}

export async function logoutUser() {
  try {
    await signOut(auth);
  } catch (error) {
    throw new Error(formatFirebaseError(error));
  }
}

export function getCurrentUser() {
  return auth.currentUser;
}

export async function getIdToken(forceRefresh = false) {
  if (typeof auth.authStateReady === "function") {
    await auth.authStateReady();
  }
  if (!auth.currentUser) return null;
  return await auth.currentUser.getIdToken(forceRefresh);
}
