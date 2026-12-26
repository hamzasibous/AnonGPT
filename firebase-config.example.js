// Copy this file to firebase-config.js and fill in your Firebase Web App credentials.
// Never commit real production secrets or private keys; Firebase Web config values are
// client identifiers protected by Firebase App Check and Firestore Security Rules.

export const firebaseConfig = {
  apiKey: "YOUR_FIREBASE_API_KEY",
  authDomain: "YOUR_PROJECT_ID.firebaseapp.com",
  projectId: "YOUR_PROJECT_ID",
  storageBucket: "YOUR_PROJECT_ID.firebasestorage.app",
  messagingSenderId: "YOUR_MESSAGING_SENDER_ID",
  appId: "YOUR_FIREBASE_APP_ID"
};

// Set to true for local development / hackathon judging, and register the printed
// debug token in Firebase Console -> App Check -> Apps -> Manage debug tokens.
export const DEBUG_APPCHECK = true;

// Required when DEBUG_APPCHECK is false in production hosting.
export const RECAPTCHA_SITE_KEY = "";

// Optional local Python Privacy Guard URL (leave as default or "" to disable).
export const GUARD_URL = "http://localhost:8787";
