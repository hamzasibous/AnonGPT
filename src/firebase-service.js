import { initializeApp } from "https://www.gstatic.com/firebasejs/12.5.0/firebase-app.js";
import { initializeAppCheck, ReCaptchaEnterpriseProvider } from "https://www.gstatic.com/firebasejs/12.5.0/firebase-app-check.js";
import { getAI, GoogleAIBackend } from "https://www.gstatic.com/firebasejs/12.5.0/firebase-ai.js";
import { getRemoteConfig, fetchAndActivate, getValue } from "https://www.gstatic.com/firebasejs/12.5.0/firebase-remote-config.js";
import {
  getAuth,
  onAuthStateChanged,
  signInAnonymously,
  signInWithPopup,
  linkWithPopup,
  signOut,
  GoogleAuthProvider,
} from "https://www.gstatic.com/firebasejs/12.5.0/firebase-auth.js";
import {
  getFirestore,
  doc,
  setDoc,
  deleteDoc,
  collection,
  getDocs,
  addDoc,
} from "https://www.gstatic.com/firebasejs/12.5.0/firebase-firestore.js";

export const DEFAULT_POLICY = {
  long_note_chars: 4000,
  cloud_model: "gemini-3.5-flash-lite",
  strict_enterprise_mode: false,
  pii_auto_protect: true,
  enable_multimodal_cloud: true,
};

function isPlaceholderConfig(cfg) {
  return !cfg || !cfg.apiKey || cfg.apiKey.includes("YOUR_") || !cfg.projectId || cfg.projectId.includes("YOUR_");
}

export async function initFirebasePlatform() {
  let cfgModule = null;
  try {
    cfgModule = await import("../firebase-config.js");
  } catch {
    return {
      configured: false,
      reason: "firebase-config.js not found — running in local-first mode.",
      guardUrl: "http://localhost:8787",
      policy: { ...DEFAULT_POLICY },
    };
  }

  const {
    firebaseConfig,
    RECAPTCHA_SITE_KEY = "",
    DEBUG_APPCHECK = true,
    GUARD_URL = "http://localhost:8787",
  } = cfgModule;

  if (isPlaceholderConfig(firebaseConfig)) {
    return {
      configured: false,
      reason: "firebase-config.js has placeholder credentials — running in local-first mode.",
      guardUrl: GUARD_URL,
      policy: { ...DEFAULT_POLICY },
    };
  }

  if (DEBUG_APPCHECK) {
    // self.FIREBASE_APPCHECK_DEBUG_TOKEN = true;
  }

  const app = initializeApp(firebaseConfig);
  let appCheckStatus = "active";
  try {
    /* initializeAppCheck(app, {
      provider: new ReCaptchaEnterpriseProvider(RECAPTCHA_SITE_KEY || "debug"),
      isTokenAutoRefreshEnabled: true,
    }); */
  } catch (err) {
    appCheckStatus = `warning: ${err.message}`;
  }

  const ai = getAI(app, { backend: new GoogleAIBackend() });
  const auth = getAuth(app);
  const db = getFirestore(app);
  const rc = getRemoteConfig(app);
  rc.defaultConfig = { ...DEFAULT_POLICY };
  rc.settings = { minimumFetchIntervalMillis: 60000 };

  const policy = { ...DEFAULT_POLICY };
  let remoteConfigStatus = "defaults";

  async function refreshRemoteConfig() {
    try {
      await fetchAndActivate(rc);
      policy.long_note_chars = Number(getValue(rc, "long_note_chars").asNumber()) || DEFAULT_POLICY.long_note_chars;
      policy.cloud_model = getValue(rc, "cloud_model").asString() || DEFAULT_POLICY.cloud_model;
      policy.strict_enterprise_mode = getValue(rc, "strict_enterprise_mode").asBoolean();
      policy.pii_auto_protect = getValue(rc, "pii_auto_protect").asBoolean();
      policy.enable_multimodal_cloud = getValue(rc, "enable_multimodal_cloud").asBoolean();
      remoteConfigStatus = "synced";
    } catch {
      remoteConfigStatus = "offline/defaults";
    }
    return { ...policy };
  }

  await refreshRemoteConfig();

  return {
    configured: true,
    app,
    ai,
    auth,
    db,
    rc,
    policy,
    guardUrl: GUARD_URL,
    diagnostics: {
      projectId: firebaseConfig.projectId,
      appCheckStatus,
      getRemoteConfigStatus: () => remoteConfigStatus,
    },
    refreshRemoteConfig,
    authActions: {
      onAuthStateChanged: (cb) => onAuthStateChanged(auth, cb),
      signInAnon: () => signInAnonymously(auth),
      signInGoogle: async () => {
        const provider = new GoogleAuthProvider();
        if (auth.currentUser?.isAnonymous) {
          try {
            return await linkWithPopup(auth.currentUser, provider);
          } catch (err) {
            if (err?.code === "auth/credential-already-in-use") {
              return signInWithPopup(auth, provider);
            }
            throw err;
          }
        }
        return signInWithPopup(auth, provider);
      },
      signOutUser: () => signOut(auth),
    },
    cloudNotes: {
      async pushNote(uid, note) {
        if (!uid) return;
        const ref = doc(db, "users", uid, "notes", note.id);
        await setDoc(ref, {
          title: note.title || "",
          body: note.body || "",
          workspace: note.workspace || "general",
          tags: Array.isArray(note.tags) ? note.tags.slice(0, 12) : [],
          pinned: Boolean(note.pinned),
          private: false,
          updated: Number(note.updated || Date.now()),
        });
        return { synced: true, deletedFromCloud: false };
      },
      async deleteNote(uid, noteId) {
        if (!uid) return;
        await deleteDoc(doc(db, "users", uid, "notes", noteId));
      },
      async pullNotes(uid) {
        if (!uid) return new Map();
        const cloud = new Map();
        const snap = await getDocs(collection(db, "users", uid, "notes"));
        snap.forEach((d) => cloud.set(d.id, d.data()));
        return cloud;
      },
      async pushTelemetry(uid, event) {
        if (!uid) return;
        await addDoc(collection(db, "users", uid, "telemetry"), {
          task: event.task,
          policyMode: event.policyMode,
          inferenceSource: event.inferenceSource,
          redactedCount: event.redactedCount,
          latencyMs: event.latencyMs,
          charCount: event.charCount,
          platform: event.platform,
          createdAt: event.createdAt,
        });
      },
    },
  };
}
