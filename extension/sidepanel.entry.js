import { initializeApp } from "firebase/app";
import { initializeAppCheck, ReCaptchaEnterpriseProvider } from "firebase/app-check";
import { getAI, getGenerativeModel, GoogleAIBackend, InferenceMode } from "firebase/ai";
import { scanAndTokenize, rehydrateText } from "../src/pii.js";
import { routeFor, toFirebaseInferenceMode, normalizeInferenceSource } from "../src/router.js";

export const DEFAULT_GUARD_URL = "http://127.0.0.1:8787";

async function callGuard(baseUrl, path, body = null, timeoutMs = 2500) {
  const base = String(baseUrl || "").replace(/\/+$/, "");
  if (!base) return null;
  try {
    const res = await fetch(`${base}${path}`, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    // Guard absent/offline: the extension keeps using the browser-side firewall.
    return null;
  }
}

/**
 * Bundled entry point for the Manifest V3 Chrome Extension.
 * Run `npm install && npm run build` inside `extension/` to generate `dist/sidepanel.bundle.js`
 * with zero remote CDN script imports (MV3 CSP compliant).
 *
 * When the local Guard is reachable it supplies the fine-tuned /analyze result
 * (so the extension benefits from corrections made in the web app). The Guard
 * is optional; failures fall back to the browser-side scanAndTokenize firewall.
 */
export function createExtensionHybridClient(
  firebaseConfig,
  recaptchaSiteKey = "",
  { guardUrl = DEFAULT_GUARD_URL, useGuard = true } = {},
) {
  const app = initializeApp(firebaseConfig);
  initializeAppCheck(app, {
    provider: new ReCaptchaEnterpriseProvider(recaptchaSiteKey || "debug"),
    isTokenAutoRefreshEnabled: true,
  });
  const ai = getAI(app, { backend: new GoogleAIBackend() });

  return {
    analyzeWithGuard(text) {
      return callGuard(guardUrl, "/analyze", { text: String(text || "") });
    },

    /** Share one explicit correction with the web app's fine-tuned text model. */
    async trainFromCorrection({ text, corrected = [], predicted = [], rejected = [], action = "edit" }) {
      return callGuard(guardUrl, "/train-text", { text, corrected, predicted, rejected, action });
    },

    async run(note, instruction) {
      const decision = routeFor(note, { long_note_chars: 4000 });
      const guard = decision.cloudAllowed && useGuard
        ? await callGuard(guardUrl, "/analyze", { text: note.body })
        : null;
      const guardFindings = Array.isArray(guard?.findings) ? guard.findings : [];
      const tokenState = guard
        ? {
            counters: {},
            valueToToken: new Map(
              guardFindings
                .filter((finding) => finding?.value && finding?.token)
                .map((finding) => [finding.value, finding.token]),
            ),
            tokenMap: guard?.tokenMap || {},
          }
        : null;
      const scan = decision.cloudAllowed
        ? scanAndTokenize(note.body, guardFindings, tokenState)
        : { redacted: note.body, findings: [], tokenMap: {} };
      const model = getGenerativeModel(ai, {
        mode: toFirebaseInferenceMode(decision.policyMode, InferenceMode),
        inCloudParams: { model: "gemini-2.5-flash" },
      });
      const res = await model.generateContent(`${instruction}\n\n---\n${scan.redacted}`);
      return {
        text: rehydrateText(res.response.text(), scan.tokenMap),
        source: normalizeInferenceSource(res.response.inferenceSource),
        redactedCount: scan.findings.length,
        guardUsed: Boolean(guard),
        guardModelVersion: guard?.modelVersion || null,
        decision,
      };
    },
  };
}
