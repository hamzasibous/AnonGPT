/**
 * Policy-driven Hybrid Inference Router.
 * Mirrors policy/routing-policy.json across Web, Chrome Extension, Android, and iOS.
 *
 * No Firebase: `cloud` always means the user's own LLM API
 * (OpenAI-compatible endpoint configured in app settings; see src/llm-service.js).
 */

export const PolicyMode = Object.freeze({
  PREFER_ON_DEVICE: "prefer_on_device",
  PREFER_IN_CLOUD: "prefer_in_cloud",
});

/**
 * Determine the inference routing policy and rationale for a note.
 * @param {object} note
 * @param {object} policy
 * @param {object} [options]
 */
export function routeFor(note, policy = {}, options = {}) {
  const longChars = Number(policy.long_note_chars) || 4000;
  const bodyLen = (note?.body || "").length;
  const hasAttachments = Array.isArray(note?.attachments) && note.attachments.length > 0;
  const isSynthesis = Boolean(options.multiNote);

  if (hasAttachments || isSynthesis || bodyLen > longChars || note?.forceCloud) {
    const reason = hasAttachments
      ? "Cloud preferred (Multimodal)"
      : isSynthesis
        ? "Cloud preferred (Multi-note synthesis)"
        : "Cloud preferred (Long note)";
    return {
      policyMode: PolicyMode.PREFER_IN_CLOUD,
      tier: "cloudPreferred",
      why: reason,
      cloudAllowed: true,
    };
  }

  return {
    policyMode: PolicyMode.PREFER_ON_DEVICE,
    tier: "hybrid",
    why: "On-device first, cloud fallback",
    cloudAllowed: true,
  };
}

export function normalizeInferenceSource(source) {
  if (!source) return null;
  const s = String(source).toLowerCase().replace(/-/g, "_");
  if (s.includes("on_device") || s === "local" || s.includes("nano")) return "on_device";
  if (s.includes("cloud") || s.includes("api") || s.includes("remote")) return "in_cloud";
  return s;
}
