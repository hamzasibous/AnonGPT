/**
 * Local-first correction records + shared geometry helpers for visual-area
 * (SAM 3) detections.
 *
 * NOTE: the app now feeds training data through `src/training-queue.js`, an
 * unbounded IndexedDB FIFO of custom-edited images. This module remains for the
 * legacy localStorage event log and for normalization helpers shared by both.
 *
 * This module ONLY collects data. It does not train, fine-tune, or call any model.
 *
 * Privacy invariants (match AnonGPT's design):
 *  - Everything is stored on-device; nothing is synced anywhere; there is no backend.
 *  - No raw pixels and no raw sensitive text are stored — only geometry (boxes),
 *    labels, scores, provenance, image dimensions, and a SHA-256 hash of the
 *    original image bytes (a link key, not the image).
 *  - Legacy private notes are excluded by default.
 *  - The dataset is opt-in, inspectable, exportable (JSONL), and clearable.
 *
 * Schema of one appended event (append-only log):
 * {
 *   id, schemaVersion, ts, action,
 *   source,                 // 'sam3' | 'none'
 *   engine, mode, blurStrength, prompts,
 *   docId, docName, imageIndex, imageName, mimeType, imageWidth, imageHeight,
 *   imageHash,              // sha256 hex of original image bytes, or null
 *   privateNote,            // legacy private-note marker (only present if recorded)
 *   predicted: [Region],    // model output BEFORE user corrections (no manual)
 *   manualBoxes: [Region],  // user-added boxes, normalized normBox
 *   rejectedIds: [string],  // predicted region ids the user marked false-positive
 *   corrected: [Region],    // predicted(minus rejected) + manual  (the training target)
 *   edit: {...} | null,     // details of the specific user action for this event
 * }
 *
 * Region = {
 *   id, label, score, source,           // source: 'predicted' | 'manual' | 'adjusted'
 *   box: [x1,y1,x2,y2],                 // pixels in imageWidth x imageHeight space
 *   normBox: [nx1,ny1,nx2,ny2],         // same box normalized to 0..1
 *   areaPct
 * }
 */

const STORAGE_KEY = "secdoc.areaCorrections.v1";
const SCHEMA_VERSION = 1;
const MAX_RECORDS = 5000;

let memoryFallback = [];
let enabled = true;
let includePrivate = false;

function clamp01(n) {
  return Math.max(0, Math.min(1, Number.isFinite(n) ? n : 0));
}

function round4(n) {
  return Math.round(n * 10000) / 10000;
}

function newId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
  return `corr_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function normalizeRegion(region, imageWidth, imageHeight, defaults = {}) {
  if (!region) return null;
  const w = Number(imageWidth) > 0 ? Number(imageWidth) : 0;
  const h = Number(imageHeight) > 0 ? Number(imageHeight) : 0;

  let box = Array.isArray(region.box) ? region.box.map(Number) : null;
  let normBox = Array.isArray(region.normBox) ? region.normBox.map(Number) : null;

  // Some callers (manual boxes in this app) supply normalized 0..1 coordinates.
  if (!box && normBox && w > 0 && h > 0) {
    box = [normBox[0] * w, normBox[1] * h, normBox[2] * w, normBox[3] * h];
  }
  if (!normBox && box && w > 0 && h > 0) {
    normBox = [box[0] / w, box[1] / h, box[2] / w, box[3] / h];
  }
  if (box) box = box.map((v) => Math.round(v));
  if (normBox) normBox = normBox.map((v) => round4(clamp01(v)));

  return {
    id: region.id != null ? String(region.id) : (defaults.id != null ? String(defaults.id) : null),
    label: typeof region.label === "string" ? region.label : (defaults.label || "unknown"),
    score: Number.isFinite(Number(region.score)) ? Number(region.score) : (defaults.score ?? null),
    source: region.source || defaults.source || "predicted",
    box: box || null,
    normBox: normBox || null,
    areaPct: Number.isFinite(Number(region.areaPct)) ? Number(region.areaPct) : null,
  };
}

function normalizeRegions(list, imageWidth, imageHeight, defaults = {}) {
  if (!Array.isArray(list)) return [];
  return list
    .map((r) => normalizeRegion(r, imageWidth, imageHeight, defaults))
    .filter(Boolean);
}

/** Split a merged `regions` array (model + manual appended) into predicted vs manual. */
export function splitPredictedVsManual(regions) {
  const predicted = [];
  const manual = [];
  for (const r of Array.isArray(regions) ? regions : []) {
    if (r && (r.label === "manual region" || r.source === "manual")) manual.push(r);
    else predicted.push(r);
  }
  return { predicted, manual };
}

export async function imageSha256(base64OrDataUrl) {
  try {
    if (typeof crypto === "undefined" || !crypto.subtle) return null;
    let b64 = String(base64OrDataUrl || "");
    const comma = b64.indexOf(",");
    if (b64.startsWith("data:") && comma !== -1) b64 = b64.slice(comma + 1);
    const bin = atob(b64.trim());
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
  } catch {
    return null;
  }
}

export function loadCorrections() {
  try {
    if (typeof localStorage === "undefined") return [...memoryFallback];
    const raw = localStorage.getItem(STORAGE_KEY);
    const list = raw ? JSON.parse(raw) : [];
    return Array.isArray(list) ? list : [];
  } catch {
    return [...memoryFallback];
  }
}

function persist(list) {
  const trimmed = list.slice(-MAX_RECORDS);
  memoryFallback = trimmed;
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // quota or unavailable storage: keep in-memory copy only
  }
  return trimmed;
}

export function isCorrectionsEnabled() { return enabled; }
export function setCorrectionsEnabled(v) { enabled = Boolean(v); }
export function setCorrectionsIncludePrivate(v) { includePrivate = Boolean(v); }

/**
 * Build (but do not store) a normalized correction record.
 * Used by the image FIFO so both collectors share the same geometry rules.
 */
export function buildCorrectionRecord(sample = {}) {
  const imageWidth = Number(sample.imageWidth) || 0;
  const imageHeight = Number(sample.imageHeight) || 0;

  const predicted = normalizeRegions(sample.predicted, imageWidth, imageHeight, { source: "predicted" });
  const manualBoxes = normalizeRegions(sample.manualBoxes, imageWidth, imageHeight, { source: "manual", label: "manual region", score: 1 });
  const rejectedIds = Array.isArray(sample.rejectedIds) ? sample.rejectedIds.map(String) : [];

  // Corrected training target = kept predicted + manual additions.
  const corrected = predicted
    .filter((r) => !rejectedIds.includes(String(r.id)))
    .concat(manualBoxes);

  const record = {
    id: newId(),
    schemaVersion: SCHEMA_VERSION,
    ts: Date.now(),
    action: sample.action || "snapshot",
    source: sample.source || "none",
    engine: sample.engine || sample.source || "none",
    mode: sample.mode || null,
    blurStrength: sample.blurStrength ?? null,
    prompts: Array.isArray(sample.prompts) ? sample.prompts.slice() : [],
    docId: sample.docId ?? null,
    docName: sample.docName ?? null,
    imageIndex: sample.imageIndex ?? null,
    imageName: sample.imageName ?? null,
    mimeType: sample.mimeType ?? null,
    imageWidth,
    imageHeight,
    imageHash: sample.imageHash ?? null,
    privateNote: Boolean(sample.privateNote),
    predicted,
    manualBoxes,
    rejectedIds,
    corrected,
    edit: sample.edit ?? null,
  };

  return record;
}

/**
 * Append one correction event to the legacy localStorage log.
 * Returns the stored record, or null if skipped.
 */
export function addCorrection(sample = {}) {
  if (!enabled) return null;
  if (sample.privateNote && !includePrivate) return null; // exclude Private notes by default
  const record = buildCorrectionRecord(sample);
  const list = loadCorrections();
  list.push(record);
  persist(list);
  return record;
}

/** Remove a single appended event by id. Returns the removed record or null. */
export function removeCorrection(id) {
  const list = loadCorrections();
  const idx = list.findIndex((r) => r && String(r.id) === String(id));
  if (idx === -1) return null;
  const [removed] = list.splice(idx, 1);
  persist(list);
  return removed;
}

/** Undo the most recent appended event. Returns the removed record or null. */
export function undoLastCorrection() {
  const list = loadCorrections();
  if (!list.length) return null;
  const removed = list.pop();
  persist(list);
  return removed;
}

export function clearCorrections() {
  memoryFallback = [];
  try { if (typeof localStorage !== "undefined") localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
  return true;
}

export function correctionStats() {
  const list = loadCorrections();
  const byAction = {};
  const bySource = {};
  let predicted = 0;
  let corrected = 0;
  let manual = 0;
  let rejected = 0;
  for (const r of list) {
    byAction[r.action] = (byAction[r.action] || 0) + 1;
    bySource[r.source] = (bySource[r.source] || 0) + 1;
    predicted += Array.isArray(r.predicted) ? r.predicted.length : 0;
    corrected += Array.isArray(r.corrected) ? r.corrected.length : 0;
    manual += Array.isArray(r.manualBoxes) ? r.manualBoxes.length : 0;
    rejected += Array.isArray(r.rejectedIds) ? r.rejectedIds.length : 0;
  }
  return { totalEvents: list.length, byAction, bySource, predicted, corrected, manual, rejected };
}

/** One JSON object per line — convenient for offline dataset building. */
export function correctionsJsonl() {
  return loadCorrections().map((r) => JSON.stringify(r)).join("\n");
}

export function correctionsJson() {
  return JSON.stringify(loadCorrections(), null, 2);
}

/** Browser download helper (no-op outside a DOM). */
export function downloadCorrections(filename = `anon-gpt-area-corrections-${Date.now()}.jsonl`) {
  if (typeof document === "undefined" || typeof Blob === "undefined") return false;
  const blob = new Blob([correctionsJsonl()], { type: "application/x-ndjson" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  return true;
}
