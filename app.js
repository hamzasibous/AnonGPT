import { scanAndTokenize, scanAndTokenizeExplicit, tokenizeSpans } from "./src/pii.js";
import { routeFor } from "./src/router.js";
import { localSemanticRank } from "./src/search.js";
import { recordTelemetry } from "./src/telemetry.js";
import {
  initLlmPlatform, DEFAULT_POLICY, saveGuardUrl, loadLlmConfig, loadGuardUrl, testLlmConnection,
  PROVIDER_PRESETS, DEFAULT_GUARD_URL, loadLlmKeys, addLlmKey, updateLlmKey, removeLlmKey, setActiveLlmKey, loadActiveKeyId,
  parseCurlConfig, loadTorConfig, saveTorConfig,
  loadPdfRedactorUrl, savePdfRedactorUrl, DEFAULT_PDF_REDACTOR_URL,
} from "./src/llm-service.js";
import * as pdfLibrary from "./src/pdf-library.js";
import * as featureStore from "./src/feature-store.js";
import * as corrections from "./src/corrections.js";
import * as trainingQueue from "./src/training-queue.js";
import {
  MANUAL_REGION_LABEL,
  normalizeManualBoxLabel,
  manualBoxLabelFor,
  manualBoxLabelCounts,
  ensureManualBoxLabels,
  relabelManualBoxes,
  removeManualBoxesByLabel,
} from "./src/manual-boxes.js";
import {
  checkOnDeviceAvailability,
  runLocalVisualBlur,
  prepareProtectedInput,
  executeHybridAI,
} from "./src/ai-engine.js";

const $ = (id) => document.getElementById(id);

const TEMPLATES = {
  lab_report: {
    title: "Lipid & Metabolic Lab Panel",
    draft: "Explain this lab report in plain language:\nPatient: Karim Benali\nMRN: MRN-482910 | DOB: 1984-07-19 | Callback: +1 (415) 555-0192\n- LDL Cholesterol: 148 mg/dL (High, target < 100)\n- HDL Cholesterol: 44 mg/dL\n- HbA1c: 5.9% (borderline)\n- eGFR: 92 mL/min/1.73m²",
  },
  prescription: {
    title: "Prescription & Dosage Check",
    draft: "Summarize dosing instructions and questions for my pharmacist:\nPatient: Elena Vance | Rx #RX-904122 | Policy ID: POL-7731902\nMedication: Amoxicillin 500mg — Take 1 capsule every 8 hours for 7 days with food.\nPharmacy: care@oakpharmacy.example.com",
  },
  discharge: {
    title: "Urgent Care Discharge Summary",
    draft: "Create a recovery checklist from this discharge note:\nPatient: Maya Lin | DOB: 03/14/1991 | MRN-881204\nAssessment: Acute uncomplicated ankle sprain (Grade II), negative X-ray.\nInstructions: RICE protocol for 48 hours; Ibuprofen 400mg q6h PRN with food (max 1200mg/day); follow up with Dr. Patel in 5 days.",
  },
  id_doc: {
    title: "ID / Insurance Card Check",
    draft: "Verify what non-sensitive details remain after blurring my photo/ID:\nMember Name: Karim Benali | Policy ID: POL-9048123 | DOB: 1984-07-19",
  },
};

const STORAGE_KEY = "pb-notes";
const WELCOME_TEXT = "Attach a photo, paste text, or upload a PDF below. PDFs are redacted by PdfRedactor and saved to your local library. SAM 3 blurs faces, barcodes, wristbands, and labels locally before your own LLM API processes your message.";
const newId = () => crypto.randomUUID();

let llm = null;
let policy = { ...DEFAULT_POLICY };
let guardUrl = DEFAULT_GUARD_URL;
let pdfRedactorUrl = DEFAULT_PDF_REDACTOR_URL;
let guardOnline = false;
let guardInfo = null;
let nanoInfo = { supported: false, api: "none", status: "checking" };
let notes = loadNotesFromStorage();
let cur = null;
let searchOrder = null;
let lastBlurredPreview = null;
// (Firestore cloud sync removed: chats are local-first, encrypted at rest.)

function buildTranscript(messages = []) {
  return messages
    .map((m) => `${m.role === "user" ? "User" : "AnonGPT"}: ${m.text || ""}`)
    .join("\n\n");
}

function loadNotesFromStorage() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(raw)
      ? raw.map((n) => {
          const messages = Array.isArray(n.messages)
            ? n.messages
            : n.body
              ? [{ id: newId(), role: "user", text: n.body, created: n.updated || Date.now() }]
              : [];
          return {
            id: n.id || newId(),
            title: n.title || "",
            body: n.body || buildTranscript(messages),
            encryptedBody: n.encryptedBody || null,
            messages,
            attachments: Array.isArray(n.attachments) ? n.attachments : [],
            updated: Number(n.updated || Date.now()),
          };
        })
      : [];
  } catch {
    return [];
  }
}

async function persistNotes() {
  const serializable = notes.map((n) => {
    const compactMsgs = (n.messages || []).map((m) => ({
      ...m,
      // Keep up to 2 lightweight blurred image thumbnails per message
      blurredImages: (m.blurredImages || []).slice(0, 2),
    }));
    return {
      ...n,
      messages: compactMsgs,
      attachments: (n.attachments || []).slice(0, 3),
    };
  });
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(serializable));
  } catch {
    const trimmed = serializable.map((n) => ({
      ...n,
      attachments: [],
      messages: (n.messages || []).map((m) => ({ ...m, blurredImages: [] })),
    }));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  }
}

const ANALYZE_CACHE = new Map();
const ANALYZE_CACHE_MAX = 8;

async function guardFetch(path, body) {
  if (!guardUrl) return null;
  const cacheKey = path === "/analyze" && typeof body?.text === "string" && body.text.length <= 20000
    ? body.text
    : null;
  if (cacheKey && ANALYZE_CACHE.has(cacheKey)) {
    const cached = ANALYZE_CACHE.get(cacheKey);
    ANALYZE_CACHE.delete(cacheKey);
    ANALYZE_CACHE.set(cacheKey, cached);
    return cached;
  }
  try {
    // SAM 3 inference on CPU can take minutes, especially the first load.
    const timeoutMs = path === "/segment" ? 900000 : path === "/transcribe" ? 180000 : 15000;
    const r = await fetch(guardUrl + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!r.ok) return null;
    const data = await r.json();
    if (cacheKey && data) {
      if (ANALYZE_CACHE.size >= ANALYZE_CACHE_MAX) {
        ANALYZE_CACHE.delete(ANALYZE_CACHE.keys().next().value);
      }
      ANALYZE_CACHE.set(cacheKey, data);
    }
    return data;
  } catch {
    return null;
  }
}

async function probeGuard() {
  if (!guardUrl) {
    ANALYZE_CACHE.clear();
    setGuardStatus("disabled", "warn");
    return;
  }
  try {
    const r = await fetch(guardUrl + "/health", { signal: AbortSignal.timeout(2500) });
    if (!r.ok) throw new Error("Guard error");
    guardInfo = await r.json();
    guardOnline = true;
    const visionMode = guardInfo.engine?.vision;
    const visionLabel = visionMode === "sam3-unavailable"
      ? "SAM 3 not installed"
      : visionMode || "active";
    setGuardStatus(visionLabel, "ok");
  } catch {
    guardOnline = false;
    ANALYZE_CACHE.clear();
    setGuardStatus("offline", "warn");
  }
}

// Cloud sync removed: every chat stays on this device (localStorage).

function getFilteredNotes() {
  const base = searchOrder ? searchOrder.filter(Boolean) : [...notes];
  if (!searchOrder) {
    base.sort((a, b) => b.updated - a.updated);
  }
  return base;
}

function renderList() {
  const container = $("list");
  container.innerHTML = "";
  const list = getFilteredNotes();

  if (!list.length) {
    const empty = document.createElement("div");
    empty.className = "mut";
    empty.style.padding = "12px 4px";
    empty.textContent = "No matching chats.";
    container.appendChild(empty);
    return;
  }

  for (const n of list) {
    const item = document.createElement("div");
    item.className = "note" + (n === cur ? " on" : "");
    item.dataset.noteId = n.id;
    item.setAttribute("role", "listitem");

    const top = document.createElement("div");
    top.className = "note-top";
    const title = document.createElement("b");
    title.textContent = n.title || "New chat";
    top.appendChild(title);

    const snippet = document.createElement("span");
    snippet.className = "note-snippet";
    const lastMsg = (n.messages || []).slice(-1)[0]?.text || n.body || "";
    snippet.textContent = lastMsg.slice(0, 70) || "Empty chat";

    item.append(top, snippet);
    item.onclick = () => selectNote(n);
    container.appendChild(item);
  }
}

function renderPendingAttachments() {
  const bar = $("attachments");
  bar.innerHTML = "";
  if (!cur?.attachments?.length) return;
  cur.attachments.forEach((att, idx) => {
    const chip = document.createElement("span");
    chip.className = "att-chip";
    chip.textContent = `${att.name} `;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.textContent = "×";
    rm.title = "Remove attachment";
    rm.onclick = () => {
      const removed = cur.attachments.splice(idx, 1)[0];
      if (removed?._corrKey) {
        trainingQueue.removePendingByKey(removed._corrKey).catch(() => {});
      }
      cur.updated = Date.now();
      persistNotes();
      renderPendingAttachments();
      refreshBlurStudio();
      updateMeta();
    };
    chip.appendChild(rm);
    bar.appendChild(chip);
  });
}

function getVisualPrompts() {
  const raw = $("visual-prompts")?.value || "";
  return raw.split(",").map((s) => s.trim()).filter(Boolean);
}

function manualBoxLabelOptions(selected = MANUAL_REGION_LABEL) {
  const labels = [MANUAL_REGION_LABEL, ...getVisualPrompts()];
  for (const att of cur?.attachments || []) {
    if (!Array.isArray(att?.manualBoxLabels)) continue;
    for (const label of att.manualBoxLabels) labels.push(normalizeManualBoxLabel(label));
  }
  labels.push(normalizeManualBoxLabel(selected));
  return [...new Set(labels.filter(Boolean))];
}

function populateManualBoxLabelOptions() {
  const select = $("manual-box-label");
  if (!select) return;
  const previous = select.value;
  const labels = manualBoxLabelOptions(previous || MANUAL_REGION_LABEL);
  const frag = document.createDocumentFragment();
  for (const label of labels) {
    const option = document.createElement("option");
    option.value = label;
    option.textContent = label;
    frag.appendChild(option);
  }
  select.replaceChildren(frag);
  select.value = labels.includes(previous) ? previous : labels[0];
}

// ---- Batch manual-region actions (ArchWeb inline row) --------------------
function applyBatchManualBoxLabel(att, fromLabel, toLabel, imageIndex) {
  const from = normalizeManualBoxLabel(fromLabel);
  const to = normalizeManualBoxLabel(toLabel);
  const changed = relabelManualBoxes(att, from, to);
  if (!changed) {
    setQueueMessage(`No regions labelled "${from}" to relabel.`);
    return 0;
  }
  cur.updated = Date.now();
  recordCorrection(att, imageIndex >= 0 ? imageIndex : null, "relabel-manual-batch", {
    from,
    to,
    count: changed,
  });
  persistNotes();
  refreshBlurStudio();
  return changed;
}

function applyBatchManualBoxRemove(att, label, imageIndex) {
  const target = normalizeManualBoxLabel(label);
  const count = manualBoxLabelCounts(att).get(target) || 0;
  if (!count) return 0;
  if (!confirm(`Remove ${count} region${count === 1 ? "" : "s"} labelled "${target}"?`)) return 0;
  const removed = removeManualBoxesByLabel(att, target);
  if (!removed.length) return 0;
  cur.updated = Date.now();
  recordCorrection(att, imageIndex >= 0 ? imageIndex : null, "remove-manual-batch", {
    label: target,
    count: removed.length,
    removed: removed.map((item) => item.box),
  });
  persistNotes();
  refreshBlurStudio();
  return removed.length;
}

function renderManualBoxBatchControls(chips, att, imageIndex) {
  const boxes = Array.isArray(att?.manualBoxes) ? att.manualBoxes : [];
  const counts = manualBoxLabelCounts(att);
  if (boxes.length < 2 || !counts.size) return;

  const row = document.createElement("span");
  row.className = "region-batch";

  const tag = document.createElement("span");
  tag.className = "region-batch-tag";
  tag.textContent = "Batch";

  const from = document.createElement("select");
  from.className = "pii-label-select";
  from.title = "Regions to act on";
  from.setAttribute("aria-label", "Batch region label");
  for (const [label, count] of counts) {
    const option = document.createElement("option");
    option.value = label;
    option.textContent = `${label} (${count})`;
    from.appendChild(option);
  }

  const to = document.createElement("select");
  to.className = "pii-label-select";
  to.title = "New label for every selected region";
  to.setAttribute("aria-label", "Batch target label");
  const syncTargets = () => {
    const previous = to.value;
    const labels = manualBoxLabelOptions(previous || from.value);
    const frag = document.createDocumentFragment();
    for (const label of labels) {
      const option = document.createElement("option");
      option.value = label;
      option.textContent = label;
      frag.appendChild(option);
    }
    to.replaceChildren(frag);
    to.value = labels.includes(previous) ? previous : labels[0];
  };
  syncTargets();
  from.addEventListener("change", syncTargets);

  const relabel = document.createElement("button");
  relabel.type = "button";
  relabel.className = "sm";
  relabel.textContent = "Relabel all";
  relabel.title = "Apply the replacement label to every region with the chosen label";
  relabel.addEventListener("click", () => {
    applyBatchManualBoxLabel(att, from.value, to.value, imageIndex);
  });

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "sm";
  remove.textContent = "Remove all";
  remove.title = "Remove every region with the chosen label";
  remove.addEventListener("click", () => {
    applyBatchManualBoxRemove(att, from.value, imageIndex);
  });

  row.append(tag, from, to, relabel, remove);
  chips.appendChild(row);
}

function getBlurSettings() {
  return {
    visualPrompts: getVisualPrompts(),
    blurMode: $("blur-mode")?.value || "blur",
    blurStrength: 45,
  };
}

// ---- Area-correction data collection (local-first; no model, no cloud) ----
function correctionSampleFromAtt(att, imageIndex, action, edit) {
  const settings = (typeof getBlurSettings === "function") ? getBlurSettings() : {};
  const manualBoxes = (Array.isArray(att?.manualBoxes) ? att.manualBoxes : []).map((nb, index) => ({
    normBox: Array.isArray(nb) ? nb.slice(0, 4).map(Number) : (nb?.normBox || null),
    label: manualBoxLabelFor(att, index),
    score: 1,
    source: "manual",
  }));
  return {
    action,
    source: att?._engine || "none",
    engine: att?._engine || "none",
    mode: settings.blurMode || null,
    blurStrength: settings.blurStrength ?? null,
    prompts: Array.isArray(att?._detectionPrompts) ? att._detectionPrompts.slice() : (Array.isArray(settings.visualPrompts) ? settings.visualPrompts.slice() : []),
    docId: cur?.id ?? null,
    docName: cur?.title ?? null,
    imageIndex,
    imageName: att?.name ?? null,
    mimeType: att?.mimeType ?? null,
    imageWidth: Number(att?._imageWidth) || 0,
    imageHeight: Number(att?._imageHeight) || 0,
    imageHash: att?._imageHash ?? null,
    privateNote: false,
    predicted: Array.isArray(att?._predicted) ? att._predicted : [],
    manualBoxes,
    rejectedIds: Array.isArray(att?._rejectedIds) ? att._rejectedIds.map(String) : [],
    edit: edit ?? null,
  };
}

// One queue write at a time: a burst of edits never loads several images into RAM.
let appQueueChain = Promise.resolve();
let trainingTrainer = null;

function setQueueMessage(text) {
  const el = $("queue-msg");
  if (el) el.textContent = text || "";
}

function renderQueueStats(stats) {
  const el = $("corrections-count");
  if (!el) return;
  if (!stats) {
    el.textContent = "queue: unavailable";
    return;
  }
  const bits = [`${stats.pending} pending`];
  if (stats.processing) bits.push(`${stats.processing} processing`);
  bits.push(`${stats.done} done`);
  if (stats.error) bits.push(`${stats.error} error`);
  el.textContent = `queue: ${bits.join(" · ")}`;
}

async function updateCorrectionsCount() {
  try {
    renderQueueStats(await trainingQueue.getStats());
  } catch {
    renderQueueStats(null);
  }
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma === -1 ? result : result.slice(comma + 1));
    };
    reader.onerror = () => reject(reader.error || new Error("Could not read image"));
    reader.readAsDataURL(blob);
  });
}

// One image per request. The Guard only advertises this when a trainer is wired.
function makeGuardTrainer(baseUrl) {
  return async ({ sample, imageBlob }) => {
    const imageBase64 = await blobToBase64(imageBlob);
    const r = await fetch(`${baseUrl}/train-one`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sampleId: sample.sampleId,
        imageBase64,
        mimeType: sample.image?.mimeType || null,
        width: sample.image?.width || 0,
        height: sample.image?.height || 0,
        groundTruth: sample.groundTruth || [],
        prediction: sample.prediction || [],
        rejected: sample.rejected || [],
        prompts: sample.settings?.prompts || [],
        source: sample.source || null,
      }),
      signal: AbortSignal.timeout(120000),
    });
    if (!r.ok) {
      let message = `train-one HTTP ${r.status}`;
      try {
        const body = await r.json();
        if (body?.error) message = body.error;
      } catch {
        // keep the HTTP message
      }
      throw new Error(message);
    }
    return r.json();
  };
}

function configureTrainer() {
  const caps = guardInfo?.capabilities || {};
  const training = caps.training || guardInfo?.training || guardInfo?.engine?.training;
  const available =
    guardOnline && training && !["none", "off", "disabled", "false", false].includes(training);
  trainingTrainer = available ? makeGuardTrainer(guardUrl) : null;
}

function correctionKeyForAtt(docId, imageIndex, att) {
  if (att?._corrKey) return att._corrKey;
  const imageHash = att?._imageHash || null;
  const imageName = att?.name || null;
  const key = `${docId ?? "note"}:${imageIndex ?? 0}:${imageHash || imageName || "image"}`;
  if (att) att._corrKey = key;
  return key;
}

async function fineTuneOnSend({ textPayload, imageKeys }) {
  try {
    await appQueueChain;
  } catch {
    // ignore
  }
  let trainedAny = false;
  if (textPayload && guardOnline) {
    const tRes = await sendTextCorrection(textPayload);
    if (tRes?.trained) trainedAny = true;
  }
  if (imageKeys?.length && trainingTrainer) {
    const vRes = await trainingQueue.processKeys(imageKeys, trainingTrainer, {
      withMask: false,
      onProgress: async (item) => {
        await updateCorrectionsCount();
        const step = item?.result?.step;
        const loss = item?.result?.loss;
        const details = step != null
          ? ` (step ${step}${loss != null ? `, loss ${loss}` : ""})`
          : "";
        setQueueMessage(`Fine-tuned visual model${details}.`);
      },
    });
    if (vRes?.processed > 0) trainedAny = true;
    if (vRes?.stopped === "trainer-error") {
      const last = vRes.results?.[vRes.results.length - 1];
      if (last?.error) setQueueMessage(`Fine-tune error: ${last.error}`);
    }
    await updateCorrectionsCount();
  }
  if (trainedAny) {
    probeGuard().catch(() => {});
  }
  refreshTrainStatus().catch(() => {});
}

function recordCorrection(att, imageIndex, action, edit) {
  if (!att) return Promise.resolve(null);

  // Snapshot the record synchronously so later edits cannot rewrite this event.
  let record;
  try {
    record = corrections.buildCorrectionRecord(correctionSampleFromAtt(att, imageIndex, action, edit));
  } catch {
    return Promise.resolve(null);
  }

  const imageBase64 = att.base64;
  const mimeType = att.mimeType;
  const imageHash = att._imageHash || null;
  const imageName = att.name || null;
  const key = correctionKeyForAtt(record.docId, record.imageIndex, att);

  const run = async () => {
    if (record.privateNote && !trainingQueue.isIncludePrivate()) {
      return { queued: false, reason: "private" };
    }
    try {
      const hasCustom =
        (Array.isArray(record.manualBoxes) && record.manualBoxes.length > 0) ||
        (Array.isArray(record.rejectedIds) && record.rejectedIds.length > 0);

      if (!hasCustom) {
        // Reverted / removed the last custom edit: do not keep this image queued.
        await trainingQueue.removePendingByKey(key);
        return { queued: false, reason: "no-custom-edit" };
      }
      if (!imageBase64 || !mimeType?.startsWith("image/")) {
        return { queued: false, reason: "no-image" };
      }

      const { blob, bytes } = trainingQueue.base64ToBlob(imageBase64, mimeType);
      const result = await trainingQueue.enqueueEdit({
        key,
        image: {
          blob,
          bytes,
          mimeType,
          width: record.imageWidth,
          height: record.imageHeight,
          sha256: imageHash,
        },
        record,
        action,
        edit: edit ?? null,
        source: {
          engine: record.engine || "none",
          model: record.engine === "sam3" ? "sam3" : record.engine || "none",
          version: guardInfo?.version || null,
          scoreThreshold: null,
          prompts: record.prompts || [],
        },
        provenance: {
          docId: record.docId ?? null,
          docName: record.docName ?? null,
          imageIndex: record.imageIndex ?? null,
          imageName: record.imageName ?? null,
          privateNote: Boolean(record.privateNote),
        },
      });
      if (result?.queued) {
        setQueueMessage(
          result.updated
            ? `Updated queued image ${imageName || ""} (will fine-tune on send)`.trim()
            : `Queued ${imageName || "custom-edited image"} (will fine-tune on send)`
        );
      }
      return result;
    } catch (err) {
      setQueueMessage(`Queue error: ${err?.message || err}`);
      return null;
    }
  };

  const next = appQueueChain.then(run, run);
  appQueueChain = next.catch(() => {});
  return next;
}

function toggleRejectRegion(att, regionId, imageIndex) {
  if (!att) return;
  att._rejectedIds = att._rejectedIds || [];
  const rid = String(regionId);
  const region = (att._predicted || []).find((r) => String(r.id) === rid) || null;
  if (att._rejectedIds.includes(rid)) {
    att._rejectedIds = att._rejectedIds.filter((x) => x !== rid);
    recordCorrection(att, imageIndex, "unreject", { regionId: rid, region });
  } else {
    att._rejectedIds.push(rid);
    recordCorrection(att, imageIndex, "reject", { regionId: rid, region });
  }
  cur.updated = Date.now();
  persistNotes();
  refreshBlurStudio();
}

function setManualBoxLabel(att, manualIndex, label, imageIndex) {
  if (!att || !Array.isArray(att.manualBoxes)) return;
  if (manualIndex < 0 || manualIndex >= att.manualBoxes.length) return;
  ensureManualBoxLabels(att);
  att.manualBoxLabels[manualIndex] = normalizeManualBoxLabel(label);
  cur.updated = Date.now();
  recordCorrection(att, imageIndex >= 0 ? imageIndex : null, "relabel-manual", {
    manualIndex,
    label: att.manualBoxLabels[manualIndex],
  });
  persistNotes();
  refreshBlurStudio();
}

function removeManualBox(att, manualIndex, imageIndex) {
  if (!att || !Array.isArray(att.manualBoxes)) return;
  if (manualIndex < 0 || manualIndex >= att.manualBoxes.length) return;
  const removed = att.manualBoxes[manualIndex];
  const removedLabel = manualBoxLabelFor(att, manualIndex);
  att.manualBoxes.splice(manualIndex, 1);
  if (Array.isArray(att.manualBoxLabels)) att.manualBoxLabels.splice(manualIndex, 1);
  cur.updated = Date.now();
  recordCorrection(att, imageIndex >= 0 ? imageIndex : null, "remove-manual", { manualIndex, removed, label: removedLabel });
  persistNotes();
  refreshBlurStudio();
}

function revertImage(att, imageIndex) {
  if (!att) return;
  const before = {
    manualBoxes: Array.isArray(att.manualBoxes) ? att.manualBoxes.slice() : [],
    manualBoxLabels: Array.isArray(att.manualBoxLabels) ? att.manualBoxLabels.slice() : [],
    rejectedIds: Array.isArray(att._rejectedIds) ? att._rejectedIds.slice() : [],
  };
  att.manualBoxes = [];
  att.manualBoxLabels = [];
  att._rejectedIds = [];
  cur.updated = Date.now();
  recordCorrection(att, imageIndex >= 0 ? imageIndex : null, "revert", { before });
  persistNotes();
  refreshBlurStudio();
}

async function saveCorrectionSnapshot() {
  const images = (cur?.attachments || []).filter((a) => a?.base64 && a?.mimeType?.startsWith("image/"));
  if (!images.length) {
    setQueueMessage("Attach an image first.");
    return;
  }
  let queued = 0;
  let updated = 0;
  for (const att of images) {
    const imageIndex = (cur.attachments || []).indexOf(att);
    const result = await recordCorrection(att, imageIndex >= 0 ? imageIndex : 0, "snapshot", null);
    if (result?.queued) {
      queued += 1;
      if (result.updated) updated += 1;
    }
  }
  await updateCorrectionsCount();
  setQueueMessage(
    queued
      ? `${queued} custom-edited image(s) in the FIFO${updated ? ` (${updated} updated)` : ""}.`
      : "No custom edits yet — draw a box or mark a false positive first."
  );
}

function attachManualBoxDrawer(drawWrap, att) {
  let startPt = null;
  let draftRect = null;
  const img = drawWrap.querySelector("img");
  const overlay = drawWrap.querySelector(".draw-overlay");

  // The preview image is letterboxed with object-fit: contain, so the
  // overlay must cover the rendered image content, not the whole pane.
  const syncOverlay = () => {
    if (!img || !overlay || !img.naturalWidth || !img.naturalHeight) return;
    const wr = drawWrap.getBoundingClientRect();
    const ir = img.getBoundingClientRect();
    const scale = Math.min(ir.width / img.naturalWidth, ir.height / img.naturalHeight);
    const w = img.naturalWidth * scale;
    const h = img.naturalHeight * scale;
    const left = ir.left - wr.left + (ir.width - w) / 2;
    const top = ir.top - wr.top + (ir.height - h) / 2;
    overlay.style.left = `${left}px`;
    overlay.style.top = `${top}px`;
    overlay.style.right = "auto";
    overlay.style.bottom = "auto";
    overlay.style.width = `${w}px`;
    overlay.style.height = `${h}px`;
  };

  syncOverlay();
  requestAnimationFrame(syncOverlay);
  if (img && !img.complete) img.addEventListener("load", syncOverlay, { once: true });
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(syncOverlay);
    ro.observe(drawWrap);
    ro.observe(img);
  } else {
    globalThis.addEventListener("resize", syncOverlay);
  }

  const toNorm = (evt) => {
    const r = overlay.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (evt.clientX - r.left) / Math.max(r.width, 1)));
    const y = Math.max(0, Math.min(1, (evt.clientY - r.top) / Math.max(r.height, 1)));
    return [x, y];
  };

  drawWrap.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    startPt = toNorm(e);
    drawWrap.setPointerCapture(e.pointerId);
    draftRect = document.createElement("div");
    draftRect.className = "draw-rect";
    overlay.appendChild(draftRect);
  });

  drawWrap.addEventListener("pointermove", (e) => {
    if (!startPt || !draftRect) return;
    const [cx, cy] = toNorm(e);
    draftRect.style.left = `${Math.min(startPt[0], cx) * 100}%`;
    draftRect.style.top = `${Math.min(startPt[1], cy) * 100}%`;
    draftRect.style.width = `${Math.abs(cx - startPt[0]) * 100}%`;
    draftRect.style.height = `${Math.abs(cy - startPt[1]) * 100}%`;
  });

  drawWrap.addEventListener("pointerup", (e) => {
    if (!startPt) return;
    const endPt = toNorm(e);
    if (draftRect) draftRect.remove();
    draftRect = null;
    const [x1, x2] = [Math.min(startPt[0], endPt[0]), Math.max(startPt[0], endPt[0])];
    const [y1, y2] = [Math.min(startPt[1], endPt[1]), Math.max(startPt[1], endPt[1])];
    startPt = null;
    if (x2 - x1 > 0.015 && y2 - y1 > 0.015) {
      const normBox = [Number(x1.toFixed(4)), Number(y1.toFixed(4)), Number(x2.toFixed(4)), Number(y2.toFixed(4))];
      const label = normalizeManualBoxLabel($("manual-box-label")?.value);
      att.manualBoxes = att.manualBoxes || [];
      ensureManualBoxLabels(att);
      att.manualBoxes.push(normBox);
      att.manualBoxLabels.push(label);
      cur.updated = Date.now();
      persistNotes();
      const imageIndex = (cur.attachments || []).indexOf(att);
      recordCorrection(att, imageIndex >= 0 ? imageIndex : null, "add", { normBox, label, action: "add" });
      refreshBlurStudio();
    }
  });
}

async function refreshBlurStudio() {
  populateManualBoxLabelOptions();
  const bar = $("pending-blur-bar");
  const view = $("studio-view");
  const statusEl = $("studio-status");
  const clearBtn = $("clear-boxes");
  const dlBtn = $("download-blurred");

  view.innerHTML = "";
  lastBlurredPreview = null;
  dlBtn.hidden = true;

  const images = (cur?.attachments || []).filter((a) => a?.base64 && a?.mimeType?.startsWith("image/"));
  const hasManual = images.some((a) => Array.isArray(a.manualBoxes) && a.manualBoxes.length > 0);
  clearBtn.hidden = !hasManual;

  if (!images.length) {
    bar.hidden = true;
    return;
  }

  bar.hidden = false;
  const { visualPrompts, blurMode, blurStrength } = getBlurSettings();

  if (!guardOnline) {
    statusEl.textContent = "Local guard offline";
    for (const att of images) {
      const pane = document.createElement("div");
      pane.className = "studio-pane";
      const hdr = document.createElement("div");
      hdr.className = "studio-pane-hdr";
      hdr.textContent = `${att.name} (Guard offline)`;
      const img = document.createElement("img");
      img.alt = att.name;
      img.src = `data:${att.mimeType};base64,${att.base64}`;
      pane.append(hdr, img);
      view.appendChild(pane);
    }
    return;
  }

  statusEl.textContent = `Blurring locally (${blurMode})…`;
  const res = await runLocalVisualBlur({
    attachments: images,
    guardClient: guardFetch,
    visualPrompts,
    blurMode,
    blurStrength,
  });

  if (!res.used || !res.previews.length) {
    statusEl.textContent = "Local Guard did not return a preview.";
    return;
  }

  lastBlurredPreview = res.previews[0];
  dlBtn.hidden = false;
  const blurred = Number(res.maskedCount) || 0;
  if (String(res.engine || "").includes("sam3-unavailable")) {
    statusEl.textContent = blurred
      ? `SAM 3 model not installed — only ${blurred} manual region${blurred === 1 ? "" : "s"} blurred.`
      : "SAM 3 model not installed — install it from Vault → Anon features.";
  } else {
    statusEl.textContent = `${blurred} region${blurred === 1 ? "" : "s"} blurred`;
  }

  // Precompute image hashes for correction capture (link key only; image bytes are not stored).
  for (const att of images) {
    if (!att._imageHash) {
      att._imageHash = await corrections.imageSha256(att.base64);
    }
  }

  res.previews.forEach((item, idx) => {
    const sourceAtt = images[idx];
    // Capture model output BEFORE user corrections, for the local correction dataset.
    if (sourceAtt) {
      const { predicted } = corrections.splitPredictedVsManual(item.regions || []);
      const imageWidth = Number(item.width) || 0;
      const imageHeight = Number(item.height) || 0;
      sourceAtt._predicted = predicted.map((r, i) => ({
        ...r,
        id: r.id != null ? String(r.id) : String(i + 1),
        source: "predicted",
      }));
      sourceAtt._rejectedIds = Array.isArray(sourceAtt._rejectedIds) ? sourceAtt._rejectedIds.map(String) : [];
      // Drop rejected ids that no longer exist after re-detection.
      const validIds = new Set(sourceAtt._predicted.map((r) => String(r.id)));
      sourceAtt._rejectedIds = sourceAtt._rejectedIds.filter((id) => validIds.has(String(id)));
      sourceAtt._engine = item.engine || res.engine || "none";
      sourceAtt._imageWidth = imageWidth;
      sourceAtt._imageHeight = imageHeight;
      sourceAtt._detectionPrompts = Array.isArray(item.prompts) ? item.prompts.slice() : [];
    }
    const pair = document.createElement("div");
    pair.className = "studio-pair";

    const left = document.createElement("div");
    left.className = "studio-pane";
    const lHdr = document.createElement("div");
    lHdr.className = "studio-pane-hdr";
    lHdr.innerHTML = `<strong>${item.name} — Drag to blur extra</strong>`;

    const drawWrap = document.createElement("div");
    drawWrap.className = "draw-wrap";
    const srcImg = document.createElement("img");
    srcImg.draggable = false;
    srcImg.alt = `${item.name} overlay`;
    srcImg.src = `data:image/png;base64,${item.annotatedBase64}`;
    const overlay = document.createElement("div");
    overlay.className = "draw-overlay";
    drawWrap.append(srcImg, overlay);
    if (sourceAtt) attachManualBoxDrawer(drawWrap, sourceAtt);
    left.append(lHdr, drawWrap);

    const right = document.createElement("div");
    right.className = "studio-pane";
    const rHdr = document.createElement("div");
    rHdr.className = "studio-pane-hdr";
    rHdr.innerHTML = `<strong>Locally Blurred (Sent to Cloud)</strong>`;
    const blurredImg = document.createElement("img");
    blurredImg.alt = `${item.name} blurred`;
    blurredImg.src = `data:${item.redactedMimeType};base64,${item.redactedBase64}`;
    right.append(rHdr, blurredImg);

    pair.append(left, right);
    view.appendChild(pair);

    const imageIndex = sourceAtt ? (cur.attachments || []).indexOf(sourceAtt) : idx;
    const isManualRegion = (r) => r && (r.label === "manual region" || r.source === "manual");
    const predictedList = (Array.isArray(sourceAtt?._predicted) && sourceAtt._predicted.length)
      ? sourceAtt._predicted
      : (item.regions || []).filter((r) => !isManualRegion(r));
    const manualList = Array.isArray(sourceAtt?.manualBoxes) ? sourceAtt.manualBoxes : [];
    const hasManual = manualList.length > 0;
    const hasRejected = Array.isArray(sourceAtt?._rejectedIds) && sourceAtt._rejectedIds.length > 0;
    if (predictedList.length || hasManual || hasRejected || (item.regions || []).length) {
      const chips = document.createElement("div");
      chips.className = "region-chips";
      // model-detected areas: click to mark NOT sensitive (false positive)
      for (const reg of predictedList) {
        const c = document.createElement("span");
        c.className = "region-chip region-chip-action";
        c.textContent = `${reg.label} (${Math.round((reg.score || 0) * 100)}%)`;
        const rid = String(reg.id);
        const rejected = (sourceAtt?._rejectedIds || []).includes(rid);
        c.classList.toggle("rejected", rejected);
        c.title = rejected ? "Marked not-sensitive — click to keep" : "Click to mark NOT sensitive (false positive)";
        if (sourceAtt) c.addEventListener("click", () => toggleRejectRegion(sourceAtt, rid, imageIndex >= 0 ? imageIndex : null));
        chips.appendChild(c);
      }
      // manual boxes: relabel the region or remove just that box
      manualList.forEach((_nb, mIdx) => {
        const c = document.createElement("span");
        c.className = "region-chip region-chip-action";
        const label = manualBoxLabelFor(sourceAtt, mIdx);
        const labelSelect = document.createElement("select");
        labelSelect.className = "pii-label-select";
        labelSelect.title = "Label this manual blur region";
        labelSelect.setAttribute("aria-label", "Manual region label");
        for (const optionLabel of manualBoxLabelOptions(label)) {
          const option = document.createElement("option");
          option.value = optionLabel;
          option.textContent = optionLabel;
          labelSelect.appendChild(option);
        }
        labelSelect.value = label;
        labelSelect.addEventListener("click", (ev) => ev.stopPropagation());
        labelSelect.addEventListener("change", () => {
          setManualBoxLabel(sourceAtt, mIdx, labelSelect.value, imageIndex >= 0 ? imageIndex : null);
        });
        const rm = document.createElement("span");
        rm.className = "chip-remove";
        rm.textContent = "×";
        rm.title = "Remove this manual box";
        rm.addEventListener("click", (ev) => { ev.stopPropagation(); removeManualBox(sourceAtt, mIdx, imageIndex >= 0 ? imageIndex : null); });
        c.append(labelSelect, rm);
        chips.appendChild(c);
      });
      if (sourceAtt) renderManualBoxBatchControls(chips, sourceAtt, imageIndex >= 0 ? imageIndex : null);
      if (sourceAtt && (hasManual || hasRejected)) {
        const revert = document.createElement("button");
        revert.className = "sm chip-revert";
        revert.type = "button";
        revert.textContent = "Revert";
        revert.title = "Remove manual boxes and false-positive marks, back to model output";
        revert.addEventListener("click", () => revertImage(sourceAtt, imageIndex >= 0 ? imageIndex : null));
        chips.appendChild(revert);
      }
      view.appendChild(chips);
    }
  });
}

function updateMeta() {
  if (!cur) return;
  const draft = $("chat-input")?.value || "";
  const decision = routeFor(
    { ...cur, body: `${cur.body || ""}\n${draft}` },
    policy
  );
  const route = $("route");
  if (route) route.textContent = decision.why;
}

const HTML_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => HTML_ESCAPES[ch]);
}

function inlineMarkdown(text) {
  const codes = [];
  let out = text.replace(/`([^`]+)`/g, (_, code) => {
    codes.push(`<code>${code}</code>`);
    return `\uE001${codes.length - 1}\uE001`;
  });
  out = out
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/__([^_]+)__/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
    .replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return out.replace(/\uE001(\d+)\uE001/g, (_, i) => codes[Number(i)]);
}

function renderMarkdown(text) {
  const source = escapeHtml(text).replace(/\r\n/g, "\n");
  const codeBlocks = [];
  const body = source.replace(/```[^\n]*\n?([\s\S]*?)```/g, (_, code) => {
    codeBlocks.push(`<pre><code>${code.replace(/\n$/, "")}</code></pre>`);
    return `\n\uE000CODE${codeBlocks.length - 1}\uE000\n`;
  });

  const out = [];
  let paragraph = [];
  let list = null;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    out.push(`<p>${paragraph.map(inlineMarkdown).join("<br>")}</p>`);
    paragraph = [];
  };
  const closeList = () => {
    if (!list) return;
    out.push(`</${list}>`);
    list = null;
  };

  for (const rawLine of body.split("\n")) {
    const line = rawLine.trimEnd();
    const code = line.match(/^\uE000CODE(\d+)\uE000$/);
    if (code) {
      flushParagraph();
      closeList();
      out.push(codeBlocks[Number(code[1])] || "");
      continue;
    }
    if (!line.trim()) {
      flushParagraph();
      closeList();
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      closeList();
      const level = Math.min(Math.max(heading[1].length + 2, 3), 6);
      out.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
      continue;
    }
    const bullet = line.match(/^\s*[-*+]\s+(.+)$/);
    if (bullet) {
      flushParagraph();
      if (list !== "ul") {
        closeList();
        out.push("<ul>");
        list = "ul";
      }
      out.push(`<li>${inlineMarkdown(bullet[1])}</li>`);
      continue;
    }
    const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (ordered) {
      flushParagraph();
      if (list !== "ol") {
        closeList();
        out.push("<ol>");
        list = "ol";
      }
      out.push(`<li>${inlineMarkdown(ordered[1])}</li>`);
      continue;
    }
    const quote = line.match(/^&gt;\s?(.*)$/);
    if (quote) {
      flushParagraph();
      closeList();
      out.push(`<blockquote>${inlineMarkdown(quote[1])}</blockquote>`);
      continue;
    }
    closeList();
    paragraph.push(line);
  }

  flushParagraph();
  closeList();
  return out.join("");
}

// Memoize finished-message markdown so re-rendering a long thread (every send)
// does not re-parse every earlier message. Bounded LRU; streaming output keeps
// using renderMarkdown directly since its text changes on every frame.
const MARKDOWN_CACHE_MAX = 150;
const markdownCache = new Map();

function renderMarkdownMemo(text) {
  const key = String(text ?? "");
  const hit = markdownCache.get(key);
  if (hit !== undefined) {
    markdownCache.delete(key);
    markdownCache.set(key, hit);
    return hit;
  }
  const html = renderMarkdown(key);
  if (markdownCache.size >= MARKDOWN_CACHE_MAX) {
    markdownCache.delete(markdownCache.keys().next().value);
  }
  markdownCache.set(key, html);
  return html;
}

function renderChatThread() {
  const thread = $("chat-thread");
  thread.innerHTML = "";
  if (!cur) return;

  const messages = cur.messages || [];
  if (!messages.length) {
    const empty = document.createElement("div");
    empty.className = "chat-empty";
    const icon = document.createElement("div");
    icon.className = "empty-icon";
    icon.innerHTML = '<svg width="30" height="27" viewBox="0 0 14 13" fill="currentColor" aria-hidden="true"><path d="M1 0H4v1h1v1h1v2H5v1H1V4H0V3h1V2H0V1h1M8 2h1V1h1V0h3v1h1v1h-1v1h1v1h-1v1H9V4H8M5 7v1h1v4H5v1H4v-1H3v1H2v-1H1V9h1V8h1V7M8 8h1V7h2v1h1v1h1v3h-1v1h-1v-1h-1v1H9v-1H8"/><path fill="#2E97C3" d="M1 1h3v1h1v2H1V3h1V2H1m9-1h3v1h-1v1h1v1H9V2h1M3 8h2v4H4v-1H3v1H2V9h1M9 8h2v1h1v3h-1v-1h-1v1H9"/></svg>';
    const h2 = document.createElement("h2");
    h2.textContent = "How can AnonGPT help?";
    const p = document.createElement("p");
    p.textContent = "Ask about a document, paste text, attach a photo, or upload a PDF. PDFs are redacted and saved to your local library; sensitive visual and text fields are protected before any cloud AI request.";
    const chips = document.createElement("div");
    chips.className = "quick-chips";
    for (const [key, label] of [
      ["lab_report", "Explain a lab report"],
      ["prescription", "Summarize a prescription"],
      ["id_doc", "Check an ID blur"],
      ["discharge", "Discharge checklist"],
    ]) {
      const btn = document.createElement("button");
      btn.className = "chip-btn";
      btn.textContent = label;
      btn.onclick = () => loadTemplateIntoChat(key);
      chips.appendChild(btn);
    }
    empty.append(icon, h2, p, chips);
    thread.appendChild(empty);
    return;
  }

  for (const m of messages) {
    const row = document.createElement("div");
    row.className = `msg ${m.role}`;
    if (m.id) row.dataset.msgId = m.id;

    const role = document.createElement("span");
    role.className = "msg-role";
    role.textContent = m.role === "user" ? "You" : "AnonGPT AI";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    if (m.role === "assistant") {
      bubble.classList.add("rendered");
      bubble.innerHTML = m.pending ? renderMarkdown(m.text || "") : renderMarkdownMemo(m.text || "");
      if (m.pending) {
        const loading = document.createElement("img");
        loading.className = "loading-gif";
        loading.src = "./assets/konata-thinking.gif";
        loading.alt = "Thinking";
        loading.decoding = "async";
        bubble.appendChild(loading);
      }
    } else {
      bubble.textContent = m.text || "";
    }

    if (m.blurredImages?.length) {
      const imgsWrap = document.createElement("div");
      imgsWrap.className = "msg-imgs";
      for (const bi of m.blurredImages) {
        const card = document.createElement("div");
        card.className = "msg-img-card";
        const cap = document.createElement("div");
        cap.className = "mut";
        cap.style.fontSize = "11px";
        cap.textContent = `${bi.name} · ${bi.maskedCount || 0} blurred`;
        const img = document.createElement("img");
        img.alt = `${bi.name} blurred`;
        img.loading = "lazy";
        img.decoding = "async";
        img.src = `data:${bi.mimeType || "image/png"};base64,${bi.base64}`;
        card.append(cap, img);
        imgsWrap.appendChild(card);
      }
      bubble.appendChild(imgsWrap);
    }

    row.append(role, bubble);

    if (m.role === "assistant" && !m.pending && (m.meta || m.text)) {
      const metaRow = document.createElement("div");
      metaRow.className = "msg-meta";
      const addBadge = (cls, text) => {
        const b = document.createElement("span");
        b.className = `badge ${cls}`;
        b.textContent = text;
        metaRow.appendChild(b);
      };
      if (m.meta) {
        if (m.meta.visualMaskedCount > 0) {
          const n = m.meta.visualMaskedCount;
          addBadge("s", `${n} visual region${n === 1 ? "" : "s"} blurred`);
        }
      }
      if (m.text) {
        const copyBtn = document.createElement("button");
        copyBtn.className = "sm ghost";
        copyBtn.textContent = "Copy";
        copyBtn.onclick = () => navigator.clipboard.writeText(m.text).catch(() => {});
        metaRow.appendChild(copyBtn);
      }
      row.appendChild(metaRow);
    }

    thread.appendChild(row);
  }

  thread.scrollTop = thread.scrollHeight;
}

async function selectNote(note) {
  cur = note;
  chatPiiManual = false;
  chatPiiLastAction = null;
  resetChatPiiHistory();
  $("title").value = note.title || "";
  $("chat-input").disabled = false;
  $("run").disabled = false;
  $("chat-input").placeholder = "Message AnonGPT…";
  $("hint").innerHTML = "";
  renderPendingAttachments();
  refreshBlurStudio();
  renderChatThread();
  updateMeta();
  renderList();
  scheduleSensitivityScan();
  closeSidebar();
}

function addNote(fields = {}) {
  const messages = Array.isArray(fields.messages)
    ? fields.messages
    : fields.body
      ? [{ id: newId(), role: "user", text: fields.body, created: Date.now() }]
      : [];
  const n = {
    id: newId(),
    title: fields.title || "",
    body: fields.body || buildTranscript(messages),
    messages,
    attachments: [],
    updated: Date.now(),
  };
  notes.unshift(n);
  persistNotes();
  return n;
}

function loadTemplateIntoChat(key) {
  const tpl = TEMPLATES[key];
  if (!tpl) return;
  const chat = addNote({ title: tpl.title, messages: [] });
  selectNote(chat);
  $("chat-input").value = tpl.draft;
  $("chat-input").focus();
  scheduleSensitivityScan();
  updateMeta();
}

let scanTimer = null;
let scanSeq = 0;
let chatPiiDraft = "";
let chatPiiFindings = [];
let chatPiiPredicted = [];
let chatPiiPredictedDraft = "";
let chatPiiManual = false;
let chatPiiLastAction = null;
let textTrainChain = Promise.resolve();

// Highlight edit history. Snapshots reuse the same span/label/value objects the
// editor already renders, so no new copies of the draft are kept in memory.
const TEXT_UNDO_MAX = 40;
let chatPiiUndoStack = [];
let chatPiiRedoStack = [];

function chatPiiSnapshot() {
  return chatPiiFindings.map((finding) => ({ ...finding }));
}

function updateChatPiiHistoryButtons() {
  const undo = $("undo-pii");
  const redo = $("redo-pii");
  if (undo) {
    const next = chatPiiUndoStack[chatPiiUndoStack.length - 1];
    undo.disabled = !next;
    undo.title = next ? `Undo ${next.action} (Ctrl+Z)` : "Nothing to undo";
  }
  if (redo) {
    const next = chatPiiRedoStack[chatPiiRedoStack.length - 1];
    redo.disabled = !next;
    redo.title = next ? `Redo ${next.action} (Ctrl+Shift+Z)` : "Nothing to redo";
  }
}

function resetChatPiiHistory() {
  chatPiiUndoStack = [];
  chatPiiRedoStack = [];
  updateChatPiiHistoryButtons();
}

function undoChatPiiEdit() {
  const entry = chatPiiUndoStack.pop();
  if (!entry) return;
  chatPiiRedoStack.push({ findings: chatPiiSnapshot(), action: entry.action });
  commitChatPiiFindings(entry.findings, entry.action, { record: false });
}

function redoChatPiiEdit() {
  const entry = chatPiiRedoStack.pop();
  if (!entry) return;
  chatPiiUndoStack.push({ findings: chatPiiSnapshot(), action: entry.action });
  commitChatPiiFindings(entry.findings, entry.action, { record: false });
}

function hasTextPiiEdits(predicted = [], corrected = []) {
  if (predicted.length !== corrected.length) return true;
  const norm = (list) =>
    list
      .map((f) => `${Number(f.start)}:${Number(f.end)}:${String(f.label || "").toUpperCase()}`)
      .sort();
  const a = norm(predicted);
  const b = norm(corrected);
  return a.some((val, i) => val !== b[i]);
}

function sendTextCorrection(payload) {
  if (!guardOnline || !payload?.text?.trim()) return Promise.resolve(null);
  ANALYZE_CACHE.clear();
  const run = async () => {
    const res = await guardFetch("/train-text", payload);
    if (res?.trained) {
      setQueueMessage(`Fine-tuned text model (step ${res.step}, loss ${res.loss}).`);
    }
    return res;
  };
  const next = textTrainChain.then(run, run);
  textTrainChain = next.catch(() => {});
  return next;
}

async function fetchTrainStatus() {
  if (!guardUrl || !guardOnline) return null;
  try {
    const r = await fetch(`${guardUrl}/train/status`, { signal: AbortSignal.timeout(4000) });
    if (!r.ok) return null;
    return await r.json();
  } catch {
    return null;
  }
}

function formatTrainLoss(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(4) : "—";
}

function formatTrainStep(value) {
  const n = Number(value);
  return Number.isFinite(n) ? String(Math.max(0, Math.trunc(n))) : "0";
}

function setFinetuneMessage(text) {
  const el = $("ft-settings-msg");
  if (el) el.textContent = text || "";
}

function renderFinetuneHistory(status) {
  const body = $("ft-history-table")?.querySelector("tbody");
  if (!body) return;
  const rows = [];
  for (const [model, data] of [["Text", status?.text], ["Vision", status?.vision]]) {
    for (const entry of Array.isArray(data?.history) ? data.history : []) {
      rows.push({ model, ...entry });
    }
  }
  rows.sort((a, b) => (Number(b.ts) || 0) - (Number(a.ts) || 0));
  body.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "mut";
    td.textContent = "No fine-tuning steps yet.";
    tr.appendChild(td);
    body.appendChild(tr);
    return;
  }
  for (const row of rows.slice(0, 8)) {
    const tr = document.createElement("tr");
    const values = [
      formatTrainStep(row.step),
      row.model,
      row.action || "edit",
      row.summary || "—",
      row.ts ? new Date(Number(row.ts) * 1000).toLocaleString() : "—",
    ];
    for (const value of values) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

function renderFinetuneStatus(status) {
  const text = status?.text || {};
  const vision = status?.vision || {};
  const textStep = formatTrainStep(text.step);
  const visionStep = formatTrainStep(vision.step);
  const textLoss = formatTrainLoss(text.lastLoss);
  const visionLoss = formatTrainLoss(vision.lastLoss);

  if ($("ft-text-mode")) $("ft-text-mode").textContent = text.nerMode || text.modelVersion || (guardOnline ? "base" : "offline");
  if ($("ft-text-step")) $("ft-text-step").textContent = textStep;
  if ($("ft-text-loss")) $("ft-text-loss").textContent = textLoss;
  if ($("ft-vision-mode")) $("ft-vision-mode").textContent = vision.visionMode || vision.modelVersion || (guardOnline ? "base" : "offline");
  if ($("ft-vision-step")) $("ft-vision-step").textContent = visionStep;
  if ($("ft-vision-loss")) $("ft-vision-loss").textContent = visionLoss;

  const inline = $("ft-inline-status");
  if (inline) {
    inline.textContent = guardOnline
      ? `text step ${textStep}${text.lastLoss != null ? ` · loss ${textLoss}` : ""} · vision step ${visionStep}${vision.lastLoss != null ? ` · loss ${visionLoss}` : ""}`
      : "base (Guard offline)";
  }

  const canUndo = Boolean(text.canUndo || vision.canUndo);
  if ($("ft-undo-inline")) $("ft-undo-inline").hidden = !canUndo;
  if ($("ft-undo-text")) $("ft-undo-text").disabled = !text.canUndo;
  if ($("ft-undo-vision")) $("ft-undo-vision").disabled = !vision.canUndo;
  if ($("ft-reset-text")) $("ft-reset-text").disabled = !guardOnline;
  if ($("ft-reset-vision")) $("ft-reset-vision").disabled = !guardOnline;
  if (!status) setFinetuneMessage(guardOnline ? "Fine-tuning status unavailable." : "Local Guard is offline.");
  else setFinetuneMessage(`Text step ${textStep} · vision step ${visionStep}${canUndo ? " · undo available" : ""}.`);

  renderFinetuneHistory(status);
}

async function refreshTrainStatus() {
  const status = await fetchTrainStatus();
  renderFinetuneStatus(status);
  return status;
}

async function undoLastFineTune(target = "all") {
  if (!guardOnline) {
    setFinetuneMessage("Local Guard is offline.");
    setQueueMessage("Local Guard is offline; nothing to undo.");
    return null;
  }
  const res = await guardFetch("/train/undo", { target });
  if (!res?.ok) {
    setFinetuneMessage("Could not undo the last fine-tuning step.");
    setQueueMessage("Could not undo the last fine-tuning step.");
    return null;
  }
  const undone = [];
  if (res.text?.undone) undone.push(`text → step ${formatTrainStep(res.text.step)}`);
  if (res.vision?.undone) undone.push(`vision → step ${formatTrainStep(res.vision.step)}`);
  const message = undone.length
    ? `Undid last fine-tune (${undone.join(", ")}).`
    : "No fine-tuning step to undo.";
  setFinetuneMessage(message);
  setQueueMessage(message);
  ANALYZE_CACHE.clear();
  await refreshTrainStatus();
  return res;
}

async function resetFineTuning(target = "all", label = "local models") {
  if (!guardOnline) {
    setFinetuneMessage("Local Guard is offline.");
    return null;
  }
  if (!confirm(`Reset ${label}? This discards every learned correction and cannot be undone.`)) return null;
  const res = await guardFetch("/train/reset", { target });
  if (!res?.ok) {
    setFinetuneMessage("Could not reset the fine-tuned model.");
    return null;
  }
  ANALYZE_CACHE.clear();
  setFinetuneMessage(`Reset ${label}.`);
  setQueueMessage(`Reset ${label}.`);
  await refreshTrainStatus();
  return res;
}

// The highlight overlay is decorative (aria-hidden). Its state is updated
// synchronously, but the DOM paint is capped at one per frame while typing.
let highlightPaint = 0;
let pendingHighlightHtml = "";

function paintChatInputHighlights() {
  highlightPaint = 0;
  const overlay = $("chat-input-highlights");
  if (!overlay) return;
  overlay.innerHTML = pendingHighlightHtml;
  syncChatInputHighlightScroll();
  renderChatPiiEditor();
}

function renderChatInputHighlights(text, findings = []) {
  const overlay = $("chat-input-highlights");
  if (!overlay) return;

  const source = String(text || "");
  const marks = [];
  for (const finding of findings || []) {
    const start = Number(finding?.start);
    const end = Number(finding?.end);
    if (!Number.isInteger(start) || !Number.isInteger(end)) continue;
    if (start < 0 || end <= start || end > source.length) continue;
    marks.push({
      start,
      end,
      label: finding.label || "ENTITY",
      value: finding.value || "",
    });
  }

  marks.sort((a, b) => a.start - b.start || b.end - a.end);

  const renderedMarks = [];
  const chunks = [];
  let cursor = 0;
  for (const mark of marks) {
    if (mark.start < cursor) continue;
    chunks.push(escapeHtml(source.slice(cursor, mark.start)));
    const label = escapeHtml(mark.label);
    const value = escapeHtml(source.slice(mark.start, mark.end));
    chunks.push(`<mark class="pii-highlight" data-label="${label}">${value}</mark>`);
    cursor = mark.end;
    renderedMarks.push({
      start: mark.start,
      end: mark.end,
      label: mark.label,
      value: source.slice(mark.start, mark.end),
    });
  }
  chunks.push(escapeHtml(source.slice(cursor)));

  chatPiiDraft = source;
  chatPiiFindings = renderedMarks;

  pendingHighlightHtml = chunks.join("");
  if (!highlightPaint) highlightPaint = requestAnimationFrame(paintChatInputHighlights);
}

function normalizeChatPiiLabel(label) {
  const text = String(label ?? "").trim().toUpperCase();
  return text || "CUSTOM";
}

function chatPiiLabelOptions(selected = "CUSTOM") {
  const labels = [];
  const add = (value) => {
    const label = normalizeChatPiiLabel(value);
    if (!labels.includes(label)) labels.push(label);
  };
  const select = $("add-pii-label");
  if (select) {
    for (const option of select.options) add(option.value);
  }
  add("CUSTOM");
  add(selected);
  return labels;
}

function setChatPiiFindingLabel(index, label) {
  const current = chatPiiFindings.map((finding) => ({ ...finding }));
  const finding = current[index];
  if (!finding) return;
  const next = normalizeChatPiiLabel(label);
  if (normalizeChatPiiLabel(finding.label) === next) return;
  finding.label = next;
  commitChatPiiFindings(current, "relabel");
}

function renderChatPiiEditor() {
  const hint = $("hint");
  if (!hint) return;
  hint.replaceChildren();
  if (!chatPiiFindings.length) return;

  for (const [index, finding] of chatPiiFindings.entries()) {
    const item = document.createElement("span");
    item.className = "pii-editor";

    const value = document.createElement("mark");
    value.className = "pii-highlight pii-editor-value";
    value.textContent = finding.value;

    const label = document.createElement("select");
    label.className = "pii-label-select";
    label.title = `Entity label for ${finding.value}`;
    label.setAttribute("aria-label", `Entity label for ${finding.value}`);
    for (const optionLabel of chatPiiLabelOptions(finding.label)) {
      const option = document.createElement("option");
      option.value = optionLabel;
      option.textContent = optionLabel;
      label.appendChild(option);
    }
    label.value = normalizeChatPiiLabel(finding.label);
    label.addEventListener("change", () => setChatPiiFindingLabel(index, label.value));

    const controls = document.createElement("span");
    controls.className = "pii-editor-controls";

    const actions = [
      ["truncate-left", "Truncate start", "Truncate start"],
      ["truncate-right", "Truncate end", "Truncate end"],
      ["extend-left", "Extend start", "Extend start"],
      ["extend-right", "Extend end", "Extend end"],
      ["delete", "Delete", "Delete highlight"],
    ];

    for (const [action, text, title] of actions) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sm";
      button.textContent = text;
      button.title = `${title}: ${finding.value}`;
      button.setAttribute("aria-label", `${title} ${finding.value}`);
      button.dataset.piiAction = action;
      button.dataset.findingIndex = String(index);
      controls.appendChild(button);
    }

    item.append(value, label, controls);
    hint.appendChild(item);
  }
}

function commitChatPiiFindings(findings, action = "edit", { record = true } = {}) {
  clearTimeout(scanTimer);
  scanSeq += 1;
  if (record) {
    chatPiiUndoStack.push({ findings: chatPiiSnapshot(), action });
    if (chatPiiUndoStack.length > TEXT_UNDO_MAX) chatPiiUndoStack.shift();
    chatPiiRedoStack = [];
  }
  renderChatInputHighlights(chatPiiDraft, findings);
  chatPiiManual = true;
  chatPiiLastAction = action;
  ANALYZE_CACHE.clear();
  updateChatPiiHistoryButtons();
}

function mutateChatPiiFinding(index, action) {
  const sourceLength = chatPiiDraft.length;
  const current = chatPiiFindings.map((finding) => ({ ...finding }));
  const finding = current[index];
  if (!finding) return;

  if (action === "delete") {
    current.splice(index, 1);
    commitChatPiiFindings(current, "delete");
    return;
  }

  const originalStart = finding.start;
  const originalEnd = finding.end;
  const others = current.filter((_, i) => i !== index);
  let { start, end } = finding;

  if (action === "truncate-left") {
    start = Math.min(start + 1, end - 1);
  } else if (action === "truncate-right") {
    end = Math.max(end - 1, start + 1);
  } else if (action === "extend-left") {
    const previousEnd = others
      .filter((other) => other.end <= originalStart)
      .sort((a, b) => b.end - a.end)[0]?.end ?? 0;
    start = Math.max(start - 1, previousEnd, 0);
  } else if (action === "extend-right") {
    const nextStart = others
      .filter((other) => other.start >= originalEnd)
      .sort((a, b) => a.start - b.start)[0]?.start ?? sourceLength;
    end = Math.min(end + 1, nextStart, sourceLength);
  }

  if (end <= start) return;
  finding.start = start;
  finding.end = end;
  finding.value = chatPiiDraft.slice(start, end);
  commitChatPiiFindings(current, action);
}

function addChatPiiFinding() {
  const input = $("chat-input");
  if (!input) return;

  const source = input.value;
  if (!source) return;

  let start = Number(input.selectionStart) || 0;
  let end = Number(input.selectionEnd) || start;

  // No explicit selection: select the word under/before the caret.
  if (start === end) {
    while (start > 0 && !/\s/.test(source[start - 1])) start--;
    while (end < source.length && !/\s/.test(source[end])) end++;
  }

  // Trim selected whitespace at either edge.
  while (start < end && /\s/.test(source[start])) start++;
  while (end > start && /\s/.test(source[end - 1])) end--;
  if (end <= start) return;

  const current = chatPiiDraft === source ? chatPiiFindings.map((finding) => ({ ...finding })) : [];
  if (current.some((other) => start < other.end && end > other.start)) return;

  const label = normalizeChatPiiLabel($("add-pii-label")?.value || "CUSTOM");
  current.push({ start, end, label, value: source.slice(start, end) });
  if (chatPiiDraft !== source) resetChatPiiHistory();
  chatPiiDraft = source;
  commitChatPiiFindings(current, "add");
}

function findingsForTrimmedQuestion(rawText, findings, trimmedText) {
  const leadingWhitespace = rawText.length - rawText.trimStart().length;
  return findings
    .map((finding) => ({
      ...finding,
      start: finding.start - leadingWhitespace,
      end: finding.end - leadingWhitespace,
    }))
    .filter((finding) =>
      Number.isInteger(finding.start) &&
      Number.isInteger(finding.end) &&
      finding.start >= 0 &&
      finding.end > finding.start &&
      finding.end <= trimmedText.length
    );
}

$("hint")?.addEventListener("click", (event) => {
  const button = event.target?.closest?.("button[data-pii-action]");
  if (!button) return;
  const index = Number(button.dataset.findingIndex);
  if (!Number.isInteger(index)) return;
  mutateChatPiiFinding(index, button.dataset.piiAction || "");
});

$("add-pii-highlight")?.addEventListener("click", addChatPiiFinding);
$("undo-pii")?.addEventListener("click", undoChatPiiEdit);
$("redo-pii")?.addEventListener("click", redoChatPiiEdit);

function syncChatInputHighlightScroll() {
  const input = $("chat-input");
  const overlay = $("chat-input-highlights");
  if (!input || !overlay) return;
  overlay.scrollTop = input.scrollTop;
  overlay.scrollLeft = input.scrollLeft;
}

function scheduleSensitivityScan() {
  clearTimeout(scanTimer);
  scanSeq += 1;

  const draft = $("chat-input")?.value || "";
  const preserveManual = chatPiiManual && chatPiiDraft === draft;
  renderChatInputHighlights(draft, preserveManual ? chatPiiFindings : []);

  if (preserveManual) return;
  if (!cur) return;
  if (!draft.trim()) return;

  const seq = scanSeq;
  scanTimer = setTimeout(async () => {
    let g = null;
    if (guardOnline) {
      g = await guardFetch("/analyze", { text: draft });
      if (seq !== scanSeq) return;
    }
    const mergedScan = g && Array.isArray(g.findings)
      ? scanAndTokenizeExplicit(draft, g.findings)
      : scanAndTokenize(draft, []);
    chatPiiPredictedDraft = draft;
    chatPiiPredicted = mergedScan.findings.map((f) => ({ ...f }));
    renderChatInputHighlights(draft, mergedScan.findings);
  }, 400);
}

async function openPreviewModal() {
  if (!cur) return;
  const draft = $("chat-input").value.trim();
  const history = buildTranscript(cur.messages || []);
  const pdfAttachments = (cur.attachments || []).filter((a) => a?.mimeType === "application/pdf");
  const pdfContext = pdfAttachments
    .filter((att) => String(att?.text || "").trim())
    .map((att) => `[Attached PDF content (${att.redacted ? "redacted" : "original"}): ${att.name}]\n${String(att.text).trim()}`)
    .join("\n\n");
  const combined = [history, pdfContext, draft ? `User: ${draft}` : ""].filter(Boolean).join("\n\n");
  const { visualPrompts, blurMode, blurStrength } = getBlurSettings();

  const prep = await prepareProtectedInput({
    note: { ...cur, body: combined, _policy: policy },
    question: draft,
    guardClient: guardOnline ? guardFetch : null,
    piiAutoProtect: policy.pii_auto_protect !== false,
    visualPrompts,
    blurMode,
    blurStrength,
  });

  $("preview-desc").textContent =
    `Policy: ${prep.decision.why}. Exact anonymized text and locally blurred images eligible for Cloud AI:`;
  const previewParts = [prep.safeBody || "(empty)"];
  if (pdfAttachments.some((a) => !String(a?.text || "").trim())) {
    previewParts.push("\n\n[Warning: one or more attached PDFs have no extracted text, so the AI cannot read them.]");
  }
  $("preview-content").textContent = previewParts.join("");

  const tokenWrap = $("preview-token-wrap");
  const tokenBody = $("preview-token-table")?.querySelector("tbody");
  if (tokenWrap && tokenBody) {
    tokenBody.replaceChildren();
    const entries = Object.entries(prep.tokenMap || {});
    if (entries.length) {
      const labelByToken = new Map(prep.findings.map((f) => [f.token, f.label]));
      for (const [token, original] of entries) {
        const tr = document.createElement("tr");
        const tdKey = document.createElement("td");
        tdKey.className = "token-key";
        tdKey.textContent = token;
        const tdType = document.createElement("td");
        tdType.textContent = labelByToken.get(token) || token.split("_")[0].toUpperCase();
        const tdVal = document.createElement("td");
        tdVal.textContent = original;
        tr.append(tdKey, tdType, tdVal);
        tokenBody.appendChild(tr);
      }
      tokenWrap.hidden = false;
    } else {
      tokenWrap.hidden = true;
    }
  }

  const visualWrap = $("preview-visual");
  visualWrap.innerHTML = "";
  if (cur.attachments?.length) {
    if (prep.visualShield?.previews?.length) {
      for (const item of prep.visualShield.previews) {
        const hdr = document.createElement("div");
        hdr.className = "mut";
        hdr.textContent = `${item.name} · ${item.maskedCount} blurred`;
        visualWrap.appendChild(hdr);

        const grid = document.createElement("div");
        grid.className = "preview-visual-grid";
        for (const [title, b64, mime] of [
          ["Detection Overlay", item.annotatedBase64, "image/png"],
          ["Blurred Image Sent to Cloud", item.redactedBase64, item.redactedMimeType],
        ]) {
          const card = document.createElement("div");
          card.className = "preview-img-card";
          const lbl = document.createElement("strong");
          lbl.textContent = title;
          const img = document.createElement("img");
          img.alt = title;
          img.src = `data:${mime};base64,${b64}`;
          card.append(lbl, img);
          grid.appendChild(card);
        }
        visualWrap.appendChild(grid);
      }
    } else if (!guardOnline) {
      const warn = document.createElement("div");
      warn.className = "mut";
      warn.style.color = "var(--secdoc-red)";
      warn.textContent = "Local guard is offline; attached photos cannot be blurred.";
      visualWrap.appendChild(warn);
    }
  }
  $("preview-dialog").showModal();
}

async function openDiagnosticsModal() {
  nanoInfo = await checkOnDeviceAvailability();
  const payload = {
    platform: "AnonGPT Web Chat",
    onDeviceModel: nanoInfo,
    llmConfigured: Boolean(llm?.configured),
    llmProvider: llm?.llm?.provider || "custom",
    llmBaseUrl: llm?.llm?.baseUrl || "(not configured)",
    llmModel: llm?.llm?.model || "(not configured)",
    cloudBackend: "your own LLM API (OpenAI-compatible); no Firebase",
    livePolicy: policy,
    pythonGuard: guardOnline ? guardInfo : "offline (browser text PHI firewall active)",
  };
  $("diag-content").textContent = JSON.stringify(payload, null, 2);
  $("diag-dialog").showModal();
}

// ---------- UI helpers ----------
function closeSidebar() {
  $("sidebar")?.classList.remove("open");
  $("sidebar-overlay")?.classList.remove("open");
}

function openSidebar() {
  $("sidebar")?.classList.add("open");
  $("sidebar-overlay")?.classList.add("open");
}

function autoResizeInput() {
  const el = $("chat-input");
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  syncChatInputHighlightScroll();
}

function setGuardStatus(text, state = "") {
  const label = $("guardst");
  if (label) label.textContent = text;
  const dot = $("status-dot");
  if (dot) dot.className = `status-dot${state ? ` ${state}` : ""}`;
}

function setStatus(message, state = "") {
  const el = $("app-status");
  if (!el) return;
  el.textContent = message || "";
  el.className = `app-status${state ? ` ${state}` : ""}`;
  el.hidden = !message;
}

// ---------- Event wiring ----------
$("sidebar-toggle")?.addEventListener("click", () => {
  $("sidebar").classList.contains("open") ? closeSidebar() : openSidebar();
});
$("sidebar-close")?.addEventListener("click", closeSidebar);
$("sidebar-overlay")?.addEventListener("click", closeSidebar);

// Arch navbar links reuse the existing controls instead of duplicating state.
$("nav-chat")?.addEventListener("click", (e) => {
  e.preventDefault();
  closeSettingsPage();
  $("chat-input")?.focus();
});
$("nav-settings")?.addEventListener("click", (e) => {
  e.preventDefault();
  openSettingsPage();
});
$("nav-vault")?.addEventListener("click", (e) => {
  e.preventDefault();
  closeSettingsPage();
  openVaultDialog();
});
$("nav-diag")?.addEventListener("click", (e) => {
  e.preventDefault();
  closeSettingsPage();
  openDiagnosticsModal();
});

$("new").onclick = () => {
  selectNote(addNote());
  closeSidebar();
  $("chat-input").focus();
};

// Title edits: update the sidebar entry in place on every keystroke, but only
// serialize all chats to localStorage after a short pause (or on blur).
let titleSaveTimer = null;
function commitTitleEdit() {
  clearTimeout(titleSaveTimer);
  titleSaveTimer = null;
  persistNotes();
  renderList();
}
$("title").addEventListener("input", () => {
  if (!cur) return;
  cur.title = $("title").value;
  cur.updated = Date.now();
  const searching = Boolean($("q")?.value.trim());
  const entry = searching
    ? null
    : [...($("list")?.querySelectorAll(".note") || [])].find((el) => el.dataset.noteId === cur.id);
  if (entry) {
    const label = entry.querySelector("b");
    if (label) label.textContent = cur.title || "New chat";
  } else {
    renderList();
  }
  clearTimeout(titleSaveTimer);
  titleSaveTimer = setTimeout(commitTitleEdit, 250);
});
$("title").addEventListener("blur", () => {
  if (titleSaveTimer) commitTitleEdit();
});

$("chat-input").addEventListener("input", () => {
  chatPiiManual = false;
  chatPiiLastAction = null;
  resetChatPiiHistory();
  autoResizeInput();
  updateMeta();
  scheduleSensitivityScan();
});

$("chat-input").addEventListener("scroll", syncChatInputHighlightScroll, { passive: true });
window.addEventListener("resize", syncChatInputHighlightScroll);

$("chat-input").addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && !e.altKey && (e.key === "z" || e.key === "Z")) {
    const canRun = e.shiftKey ? chatPiiRedoStack.length > 0 : chatPiiUndoStack.length > 0;
    if (canRun) {
      e.preventDefault();
      if (e.shiftKey) redoChatPiiEdit();
      else undoChatPiiEdit();
      return;
    }
  }
  if (mod && !e.altKey && (e.key === "y" || e.key === "Y") && chatPiiUndoStack.length) {
    e.preventDefault();
    redoChatPiiEdit();
    return;
  }
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("run").click();
  }
});

$("blur-mode").onchange = () => refreshBlurStudio();
$("visual-prompts").addEventListener("change", () => refreshBlurStudio());
$("clear-boxes").onclick = () => {
  if (!cur?.attachments?.length) return;
  cur.attachments.forEach((att, i) => {
    if (Array.isArray(att.manualBoxes) && att.manualBoxes.length) {
      const cleared = att.manualBoxes.length;
      const clearedLabels = Array.isArray(att.manualBoxLabels) ? att.manualBoxLabels.slice() : [];
      att.manualBoxes = [];
      att.manualBoxLabels = [];
      recordCorrection(att, i, "clear-manual", { cleared, labels: clearedLabels });
    }
    att.manualBoxes = [];
    att.manualBoxLabels = [];
  });
  cur.updated = Date.now();
  persistNotes();
  refreshBlurStudio();
};

// Training FIFO controls (local-first; nothing leaves the device).
$("save-correction")?.addEventListener("click", () => { saveCorrectionSnapshot(); });
$("train-next")?.addEventListener("click", async () => {
  if (!trainingTrainer) {
    setQueueMessage("No trainer connected. The FIFO is saved on-device and waiting.");
    return;
  }
  setQueueMessage("Training one image…");
  // No full-resolution mask PNG: the trainer rasterizes from maskRects at its
  // own working size, keeping this step to one image and minimal RAM.
  const result = await trainingQueue.processOne(trainingTrainer, { withMask: false });
  await updateCorrectionsCount();
  if (result.processed) {
    const step = result.result?.step;
    const loss = result.result?.loss;
    const details = step != null ? ` (step ${step}${loss != null ? `, loss ${loss}` : ""})` : "";
    setQueueMessage(`Trained one image (${String(result.sampleId || "").slice(0, 8)})${details}.`);
  } else if (result.reason === "empty") {
    setQueueMessage("FIFO is empty.");
  } else {
    setQueueMessage(`Not trained: ${result.reason}${result.error ? ` — ${result.error}` : ""}`);
  }
  await refreshTrainStatus();
});

// Model fine-tuning status, undo and reset (text + visual adapters).
$("ft-undo-inline")?.addEventListener("click", () => { undoLastFineTune("all"); });
$("ft-undo-text")?.addEventListener("click", () => { undoLastFineTune("text"); });
$("ft-undo-vision")?.addEventListener("click", () => { undoLastFineTune("vision"); });
$("ft-reset-text")?.addEventListener("click", () => { resetFineTuning("text", "the text NER model"); });
$("ft-reset-vision")?.addEventListener("click", () => { resetFineTuning("vision", "the visual PHI model"); });
$("export-corrections")?.addEventListener("click", () => {
  trainingQueue.downloadQueue().catch((err) => setQueueMessage(`Export failed: ${err?.message || err}`));
});
$("clear-corrections")?.addEventListener("click", async () => {
  if (confirm("Clear the on-device training FIFO (all queued custom-edited images)? This cannot be undone.")) {
    try {
      await trainingQueue.clearQueue();
      await updateCorrectionsCount();
      setQueueMessage("FIFO cleared.");
    } catch (err) {
      setQueueMessage(`Clear failed: ${err?.message || err}`);
    }
  }
});
$("download-blurred").onclick = () => {
  if (!lastBlurredPreview?.redactedBase64) return;
  const a = document.createElement("a");
  a.href = `data:${lastBlurredPreview.redactedMimeType};base64,${lastBlurredPreview.redactedBase64}`;
  a.download = `anon-gpt-blurred-${lastBlurredPreview.name.replace(/\.[^.]+$/, "")}.png`;
  a.click();
};

$("del").onclick = async () => {
  if (!cur || !confirm("Delete this chat?")) return;
  const id = cur.id;
  for (const att of cur.attachments || []) {
    if (att?._corrKey) {
      trainingQueue.removePendingByKey(att._corrKey).catch(() => {});
    }
  }
  notes = notes.filter((n) => n.id !== id);
  await persistNotes();
  selectNote(notes[0] || addNote());
};

function isPdfFile(file) {
  if (!file) return false;
  const name = String(file.name || "").toLowerCase();
  return file.type === "application/pdf" || name.endsWith(".pdf");
}

function setPdfLibMessage(text, isError = false) {
  const el = $("pdf-lib-msg");
  if (el) {
    el.textContent = text || "";
    el.style.color = isError ? "var(--secdoc-red)" : "";
  }
}

function base64ToBlob(base64, mimeType = "application/octet-stream") {
  const raw = String(base64 || "");
  const bin = atob(raw);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mimeType });
}

async function redactPdfFile(file) {
  const base = (loadPdfRedactorUrl() || DEFAULT_PDF_REDACTOR_URL).replace(/\/+$/, "");
  const form = new FormData();
  form.append("file", file, file.name || "document.pdf");
  form.append("text_replacement", "[REDACTED]");
  let res;
  try {
    res = await fetch(`${base}/redact/pdf/full`, { method: "POST", body: form });
  } catch (err) {
    throw new Error(`PDF redactor unreachable at ${base}. Start PdfRedactor (./deploy.sh) and check the URL.`);
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) detail = data.detail;
    } catch {
      try { detail = (await res.text()).slice(0, 200) || detail; } catch {}
    }
    throw new Error(detail);
  }
  const data = await res.json();
  const blob = base64ToBlob(data.pdf_base64, "application/pdf");
  // Tokenize PDF findings with the user's global value->hash anon dict.
  const spanText = Array.isArray(data.spans) && data.spans.length
    ? tokenizeSpans(data.text || "", data.spans).redacted
    : String(data.redacted_text || "");
  return {
    blob,
    text: spanText,
    redactions: String(data.report?.total_rects ?? ""),
    labels: [...new Set((data.findings || []).map((f) => f.label).filter(Boolean))],
    warnings: data.warning || null,
  };
}

async function saveRedactedPdfToLibrary(file) {
  setPdfLibMessage(`Redacting "${file.name}" locally…`);
  const result = await redactPdfFile(file);
  const safeName = (file.name || "document.pdf").replace(/\.pdf$/i, "") + ".redacted.pdf";
  const saved = await pdfLibrary.saveRedactedPdf({
    name: safeName,
    originalName: file.name || "document.pdf",
    blob: result.blob,
    text: result.text,
    meta: { redactions: result.redactions, labels: result.labels, warnings: result.warnings },
  });
  setPdfLibMessage(`Redacted and saved "${safeName}" to your library.`);
  await renderPdfLibrary();
  return { ...saved, blob: result.blob };
}

async function attachPdfFromLibrary(id) {
  if (!cur) return;
  const item = await pdfLibrary.getRedactedPdf(id);
  if (!item?.id) {
    setPdfLibMessage("Could not load that PDF from the library.", true);
    return;
  }
  const text = String(item.text || "").trim();
  cur.attachments = cur.attachments || [];
  cur.attachments.push({
    name: item.name || "redacted.pdf",
    mimeType: "application/pdf",
    pdfLibraryId: item.id,
    redacted: true,
    text,
  });
  cur.updated = Date.now();
  await persistNotes();
  renderPendingAttachments();
  refreshBlurStudio();
  updateMeta();
  setPdfLibMessage(
    text
      ? `Attached "${item.name}" (redacted, ${text.length} chars of text ready for the AI).`
      : `Attached "${item.name}" but no readable text was extracted from it.`
  );
}

async function handlePdfUpload(file, { attach = false } = {}) {
  if (!file || !cur) return;
  try {
    const saved = await saveRedactedPdfToLibrary(file);
    if (attach) {
      cur.attachments = cur.attachments || [];
      cur.attachments.push({
        name: saved.name,
        mimeType: "application/pdf",
        pdfLibraryId: saved.id,
        redacted: true,
        text: String(saved.text || ""),
      });
      cur.updated = Date.now();
      await persistNotes();
      renderPendingAttachments();
      refreshBlurStudio();
      updateMeta();
      setPdfLibMessage(`Redacted, saved to library, and attached "${saved.name}".`);
    }
  } catch (err) {
    console.error(err);
    setPdfLibMessage(`PDF redaction failed: ${err?.message || err}`, true);
    alert(`PDF redaction failed: ${err?.message || err}`);
  }
}

function isAudioFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith("audio/")) return true;
  return /\.(mp3|wav|m4a|ogg|webm|flac|aac|opus)$/i.test(file.name || "");
}

let audioRecorder = null;
let audioChunks = [];
let audioStream = null;

function resetAudioButton() {
  const btn = $("audio-btn");
  if (!btn) return;
  btn.classList.remove("recording");
  btn.setAttribute("aria-label", "Record audio");
  btn.title = "Record a voice note and transcribe it locally with Whisper";
}

function stopAudioStream() {
  audioStream?.getTracks().forEach((t) => t.stop());
  audioStream = null;
  audioRecorder = null;
}

async function transcribeAudioBlob(blob, filename) {
  if (!guardOnline || !guardUrl) {
    setStatus("Local guard is offline; cannot transcribe audio.", "warn");
    return;
  }
  setStatus(`Transcribing ${filename} with Whisper...`);
  let b64;
  try {
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(blob);
    });
    b64 = dataUrl.split(",")[1];
  } catch {
    setStatus("Failed to read audio data.", "warn");
    return;
  }
  if (!b64) {
    setStatus("Failed to read audio data.", "warn");
    return;
  }
  let res;
  try {
    const r = await fetch(`${guardUrl}/transcribe`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ audio: b64, filename }),
      signal: AbortSignal.timeout(180000),
    });
    res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res?.error || `HTTP ${r.status}`);
  } catch (err) {
    setStatus(`Audio transcription failed: ${err?.message || err}`, "warn");
    return;
  }
  if (res?.error) {
    setStatus(res.error, "warn");
    return;
  }
  const transcript = (res.text || "").trim();
  if (!transcript) {
    setStatus("No speech detected in audio.", "warn");
    return;
  }
  const curDraft = $("chat-input").value;
  $("chat-input").value = curDraft ? `${curDraft}\n\n${transcript}` : transcript;
  scheduleSensitivityScan();
  updateMeta();
  setStatus("Audio transcribed and scanned for PII.");
}

function handleAudioUpload(file) {
  if (!file || !cur || $("chat-input").disabled) return;
  transcribeAudioBlob(file, file.name || "audio.wav");
}

function audioRecordingExt(mimeType) {
  if (/ogg/i.test(mimeType || "")) return "ogg";
  if (/mp4|m4a/i.test(mimeType || "")) return "m4a";
  return "webm";
}

async function startAudioRecording() {
  const btn = $("audio-btn");
  if (!cur || $("chat-input").disabled) return;
  if (!guardOnline) {
    setStatus("Local guard is offline; cannot transcribe audio.", "warn");
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    setStatus("Microphone recording is not supported in this browser.", "warn");
    return;
  }
  try {
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    setStatus(
      err?.name === "NotAllowedError"
        ? "Microphone permission denied."
        : `Microphone unavailable: ${err?.message || err}`,
      "warn"
    );
    return;
  }
  const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"].find(
    (t) => MediaRecorder.isTypeSupported(t)
  );
  audioChunks = [];
  try {
    audioRecorder = new MediaRecorder(audioStream, mimeType ? { mimeType } : undefined);
  } catch (err) {
    stopAudioStream();
    setStatus(`Could not start recording: ${err?.message || err}`, "warn");
    return;
  }
  audioRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size) audioChunks.push(e.data);
  };
  audioRecorder.onerror = () => {
    audioChunks = [];
    stopAudioStream();
    resetAudioButton();
    setStatus("Audio recording failed.", "warn");
  };
  audioRecorder.onstop = () => {
    const chunks = audioChunks;
    const recMime = audioRecorder?.mimeType || mimeType || "audio/webm";
    audioChunks = [];
    stopAudioStream();
    resetAudioButton();
    if (!chunks.length) {
      setStatus("No audio was recorded.", "warn");
      return;
    }
    const blob = new Blob(chunks, { type: recMime });
    transcribeAudioBlob(blob, `recording.${audioRecordingExt(recMime)}`);
  };
  audioRecorder.start();
  btn.classList.add("recording");
  btn.setAttribute("aria-label", "Stop recording");
  btn.title = "Stop recording and transcribe with local Whisper";
  setStatus("Recording... click the microphone again to stop and transcribe.");
}

function stopAudioRecording() {
  if (audioRecorder && audioRecorder.state !== "inactive") {
    setStatus("Transcribing recording with Whisper...");
    audioRecorder.stop();
  } else {
    stopAudioStream();
    resetAudioButton();
  }
}

function attachFile(file) {
  if (!file || !cur || $("chat-input").disabled) return;
  if (file.type.startsWith("image/")) {
    const reader = new FileReader();
    reader.onload = () => {
      const b64 = String(reader.result || "").split(",")[1];
      cur.attachments = cur.attachments || [];
      cur.attachments.push({ name: file.name || "photo.png", mimeType: file.type, base64: b64 });
      cur.updated = Date.now();
      persistNotes();
      renderPendingAttachments();
      refreshBlurStudio();
      updateMeta();
      scheduleSensitivityScan();
    };
    reader.readAsDataURL(file);
  } else if (isAudioFile(file)) {
    handleAudioUpload(file);
  } else if (isPdfFile(file)) {
    // Any uploaded PDF is redacted before use, then saved to the library.
    handlePdfUpload(file, { attach: true });
  } else {
    file.text().then((txt) => {
      const curDraft = $("chat-input").value;
      $("chat-input").value = `${curDraft}\n\n${txt}`.trim();
      scheduleSensitivityScan();
      updateMeta();
    });
  }
}

$("attach-input").onchange = (e) => {
  attachFile(e.target.files?.[0]);
  e.target.value = "";
};

if ($("audio-input")) {
  $("audio-input").onchange = (e) => {
    handleAudioUpload(e.target.files?.[0]);
    e.target.value = "";
  };
}

if ($("audio-btn")) {
  $("audio-btn").onclick = () => {
    if (audioRecorder && audioRecorder.state === "recording") stopAudioRecording();
    else startAudioRecording();
  };
}

for (const dropTarget of [$("chat-input"), $("blur-studio"), $("chat-thread")]) {
  dropTarget.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  dropTarget.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    e.preventDefault();
    attachFile(file);
  });
}

$("chat-input").addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) {
    const file = item.getAsFile();
    if (file) {
      e.preventDefault();
      attachFile(file);
    }
  }
});

let searchTimer = null;
$("q").addEventListener("input", () => {
  clearTimeout(searchTimer);
  const query = $("q").value.trim();
  if (!query) {
    searchOrder = null;
    renderList();
    return;
  }
  searchTimer = setTimeout(async () => {
    if (guardOnline) {
      const r = await guardFetch("/search", {
        query,
        notes: notes.map((n, i) => ({ id: i, text: `${n.title}\n${n.body}` })),
      });
      if (r?.ranking) {
        searchOrder = r.ranking.map((i) => notes[i]);
        renderList();
        return;
      }
    }
    const indices = localSemanticRank(query, notes);
    searchOrder = indices.map((i) => notes[i]);
    renderList();
  }, 220);
});

$("run").onclick = async () => {
  if (!cur) return;
  const rawDraft = $("chat-input").value;
  const draft = rawDraft.trim();
  const stagedAttachments = [...(cur.attachments || [])];
  if (!draft && !stagedAttachments.length) {
    $("chat-input").focus();
    return;
  }

  const pdfAttachments = stagedAttachments.filter(
    (att) => att?.mimeType === "application/pdf"
  );
  const pdfWithText = pdfAttachments.filter((att) => String(att?.text || "").trim());
  const pdfMissingText = pdfAttachments.filter((att) => !String(att?.text || "").trim());
  if (pdfMissingText.length) {
    setPdfLibMessage(
      `PDF attached but no readable text was extracted: ${pdfMissingText.map((a) => a.name).join(", ")}. Make sure PdfRedactor is running.`,
      true
    );
  }
  const userPrompt = draft || (pdfAttachments.length
    ? "Read the attached PDF content below and explain what it contains. Summarize the key points clearly."
    : "Explain and summarize this locally-blurred document.");
  const pdfContext = pdfWithText
    .map((att) => `[Attached PDF content (${att.redacted ? "redacted" : "original"}): ${att.name}]\n${String(att.text).trim()}`)
    .join("\n\n");
  const { visualPrompts, blurMode, blurStrength } = getBlurSettings();
  // Keep real conversation turns as context; drop the static welcome greeting.
  const chatHistory = (cur.messages || []).filter(
    (m) => !(m.role === "assistant" && m.text === WELCOME_TEXT)
  );
  const priorHistory = buildTranscript(chatHistory);
  // Include PDF content directly in the question sent to the model so it is never lost.
  const questionForModel = pdfContext
    ? (draft ? `${draft}\n\n${pdfContext}` : `${userPrompt}\n\n${pdfContext}`)
    : (priorHistory ? userPrompt : "");
  const bodyForModel = pdfContext
    ? (priorHistory || "")
    : (priorHistory || userPrompt);
  const explicitFindings =
    draft && chatPiiManual && chatPiiDraft === rawDraft
      ? findingsForTrimmedQuestion(rawDraft, chatPiiFindings, draft)
      : undefined;

  let textTrainPayload = null;
  if (guardOnline && explicitFindings) {
    const baseline =
      chatPiiPredictedDraft === rawDraft
        ? findingsForTrimmedQuestion(rawDraft, chatPiiPredicted, draft)
        : [];
    if (hasTextPiiEdits(baseline, explicitFindings)) {
      textTrainPayload = {
        text: draft,
        predicted: baseline.map((f) => ({ start: f.start, end: f.end, label: f.label, value: f.value })),
        corrected: explicitFindings.map((f) => ({ start: f.start, end: f.end, label: f.label, value: f.value })),
        action: chatPiiLastAction || "edit",
      };
    }
  }
  const sentEditedImageKeys = stagedAttachments
    .map((att, idx) => {
      const edited =
        (Array.isArray(att?.manualBoxes) && att.manualBoxes.length > 0) ||
        (Array.isArray(att?._rejectedIds) && att._rejectedIds.length > 0);
      return edited ? correctionKeyForAtt(cur?.id, idx, att) : null;
    })
    .filter(Boolean);

  // Capture locally blurred image thumbnails immediately for the chat bubble,
  // and reuse the result inside executeHybridAI so images aren't segmented twice.
  let blurredImages = [];
  let precomputedVisual = null;
  if (stagedAttachments.length && guardOnline) {
    precomputedVisual = await runLocalVisualBlur({
      attachments: stagedAttachments,
      guardClient: guardFetch,
      visualPrompts,
      blurMode,
      blurStrength,
    });
    blurredImages = precomputedVisual.previews.map((p) => ({
      name: p.name,
      base64: p.redactedBase64,
      mimeType: p.redactedMimeType,
      maskedCount: p.maskedCount,
      engine: p.engine,
    }));
  }

  // Fine-tune only on edited text/images, and only when the user sends the message.
  if (textTrainPayload || sentEditedImageKeys.length) {
    fineTuneOnSend({ textPayload: textTrainPayload, imageKeys: sentEditedImageKeys });
  }

  if (!cur.title && draft) {
    cur.title = draft.split("\n")[0].slice(0, 42);
    $("title").value = cur.title;
  }

  const pdfNote = pdfAttachments.length
    ? `\n\n[Attached PDF: ${pdfAttachments.map((att) => att.name).join(", ")}${pdfMissingText.length ? " (text not extracted)" : ""}]`
    : "";
  const userMsg = {
    id: newId(),
    role: "user",
    text: `${userPrompt}${pdfNote}`,
    blurredImages,
    created: Date.now(),
  };
  const assistantMsg = {
    id: newId(),
    role: "assistant",
    text: "",
    pending: true,
    created: Date.now(),
  };

  cur.messages = cur.messages || [];
  cur.messages.push(userMsg, assistantMsg);
  cur.attachments = [];
  cur.body = buildTranscript(cur.messages);
  cur.updated = Date.now();

  $("chat-input").value = "";
  clearTimeout(scanTimer);
  scanSeq += 1;
  chatPiiManual = false;
  chatPiiLastAction = null;
  resetChatPiiHistory();
  renderChatInputHighlights("", []);
  autoResizeInput();
  renderPendingAttachments();
  refreshBlurStudio();
  renderChatThread();
  renderList();

  const thread = $("chat-thread");
  const activeBubble = thread?.querySelector(`.msg[data-msg-id="${assistantMsg.id}"] .msg-bubble`);
  let streamRaf = 0;

  $("run").disabled = true;
  try {
    const result = await executeHybridAI({
      llm: llm?.llm || loadLlmConfig(),
      note: {
        ...cur,
        body: bodyForModel,
        // PDFs are sent as extracted text (pdfContext); don't re-send as image attachments.
        attachments: stagedAttachments.filter((a) => a?.mimeType !== "application/pdf"),
        _policy: policy,
      },
      task: "chat",
      question: questionForModel,
      rehydrate: true,
      guardClient: guardOnline ? guardFetch : null,
      policy,
      // When PDF text is included, let the guard scan the full prompt (don't limit to draft-only findings).
      bodyFindings: (!pdfContext && explicitFindings && !questionForModel) ? explicitFindings : undefined,
      questionFindings: (!pdfContext && explicitFindings && questionForModel) ? explicitFindings : undefined,
      visualPrompts,
      blurMode,
      blurStrength,
      precomputedVisual,
      onChunk: (partial) => {
        assistantMsg.text = partial;
        if (partial) assistantMsg.pending = false;
        if (activeBubble && cur?.messages?.includes(assistantMsg)) {
          if (!streamRaf) {
            streamRaf = requestAnimationFrame(() => {
              streamRaf = 0;
              activeBubble.innerHTML = renderMarkdown(assistantMsg.text || "");
              thread.scrollTop = thread.scrollHeight;
            });
          }
        } else {
          renderChatThread();
        }
      },
    });
    if (streamRaf) {
      cancelAnimationFrame(streamRaf);
      streamRaf = 0;
    }

    assistantMsg.text = result.text;
    assistantMsg.pending = false;
    assistantMsg.meta = {
      source: result.source,
      why: result.decision.why,
      redactedCount: result.redactedCount,
      visualMaskedCount: result.visualMaskedCount || 0,
      visionEngine: result.visionEngine || "none",
      latencyMs: result.latencyMs,
    };

    cur.body = buildTranscript(cur.messages);
    cur.updated = Date.now();
    await persistNotes();
    renderChatThread();

    recordTelemetry({
      task: "chat",
      policyMode: result.decision.policyMode,
      inferenceSource: result.source || "unknown",
      redactedCount: result.redactedCount + (result.visualMaskedCount || 0),
      latencyMs: result.latencyMs,
      charCount: userPrompt.length,
    });

  } catch (err) {
    assistantMsg.pending = false;
    assistantMsg.text = `Error: ${err.message}`;
    cur.body = buildTranscript(cur.messages);
    await persistNotes();
    renderChatThread();
  } finally {
    $("run").disabled = false;
    updateMeta();
  }
};

$("preview-pii").onclick = openPreviewModal;
$("preview-close").onclick = () => $("preview-dialog").close();

$("diag-close").onclick = () => $("diag-dialog").close();
$("test-llm")?.addEventListener("click", async () => {
  const res = await testLlmConnection(llm?.llm || undefined);
  await openDiagnosticsModal();
  const el = $("diag-content");
  if (el) el.textContent += `\n\nLLM connection test: ${res.ok ? "OK" : "FAILED"} — ${res.message}`;
  updateMeta();
});

async function renderPdfLibrary() {
  const table = $("pdf-lib-table");
  const tbody = table?.querySelector("tbody");
  if (!tbody) return;
  tbody.replaceChildren();
  let items = [];
  try {
    items = await pdfLibrary.listRedactedPdfs();
  } catch (err) {
    setPdfLibMessage(`Library unavailable: ${err?.message || err}`, true);
    return;
  }
  if (!items.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.className = "mut";
    td.textContent = "No redacted PDFs yet. Upload a PDF and it will be redacted automatically.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  for (const item of items) {
    const tr = document.createElement("tr");

    const nameTd = document.createElement("td");
    nameTd.textContent = item.name || "redacted.pdf";
    if (item.originalName && item.originalName !== item.name) {
      nameTd.title = `Original: ${item.originalName}`;
    }

    const sizeTd = document.createElement("td");
    sizeTd.textContent = pdfLibrary.formatBytes(item.size);

    const dateTd = document.createElement("td");
    dateTd.textContent = item.createdAt ? new Date(item.createdAt).toLocaleString() : "—";

    const actionsTd = document.createElement("td");
    actionsTd.className = "pdf-lib-row-actions";

    const useBtn = document.createElement("button");
    useBtn.type = "button";
    useBtn.className = "sm";
    useBtn.textContent = "Use";
    useBtn.title = "Attach this redacted PDF to the current chat";
    useBtn.addEventListener("click", async () => {
      try {
        await attachPdfFromLibrary(item.id);
      } catch (err) {
        setPdfLibMessage(`Could not attach PDF: ${err?.message || err}`, true);
      }
    });

    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = "sm";
    dlBtn.textContent = "Download";
    dlBtn.addEventListener("click", async () => {
      try {
        const full = await pdfLibrary.getRedactedPdf(item.id);
        if (!full?.blob) return;
        const a = document.createElement("a");
        a.href = URL.createObjectURL(full.blob);
        a.download = full.name || "redacted.pdf";
        a.click();
        URL.revokeObjectURL(a.href);
      } catch (err) {
        setPdfLibMessage(`Download failed: ${err?.message || err}`, true);
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "sm";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      if (!confirm(`Delete "${item.name}" from the library?`)) return;
      await pdfLibrary.deleteRedactedPdf(item.id);
      await renderPdfLibrary();
    });

    actionsTd.append(useBtn, dlBtn, delBtn);
    tr.append(nameTd, sizeTd, dateTd, actionsTd);
    tbody.appendChild(tr);
  }
}

// Standalone anon-feature packages (built by tools/build_feature_bundles.py).
// Icons are static markup defined here; labels are plain text.
const featureIcon = (paths) =>
  `<svg class="feature-logo" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;

const FEATURE_BUNDLES = [
  { id: "anon-text-pii", label: "Text PII", icon: featureIcon('<path d="M5 4h14M5 9h14M5 14h9M5 19h6"/>') },
  { id: "anon-visual-blur", label: "Visual blur", icon: featureIcon('<path d="M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="2.6"/><path d="M4 20L20 4"/>') },
  { id: "anon-pdf-redactor", label: "PDF redactor", icon: featureIcon('<path d="M14 3H6a2 2 0 00-2 2v14a2 2 0 002 2h12a2 2 0 002-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h5"/>') },
  { id: "anon-local-guard", label: "Local guard", icon: featureIcon('<rect x="5" y="11" width="14" height="9" rx="1"/><path d="M8 11V8a4 4 0 018 0v3"/>') },
  { id: "anon-onionize", label: "Onionize", icon: '<img class="feature-logo" src="./assets/onionize.png" alt="">' },
  { id: "sam3-vision", label: "SAM 3 vision", icon: featureIcon('<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>') },
];

// Per-feature transient state: "installing" | "removing" | error message.
const featureState = new Map();

// SAM 3 model is installed by the local guard (large weights, isolated venv).
const SAM3_FEATURE_ID = "sam3-vision";
let sam3Status = null;
let sam3Poll = null;

function stopSam3Polling() {
  if (sam3Poll) {
    clearTimeout(sam3Poll);
    sam3Poll = null;
  }
}

async function fetchSam3Status() {
  if (!guardUrl) {
    sam3Status = null;
    return null;
  }
  try {
    const r = await fetch(`${guardUrl}/sam3/status`, { signal: AbortSignal.timeout(8000) });
    sam3Status = r.ok ? await r.json() : null;
  } catch {
    sam3Status = null;
  }
  return sam3Status;
}

async function pollSam3Install() {
  await renderFeatureDownloadTable();
  const busy = Boolean(sam3Status?.installing);
  if (!busy) {
    featureState.delete(SAM3_FEATURE_ID);
    sam3Poll = null;
    await renderFeatureDownloadTable();
    return;
  }
  sam3Poll = setTimeout(pollSam3Install, 2500);
}

async function installSam3Feature() {
  featureState.set(SAM3_FEATURE_ID, "installing");
  await renderFeatureDownloadTable();
  try {
    const r = await fetch(`${guardUrl}/sam3/install`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal: AbortSignal.timeout(15000),
    });
    if (!r.ok) throw new Error(`guard returned HTTP ${r.status}`);
    stopSam3Polling();
    sam3Poll = setTimeout(pollSam3Install, 1200);
    await fetchSam3Status();
  } catch (err) {
    featureState.set(SAM3_FEATURE_ID, `failed: ${err?.message || err}`);
  }
  await renderFeatureDownloadTable();
}

async function removeSam3Feature() {
  if (!confirm("Remove the SAM 3 vision model from this machine?")) return;
  featureState.set(SAM3_FEATURE_ID, "removing");
  await renderFeatureDownloadTable();
  try {
    const r = await fetch(`${guardUrl}/sam3/uninstall`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal: AbortSignal.timeout(60000),
    });
    if (!r.ok) throw new Error(`guard returned HTTP ${r.status}`);
  } catch (err) {
    featureState.set(SAM3_FEATURE_ID, `failed: ${err?.message || err}`);
  }
  featureState.delete(SAM3_FEATURE_ID);
  await fetchSam3Status();
  await renderFeatureDownloadTable();
}

async function installFeatureIntoApp(feature) {
  if (feature.id === SAM3_FEATURE_ID) return installSam3Feature();
  featureState.set(feature.id, "installing");
  await renderFeatureDownloadTable();
  try {
    await featureStore.installFeature({
      id: feature.id,
      name: feature.label,
      url: `./features/${feature.id}.zip`,
    });
    featureState.delete(feature.id);
  } catch (err) {
    featureState.set(feature.id, `failed: ${err?.message || err}`);
  }
  await renderFeatureDownloadTable();
}

async function removeFeatureFromApp(feature) {
  if (!confirm(`Remove ${feature.label} from the app?`)) return;
  featureState.set(feature.id, "removing");
  await renderFeatureDownloadTable();
  try {
    await featureStore.removeFeature(feature.id);
    featureState.delete(feature.id);
  } catch (err) {
    featureState.set(feature.id, `failed: ${err?.message || err}`);
  }
  await renderFeatureDownloadTable();
}

async function renderFeatureDownloadTable() {
  const tbody = $("feature-download-table")?.querySelector("tbody");
  if (!tbody) return;
  let installed = new Map();
  try {
    const items = await featureStore.listInstalledFeatures();
    installed = new Map(items.map((item) => [item.id, item]));
  } catch {
    // Feature storage unavailable: still list the features as not installed.
  }
  if (!sam3Poll) await fetchSam3Status();
  if (!sam3Poll && sam3Status?.installing) {
    // Resume progress polling after a page reload while the guard installs.
    sam3Poll = setTimeout(pollSam3Install, 2500);
  }
  tbody.replaceChildren();
  for (const feature of FEATURE_BUNDLES) {
    const isSam3 = feature.id === SAM3_FEATURE_ID;
    const have = isSam3
      ? (sam3Status?.installed ? { size: sam3Status?.totalBytes || 0 } : null)
      : installed.get(feature.id);
    const state = featureState.get(feature.id);
    const sam3Busy = isSam3 && (
      Boolean(sam3Status?.installing) ||
      (state === "installing" && !sam3Status?.state)
    );
    const busy = state === "installing" || state === "removing" || sam3Busy;
    const tr = document.createElement("tr");

    const nameTd = document.createElement("td");
    nameTd.innerHTML = `${feature.icon}<span>${feature.label}</span>`;

    const sizeTd = document.createElement("td");
    if (isSam3 && sam3Busy) {
      const done = (sam3Status?.downloadedBytes || 0) / 1e9;
      const total = (sam3Status?.totalBytes || 0) / 1e9;
      sizeTd.textContent = total ? `${done.toFixed(2)} / ${total.toFixed(2)} GB` : `${done.toFixed(2)} GB`;
    } else if (isSam3) {
      sizeTd.textContent = have ? `~${Math.max(3.45, (have.size || 0) / 1e9).toFixed(2)} GB` : "~3.5 GB";
    } else {
      sizeTd.textContent = have ? featureStore.formatBytes(have.size) : "—";
    }

    const statusTd = document.createElement("td");
    const sam3Error = isSam3 && sam3Status?.state === "error" ? (sam3Status.error || "install failed") : null;
    const failure = sam3Error ? `failed: ${sam3Error}` : (state && state.startsWith("failed:") ? state : null);
    if (failure) {
      statusTd.textContent = "Failed";
      statusTd.title = failure.slice("failed:".length).trim();
      statusTd.style.color = "var(--secdoc-red)";
    } else if (isSam3 && sam3Busy) {
      const pct = Math.round(sam3Status?.progress || 0);
      statusTd.textContent = `Installing… ${pct}%`;
      statusTd.title = sam3Status?.message || "";
    } else if (isSam3 && sam3Status === null) {
      statusTd.textContent = "Guard offline";
    } else if (state === "installing") {
      statusTd.textContent = "Downloading…";
    } else if (state === "removing") {
      statusTd.textContent = "Removing…";
    } else {
      statusTd.textContent = have ? "Installed" : "Not installed";
    }

    const actionTd = document.createElement("td");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sm";
    btn.disabled = busy || (isSam3 && sam3Status === null);
    if (have) {
      btn.textContent = "Remove";
      btn.title = `Remove ${feature.label}`;
      btn.addEventListener("click", () => (isSam3 ? removeSam3Feature() : removeFeatureFromApp(feature)));
    } else {
      btn.textContent = isSam3 ? "Install" : "Download";
      btn.title = isSam3 ? "Download and install the SAM 3 model locally" : `Download ${feature.label} into the app`;
      btn.addEventListener("click", () => installFeatureIntoApp(feature));
    }
    actionTd.appendChild(btn);

    tr.append(nameTd, sizeTd, statusTd, actionTd);
    tbody.appendChild(tr);
  }
}

function openVaultDialog() {
  populateLlmForm();   // Vault holds all keys; nothing synced anywhere
  renderFeatureDownloadTable().catch(() => {});
  $("vault-dialog").showModal();
}

$("vault-close").onclick = () => $("vault-dialog").close();

// ---------- Bring-your-own LLM API keys (multiple keys + switching; stored only in this browser) ----------
let editingKeyId = null;

function activeKeyId() {
  return (llm && llm.activeKeyId) || loadActiveKeyId() || loadLlmConfig().id || null;
}

function renderLlmKeyList() {
  const list = $("llm-key-list");
  if (!list) return;
  const keys = loadLlmKeys();
  const active = activeKeyId();
  list.innerHTML = "";
  if (!keys.length) {
    const empty = document.createElement("div");
    empty.className = "mut";
    empty.style.padding = "8px 0";
    empty.textContent = "No keys yet. Add one below.";
    list.appendChild(empty);
    return;
  }
  for (const k of keys) {
    const row = document.createElement("div");
    row.className = "llm-key-row" + (k.id === active ? " on" : "");

    const pick = document.createElement("label");
    pick.className = "llm-key-pick";
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "llm-active-key";
    radio.checked = k.id === active;
    radio.addEventListener("change", () => useKey(k.id));
    const name = document.createElement("span");
    name.className = "llm-key-name";
    name.textContent = k.label || k.model || k.baseUrl || k.provider || "Untitled key";
    const sub = document.createElement("span");
    sub.className = "mut llm-key-sub";
    sub.textContent = k.label
      ? `${k.provider}${k.model ? ` · ${k.model}` : ""}`
      : `${k.provider}${k.apiKey ? " · key set" : " · no key"}`;
    pick.append(radio, name, sub);

    const edit = document.createElement("button");
    edit.type = "button"; edit.className = "sm"; edit.textContent = "Edit";
    edit.addEventListener("click", () => editKey(k.id));

    const del = document.createElement("button");
    del.type = "button"; del.className = "sm danger-icon"; del.textContent = "Remove";
    del.addEventListener("click", () => deleteKey(k.id));

    row.append(pick, edit, del);
    list.appendChild(row);
  }
}

function populateLlmForm() {
  const sel = $("llm-provider");
  if (sel && !sel.options.length) {
    for (const [key, preset] of Object.entries(PROVIDER_PRESETS)) {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = preset.label;
      sel.appendChild(opt);
    }
  }
  $("llm-guard-url").value = loadGuardUrl();
  const pdfUrl = $("pdf-redactor-url");
  if (pdfUrl) pdfUrl.value = loadPdfRedactorUrl();
  renderLlmKeyList();
  renderPdfLibrary().catch(() => {});
  // default: show form for adding a new key unless editing
  if (!editingKeyId) resetKeyForm();
}

// ---------- Tor control (chat header) ----------

const BRIDGE_TYPES = {
  auto: {
    label: "Auto",
    placeholder: "Paste bridge lines, one per line",
    note: "Lines can be obfs4, snowflake, meek, webtunnel or plain. Type is detected automatically.",
  },
  none: {
    label: "No bridge",
    placeholder: "No bridge",
    note: "Tor connects directly. No bridge is used.",
  },
  obfs4: {
    label: "obfs4",
    placeholder: "Optional. Leave empty to use Tor Browser's built-in obfs4 bridges.",
    note: "Needs obfs4proxy or lyrebird installed. Leave the field empty to use Tor Browser's built-in bridges.",
  },
  snowflake: {
    label: "Snowflake",
    placeholder: "Optional. Leave empty to use Tor Browser's built-in snowflake bridges.",
    note: "Needs snowflake-client installed. Leave the field empty to use Tor Browser's built-in bridges.",
  },
  meek: {
    label: "Meek",
    placeholder: "Optional. Leave empty to use Tor Browser's built-in meek bridges.",
    note: "meek_lite transport. Needs obfs4proxy or lyrebird installed. Leave the field empty to use Tor Browser's built-in bridges.",
  },
  webtunnel: {
    label: "WebTunnel",
    placeholder: "webtunnel 192.0.2.10:443 FINGERPRINT url=https://...",
    note: "Needs webtunnel-client installed. No built-in line; paste one.",
  },
  plain: {
    label: "Plain",
    placeholder: "192.0.2.10:443 FINGERPRINT",
    note: "Plain bridge. No extra software needed.",
  },
};

const BRIDGE_PREFIX_RE = /^(meek-azure|meek_lite|webtunnel|snowflake|obfs4|meek|plain)\s+/i;
const BRIDGE_TRANSPORTS = ["obfs4", "snowflake", "meek", "meek_lite", "meek-azure", "webtunnel"];
const BRIDGE_BUILTIN_TYPES = ["obfs4", "snowflake", "meek"];

function bridgeTypeInfo(type) {
  return BRIDGE_TYPES[type] || BRIDGE_TYPES.auto;
}

/** Apply the chosen type to pasted lines so Tor gets a valid bridge string. */
function normalizeBridgeLines(raw, type) {
  const lines = String(raw || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return "";
  if (type === "none") return lines.join("\n");
  if (type === "auto") {
    return lines
      .map((line) => line.replace(/^Bridge\s+/i, "").replace(/^plain\s+/i, "").trim())
      .filter(Boolean)
      .join("\n");
  }

  const outputType = type === "meek" ? "meek_lite" : type;
  return lines
    .map((line) => {
      const text = line.replace(/^Bridge\s+/i, "").trim();
      const token = text.split(/\s+/, 1)[0].toLowerCase();
      const already =
        type === "plain"
          ? !BRIDGE_TRANSPORTS.includes(token)
          : token === outputType;
      if (already) return text;

      const rest = text.replace(BRIDGE_PREFIX_RE, "").trim();
      if (!rest) return "";
      return type === "plain" ? rest : `${outputType} ${rest}`;
    })
    .filter(Boolean)
    .join("\n");
}

/** Tor Browser ships built-in bridge lines; use them when no custom line is entered. */
let builtinBridgeCache = null;

async function builtinBridgeLines(type) {
  if (!BRIDGE_BUILTIN_TYPES.includes(type)) return "";
  try {
    if (!builtinBridgeCache) {
      const res = await fetch("./vendor/bridges/tor-browser-builtin.json", { cache: "force-cache" });
      if (!res.ok) return "";
      builtinBridgeCache = await res.json();
    }
    const key = type === "meek" ? "meek" : type;
    const lines = Array.isArray(builtinBridgeCache?.[key]) ? builtinBridgeCache[key] : [];
    return lines
      .filter((line) => typeof line === "string" && line.trim())
      .map((line) => line.trim())
      .join("\n");
  } catch {
    return "";
  }
}

function applyBridgeTypeUi(type) {
  const safe = BRIDGE_TYPES[type] ? type : "auto";
  const info = BRIDGE_TYPES[safe];
  const select = $("tor-bridge-type");
  if (select && select.value !== safe) select.value = safe;
  const textarea = $("tor-bridges");
  if (textarea) {
    textarea.placeholder = info.placeholder;
    textarea.disabled = safe === "none";
  }
  const note = $("tor-bridge-note");
  if (note) note.textContent = info.note;
  return safe;
}

function applyTorUi() {
  const tor = loadTorConfig();
  const btn = $("tor-toggle");
  if (btn) {
    btn.setAttribute("aria-checked", tor.enabled ? "true" : "false");
    btn.title = tor.enabled
      ? "Onionize is on — click to turn off"
      : "Onionize is off — click to route LLM requests through Tor";
  }
  const proxy = $("tor-proxy");
  if (proxy && document.activeElement !== proxy) proxy.value = tor.proxy;
  const bridges = $("tor-bridges");
  if (bridges && document.activeElement !== bridges) bridges.value = tor.bridges;
  applyBridgeTypeUi(tor.bridgeType);
  return tor;
}

function setTorState(state, text) {
  const label = $("tor-state");
  if (label) {
    label.dataset.state = state;
    label.textContent = text;
  }
  $("tor-toggle")?.classList.toggle("is-busy", state === "connecting");
  const waiting = $("tor-waiting-gif");
  if (waiting) waiting.hidden = state !== "connecting";
}

let torCheckRun = 0;

function torBase() {
  return loadGuardUrl().replace(/\/+$/, "");
}

/** True once the SOCKS port answers and Tor is done bootstrapping (if known). */
function torIsReady(data) {
  return Boolean(data?.reachable) &&
    (typeof data?.bootstrap !== "number" || data.bootstrap >= 100);
}

function torStartError(data) {
  const text = typeof data?.error === "string" ? data.error.trim() : "";
  return text || "Tor could not start. Check the bridge lines and try again.";
}

async function fetchTorStatus(tor) {
  const res = await fetch(
    `${torBase()}/tor/status?proxy=${encodeURIComponent(tor.proxy)}`,
    { cache: "no-store" }
  );
  if (!res.ok) throw new Error("status");
  return res.json();
}

/** Poll the guard while Tor boots, updating the state line with the percentage. */
async function waitForTor(run, tor, deadline) {
  const msg = $("tor-msg");
  for (;;) {
    const data = await fetchTorStatus(tor);
    if (run !== torCheckRun) return null;
    if (torIsReady(data) || Date.now() >= deadline) return data;
    if (msg) {
      msg.textContent =
        typeof data.bootstrap === "number"
          ? `Connecting to Tor… ${data.bootstrap}%`
          : "Starting Tor…";
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
}

async function markTorConnected(run, tor, startedAt) {
  // Keep "Connecting" readable even when the local guard answers instantly.
  const remaining = 450 - (Date.now() - startedAt);
  if (remaining > 0) await new Promise((resolve) => setTimeout(resolve, remaining));
  if (run !== torCheckRun) return;

  setTorState("on", "Connected");
  const msg = $("tor-msg");
  if (msg) {
    msg.textContent = `Onionize is on — LLM requests are relayed through Tor at ${tor.proxy}.`;
  }
}

async function markTorDisconnected(message, run) {
  if (run !== torCheckRun) return;
  setTorState("error", "Disconnected");
  const msg = $("tor-msg");
  if (msg) msg.textContent = message;
  await loadTorRelays();
  if (run !== torCheckRun) return;
}

/** Refresh only: report the current Tor state without starting anything. */
async function checkTorStatus() {
  const run = ++torCheckRun;
  const tor = applyTorUi();
  if (!tor.enabled) {
    setTorState("off", "Disconnected");
    const msg = $("tor-msg");
    if (msg) {
      msg.textContent =
        "Onionize is off — requests go directly from this browser to your LLM provider.";
    }
    return;
  }

  const started = Date.now();
  setTorState("connecting", "Connecting…");
  let msg = $("tor-msg");
  if (msg) msg.textContent = "Checking the onion proxy…";

  try {
    const first = await fetchTorStatus(tor);
    if (run !== torCheckRun) return;
    if (!first.reachable) {
      await markTorDisconnected(
        "Onionize is disconnected — Tor does not seem to be running.",
        run
      );
      return;
    }
    const ready = torIsReady(first)
      ? first
      : await waitForTor(run, tor, Date.now() + 10000);
    if (!ready || run !== torCheckRun) return;
    if (!torIsReady(ready)) {
      setTorState("connecting", "Connecting…");
      const note = $("tor-msg");
      if (note) {
        const percent =
          typeof ready.bootstrap === "number" ? ` (${ready.bootstrap}%)` : "";
        note.textContent = `Tor is still connecting${percent}. If it stays here, your network may need a bridge.`;
      }
      await loadTorRelays();
      return;
    }
    await markTorConnected(run, tor, started);
    if (run !== torCheckRun) return;
    await loadTorRelays();
  } catch {
    await markTorDisconnected(
      "The local Onionize helper is not running. Restart AnonGPT and try again.",
      run
    );
  }
}

/** Toggle-on path: ask the guard to start Tor (with bridges) and wait for it. */
async function startTorConnection() {
  const run = ++torCheckRun;
  const saved = loadTorConfig();
  const type = applyBridgeTypeUi($("tor-bridge-type")?.value || saved.bridgeType);
  const raw = $("tor-bridges")?.value.trim() || "";
  const normalized = normalizeBridgeLines(raw, type);
  let bridges = type === "none" ? "" : normalized;
  if (type !== "none" && !bridges && BRIDGE_BUILTIN_TYPES.includes(type)) {
    bridges = await builtinBridgeLines(type);
    if (run !== torCheckRun) return;
  }
  const bridgeSource =
    type === "none" ? "none" : normalized ? "custom" : bridges ? "builtin" : "none";
  const tor = {
    enabled: true,
    proxy: $("tor-proxy")?.value.trim() || saved.proxy,
    bridges,
    bridgeType: type,
    bridgeSource,
  };
  const msg = $("tor-msg");

  if (type !== "auto" && type !== "none" && !bridges) {
    saveTorConfig({ enabled: true, proxy: tor.proxy, bridges: "", bridgeType: type });
    applyTorUi();
    setTorState("error", "Disconnected");
    if (msg) msg.textContent = `Add at least one ${bridgeTypeInfo(type).label} bridge line.`;
    return;
  }

  const textarea = $("tor-bridges");
  if (textarea && type !== "auto" && type !== "none") textarea.value = normalized;
  saveTorConfig({
    enabled: true,
    proxy: tor.proxy,
    bridges: type === "none" ? raw : normalized,
    bridgeType: type,
  });
  applyTorUi();

  const started = Date.now();
  setTorState("connecting", "Connecting…");
  if (msg) {
    msg.textContent = tor.bridges ? "Starting Tor with bridges…" : "Starting Tor…";
  }

  try {
    const res = await fetch(`${torBase()}/tor/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        proxy: tor.proxy,
        bridges: tor.bridges,
        bridgeSource: tor.bridgeSource,
      }),
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (run !== torCheckRun) return;
    const startMissing = res.status === 404 || res.status === 405 || res.status === 501;
    if (!startMissing && (!res.ok || data.running === false)) {
      await markTorDisconnected(torStartError(data), run);
      return;
    }
    if (startMissing) {
      // Older guard builds can only report status; just use Tor if it is up.
      const first = await fetchTorStatus(tor);
      if (run !== torCheckRun) return;
      if (!first.reachable) {
        await markTorDisconnected(
          "Onionize is disconnected — Tor does not seem to be running.",
          run
        );
        return;
      }
    }
    const ready = await waitForTor(run, tor, Date.now() + 60000);
    if (!ready || run !== torCheckRun) return;
    if (!ready.reachable) {
      await markTorDisconnected(
        "Tor did not start. Check the bridge lines and try again.",
        run
      );
      return;
    }
    if (!torIsReady(ready)) {
      await markTorDisconnected(
        tor.bridgeSource === "builtin"
          ? "Tor could not connect using the built-in bridges. Try another type or a custom line."
          : "Tor could not connect. If your network is filtered, add a bridge line and try again.",
        run
      );
      return;
    }
    await markTorConnected(run, tor, started);
    if (run !== torCheckRun) return;
    await loadTorRelays();
  } catch {
    // The helper (guard) is what starts Tor; if it is offline, say so instead
    // of blaming Tor itself.
    let helperReachable = false;
    try {
      await fetchTorStatus(tor);
      helperReachable = true;
    } catch {
      helperReachable = false;
    }
    await markTorDisconnected(
      helperReachable
        ? "The local Onionize helper could not start Tor. Restart AnonGPT and try again."
        : "The local Onionize helper is not running. Restart AnonGPT and try again.",
      run
    );
  }
}

/** Render the current Tor circuits as an Archweb pretty2 table. */
async function loadTorRelays() {
  const tbody = $("tor-relay-table")?.querySelector("tbody");
  if (!tbody) return;

  const setNote = (text) => {
    tbody.replaceChildren();
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.textContent = text;
    tr.appendChild(td);
    tbody.appendChild(tr);
  };

  setNote("Loading onion circuits…");

  try {
    const base = loadGuardUrl().replace(/\/+$/, "");
    const res = await fetch(`${base}/tor/relays`, { cache: "no-store" });
    const data = await res.json();
    if (!data.available) {
      setNote("Relay details are unavailable.");
      return;
    }
    const circuits = (data.circuits || []).filter(
      (c) =>
        (c.relays?.length || c.path?.length || 0) > 0 &&
        !/IS_INTERNAL|ONEHOP_TUNNEL/.test(c.buildFlags || "")
    );
    if (!circuits.length) {
      setNote("No live onion circuits yet. Send a message with Onionize on to build one.");
      return;
    }

    tbody.replaceChildren();

    const relayCell = (list) => {
      const td = document.createElement("td");
      const relays = (list || []).filter(Boolean);
      if (!relays.length) {
        td.textContent = "—";
        return td;
      }
      relays.forEach((relay, index) => {
        if (index) td.appendChild(document.createTextNode(" → "));
        const cc = (relay.country || "").toLowerCase();
        if (cc) {
          const flag = document.createElement("img");
          flag.className = "relay-flag";
          flag.src = `./vendor/flags/${cc}.png`;
          flag.alt = cc.toUpperCase();
          flag.title = `${relay.name || "relay"} · ${cc.toUpperCase()}`;
          flag.addEventListener("error", () => flag.remove());
          td.appendChild(flag);
        }
        const name = document.createElement("span");
        name.textContent = relay.name || "—";
        if (relay.fingerprint) name.title = relay.fingerprint;
        td.appendChild(name);
      });
      return td;
    };

    for (const c of circuits) {
      const tr = document.createElement("tr");
      const relayList = c.relays?.length
        ? c.relays
        : (c.path || []).map((name) => ({ name }));
      tr.appendChild(document.createElement("td")).textContent = c.id;
      tr.appendChild(document.createElement("td")).textContent = c.status;
      tr.appendChild(relayCell(relayList.slice(0, 1)));
      tr.appendChild(relayCell(relayList.length > 2 ? relayList.slice(1, -1) : []));
      tr.appendChild(relayCell(relayList.length > 1 ? relayList.slice(-1) : []));
      tr.appendChild(document.createElement("td")).textContent = (c.purpose || "")
        .toLowerCase()
        .replace(/_/g, " ");
      tbody.appendChild(tr);
    }
  } catch {
    setNote("Relay details are unavailable.");
  }
}

function toggleTorFromHeader() {
  const tor = loadTorConfig();
  const type = applyBridgeTypeUi($("tor-bridge-type")?.value || tor.bridgeType);
  const enabled = !tor.enabled;
  saveTorConfig({
    enabled,
    proxy: tor.proxy,
    bridges: $("tor-bridges")?.value.trim() || tor.bridges,
    bridgeType: type,
  });
  applyTorUi();
  if (enabled) {
    startTorConnection();
  } else {
    torCheckRun += 1;
    setTorState("off", "Disconnected");
    const msg = $("tor-msg");
    if (msg) {
      msg.textContent =
        "Onionize is off — requests go directly from this browser to your LLM provider.";
    }
  }
}

function openSettingsPage() {
  $("app-shell").hidden = true;
  $("settings-page").hidden = false;
  applyTorUi();
  if (loadTorConfig().enabled) loadTorRelays();
  refreshTrainStatus().catch(() => {});
}

function closeSettingsPage() {
  const page = $("settings-page");
  if (!page || page.hidden) return;
  page.hidden = true;
  $("app-shell").hidden = false;
}

function initTorControl() {
  const tor = applyTorUi();
  if (tor.enabled) startTorConnection();
  else setTorState("off", "Disconnected");
}

$("settings-back")?.addEventListener("click", closeSettingsPage);
$("tor-toggle")?.addEventListener("click", toggleTorFromHeader);
$("tor-refresh")?.addEventListener("click", () => {
  if (loadTorConfig().enabled) startTorConnection();
  else checkTorStatus();
});
$("tor-proxy")?.addEventListener("change", () => {
  const tor = loadTorConfig();
  saveTorConfig({
    enabled: tor.enabled,
    proxy: $("tor-proxy")?.value.trim() || tor.proxy,
    bridges: $("tor-bridges")?.value.trim() || tor.bridges,
    bridgeType: tor.bridgeType,
  });
  applyTorUi();
  if (loadTorConfig().enabled) startTorConnection();
  else checkTorStatus();
});
$("tor-bridges")?.addEventListener("change", () => {
  const tor = loadTorConfig();
  saveTorConfig({
    enabled: tor.enabled,
    proxy: tor.proxy,
    bridges: $("tor-bridges")?.value.trim() || "",
    bridgeType: tor.bridgeType,
  });
  if (tor.enabled) startTorConnection();
});
$("tor-bridge-type")?.addEventListener("change", () => {
  const tor = loadTorConfig();
  const type = applyBridgeTypeUi($("tor-bridge-type")?.value);
  const textarea = $("tor-bridges");
  if (textarea && type !== "auto" && type !== "none") {
    textarea.value = normalizeBridgeLines(textarea.value, type);
  }
  saveTorConfig({
    enabled: tor.enabled,
    proxy: tor.proxy,
    bridges: textarea?.value.trim() || "",
    bridgeType: type,
  });
  if (tor.enabled) startTorConnection();
});

function resetKeyForm() {
  editingKeyId = null;
  $("llm-key-id").value = "";
  $("llm-form-title").textContent = "Add a key";
  $("llm-label").value = "";
  $("llm-provider").value = "custom";
  $("llm-base-url").value = "";
  $("llm-api-key").value = "";
  $("llm-api-key").placeholder = "your-api-key";
  $("llm-model").value = "";
  $("llm-msg").textContent = "";
}

function editKey(id) {
  const k = loadLlmKeys().find((x) => x.id === id);
  if (!k) return;
  editingKeyId = id;
  $("llm-key-id").value = id;
  $("llm-form-title").textContent = "Edit key";
  $("llm-label").value = k.label || "";
  $("llm-provider").value = k.provider || "custom";
  $("llm-base-url").value = k.baseUrl || "";
  $("llm-api-key").value = k.apiKey || "";
  $("llm-model").value = k.model || "";
  $("llm-msg").textContent = "";
}

async function refreshLlm() {
  llm = await initLlmPlatform();
  policy = llm.policy || policy;
  const banner = $("config-banner");
  if (banner) banner.hidden = true;   // no "no key" banner
  await probeGuard();
  configureTrainer();
  refreshTrainStatus().catch(() => {});
  updateMeta();
  renderLlmKeyList();
}

async function useKey(id) {
  setActiveLlmKey(id);
  await refreshLlm();
  $("llm-msg").textContent = `Active key switched.`;
}

async function deleteKey(id) {
  removeLlmKey(id);
  if (editingKeyId === id) resetKeyForm();
  await refreshLlm();
}

function applyProviderPreset(name) {
  const preset = PROVIDER_PRESETS[name];
  if (!preset) return;
  // Only auto-fill empty fields so we never clobber a user's typed values.
  if (!$("llm-base-url").value.trim()) $("llm-base-url").value = preset.baseUrl;
  if (!$("llm-model").value.trim() && preset.model) $("llm-model").value = preset.model;
  $("llm-api-key").placeholder = preset.keyPlaceholder || "your-api-key";
  $("llm-msg").textContent = preset.help || "";
}

function readLlmForm() {
  return {
    id: $("llm-key-id").value || undefined,
    label: $("llm-label").value.trim(),
    provider: $("llm-provider").value || "custom",
    baseUrl: $("llm-base-url").value.trim(),
    apiKey: $("llm-api-key").value,
    model: $("llm-model").value.trim(),
  };
}

$("open-pdf-lib")?.addEventListener("click", () => openVaultDialog());
$("pdf-lib-refresh")?.addEventListener("click", () => {
  renderPdfLibrary().catch((err) => setPdfLibMessage(`Refresh failed: ${err?.message || err}`, true));
});
$("pdf-lib-upload")?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  if (!isPdfFile(file)) {
    setPdfLibMessage("Choose a PDF file.", true);
    return;
  }
  handlePdfUpload(file, { attach: false });
});

$("pdf-redactor-url")?.addEventListener("change", () => {
  savePdfRedactorUrl($("pdf-redactor-url").value.trim());
  pdfRedactorUrl = loadPdfRedactorUrl();
  $("llm-msg").textContent = `PDF Redactor URL saved: ${pdfRedactorUrl}`;
});

$("llm-provider")?.addEventListener("change", (e) => applyProviderPreset(e.target.value));
$("llm-add-key")?.addEventListener("click", () => resetKeyForm());
$("llm-test")?.addEventListener("click", async () => {
  const btn = $("llm-test");
  btn.disabled = true;
  $("llm-msg").textContent = "Testing connection…";
  const res = await testLlmConnection(readLlmForm());
  $("llm-msg").textContent = `${res.ok ? "OK" : "FAILED"} ${res.message}`;
  btn.disabled = false;
});
async function saveLlmForm(form) {
  const saved = form.id ? updateLlmKey(form.id, form) : addLlmKey(form);
  // keep label fallback
  saveGuardUrl($("llm-guard-url").value.trim());
  guardUrl = loadGuardUrl();
  if ($("pdf-redactor-url")) {
    savePdfRedactorUrl($("pdf-redactor-url").value.trim());
    pdfRedactorUrl = loadPdfRedactorUrl();
  }
  setActiveLlmKey(saved.id);
  editingKeyId = null;
  await refreshLlm();
  $("llm-msg").textContent = `Saved "${saved.label || saved.provider}". Stored only in this browser.`;
  resetKeyForm();
  return saved;
}

$("llm-save")?.addEventListener("click", () => saveLlmForm(readLlmForm()));

$("llm-curl-import")?.addEventListener("click", async () => {
  const msg = $("llm-curl-msg");
  const parsed = parseCurlConfig($("llm-curl-input")?.value);
  if (!parsed || !parsed.baseUrl || !parsed.model || !parsed.apiKey) {
    msg.textContent = "Could not find an endpoint URL, Bearer key, and model in that curl command.";
    return;
  }
  resetKeyForm();
  $("llm-label").value = parsed.label || "Groq";
  $("llm-provider").value = parsed.provider;
  $("llm-base-url").value = parsed.baseUrl;
  $("llm-api-key").value = parsed.apiKey;
  $("llm-model").value = parsed.model;
  applyProviderPreset(parsed.provider);
  const saved = await saveLlmForm(readLlmForm());
  msg.textContent = `Imported ${saved.provider} · ${saved.model} as active key. Stored only in this browser.`;
  if ($("llm-curl-input")) $("llm-curl-input").value = "";
});

// ---------- Bootstrap ----------
async function boot() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  if (!notes.length) {
    addNote({
      title: "Welcome to AnonGPT",
      messages: [
        {
          id: newId(),
          role: "assistant",
          text: WELCOME_TEXT,
          created: Date.now(),
        },
      ],
    });
  }

  nanoInfo = await checkOnDeviceAvailability();
  autoResizeInput();
  initTorControl();

  if (!trainingQueue.isSupported()) trainingQueue.setEnabled(false);
  trainingQueue.onQueueChange((stats) => renderQueueStats(stats));
  try {
    await trainingQueue.recoverStuck();
    await trainingQueue.requestPersistentStorage();
  } catch {
    // IndexedDB blocked/private mode: the queue stays unavailable, app still works.
  }
  updateCorrectionsCount();
  llm = await initLlmPlatform();
  guardUrl = llm.guardUrl || guardUrl;
  pdfRedactorUrl = llm.pdfRedactorUrl || pdfRedactorUrl;
  policy = llm.policy || policy;

  const banner = $("config-banner");
  if (banner) banner.hidden = true;   // no "no key" banner

  await probeGuard();
  configureTrainer();
  refreshTrainStatus().catch(() => {});
  updateCorrectionsCount();
  const sorted = [...notes].sort((a, b) => b.updated - a.updated);
  await selectNote(sorted[0]);
}

boot();
export { routeFor };
