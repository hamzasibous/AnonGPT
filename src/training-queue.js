/**
 * Unbounded, on-device FIFO of custom-edited images for one-at-a-time SAM 3
 * fine-tuning.
 *
 * Design goals (exactly the requested shape):
 *  - NO app-level size limit. The queue grows until browser storage is full.
 *  - ONLY images that received a custom edit are enqueued. Unedited detections
 *    are never stored. Reverting an image removes its still-pending sample.
 *  - ONE image is read / trained / written at a time (batchSize = 1,
 *    concurrency = 1). Image bytes live in IndexedDB, never in an in-memory
 *    list, so a large queue does not grow RAM.
 *  - Append-only FIFO order: oldest pending sample is claimed first.
 *
 * Storage layout (IndexedDB `secdoc.sam3.training`):
 *   samples  keyPath=sampleId   (metadata + ground-truth regions + edit log)
 *   images   keyPath=sha256     (original image Blob, content-addressed once)
 *   masks    keyPath=maskId     (optional PNG masks, generated lazily)
 *
 * Privacy invariants:
 *  - local-only; nothing is uploaded by this module.
 *  - Private notes are excluded by default (`setIncludePrivate(true)` to opt in).
 *  - no raw text is stored; only geometry, labels, provenance, and the image
 *    bytes the user explicitly corrected.
 */

const DB_NAME = "secdoc.sam3.training";
const DB_VERSION = 1;
const STORE_SAMPLES = "samples";
const STORE_IMAGES = "images";
const STORE_MASKS = "masks";
const SAMPLE_SCHEMA_VERSION = 3;
const STUCK_MS = 5 * 60 * 1000;

let dbPromise = null;
let writeChain = Promise.resolve();
let includePrivate = false;
let enabled = true;
let busy = false;
const listeners = new Set();

function getIndexedDB() {
  return typeof indexedDB !== "undefined" ? indexedDB : null;
}

export function isSupported() {
  return Boolean(getIndexedDB());
}

function newId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
  return `sample_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function emit() {
  if (!listeners.size) return;
  getStats()
    .then((stats) => {
      for (const fn of listeners) {
        try {
          fn(stats);
        } catch {
          // listeners must never break the queue
        }
      }
    })
    .catch(() => {});
}

export function onQueueChange(fn) {
  if (typeof fn !== "function") return () => {};
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function setEnabled(value) {
  enabled = Boolean(value);
}

export function isEnabled() {
  return enabled;
}

export function setIncludePrivate(value) {
  includePrivate = Boolean(value);
}

export function isIncludePrivate() {
  return includePrivate;
}

function openDb() {
  if (dbPromise) return dbPromise;
  const idb = getIndexedDB();
  if (!idb) return Promise.reject(new Error("IndexedDB is not available on this device"));

  dbPromise = new Promise((resolve, reject) => {
    const req = idb.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_SAMPLES)) {
        const samples = db.createObjectStore(STORE_SAMPLES, { keyPath: "sampleId" });
        samples.createIndex("status", "status");
        samples.createIndex("createdAt", "createdAt");
        samples.createIndex("status_createdAt", ["status", "createdAt"]);
        samples.createIndex("key_status", ["key", "status"]);
        samples.createIndex("imageSha256", "image.sha256");
      }
      if (!db.objectStoreNames.contains(STORE_IMAGES)) {
        db.createObjectStore(STORE_IMAGES, { keyPath: "sha256" });
      }
      if (!db.objectStoreNames.contains(STORE_MASKS)) {
        const masks = db.createObjectStore(STORE_MASKS, { keyPath: "maskId" });
        masks.createIndex("sampleId", "sampleId");
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    req.onerror = () => {
      dbPromise = null;
      reject(req.error || new Error("Failed to open IndexedDB"));
    };
    req.onblocked = () => {
      // Another tab is holding an old version open. Keep waiting.
    };
  });

  return dbPromise;
}

function requestToPromise(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function txDone(tx) {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error("IndexedDB transaction aborted"));
  });
}

function serialized(fn) {
  const run = writeChain.then(fn, fn);
  writeChain = run.catch(() => {});
  return run;
}

function pendingRange() {
  return IDBKeyRange.bound(
    ["pending", -Number.MAX_SAFE_INTEGER],
    ["pending", Number.MAX_SAFE_INTEGER]
  );
}

/** Decode a base64 / data-URL string into a Blob (one image at a time). */
export function base64ToBlob(base64, mimeType = "application/octet-stream") {
  const text = String(base64 || "");
  const comma = text.indexOf(",");
  const raw = text.startsWith("data:") && comma !== -1 ? text.slice(comma + 1) : text;
  const bin = atob(raw.trim());
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return { blob: new Blob([bytes], { type: mimeType }), bytes: bytes.length };
}

export async function sha256Blob(blob) {
  if (!blob || typeof crypto === "undefined" || !crypto.subtle) return null;
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function hasCustomEdits(record) {
  return Boolean(
    record &&
      ((Array.isArray(record.manualBoxes) && record.manualBoxes.length > 0) ||
        (Array.isArray(record.rejectedIds) && record.rejectedIds.length > 0))
  );
}

function publicSample(sample) {
  if (!sample) return null;
  const image = sample.image || {};
  return {
    ...sample,
    image: {
      sha256: image.sha256 || null,
      mimeType: image.mimeType || null,
      width: Number(image.width) || 0,
      height: Number(image.height) || 0,
      bytes: Number(image.bytes) || 0,
      blobRef: image.sha256 ? `images/${image.sha256}` : null,
    },
  };
}

async function removePendingByKeyUnsafe(key) {
  const db = await openDb();
  // Look up and delete inside one read-write transaction so a sample already
  // claimed by the trainer (`processing`) is never removed from under it.
  const tx = db.transaction([STORE_SAMPLES, STORE_IMAGES], "readwrite");
  const samples = tx.objectStore(STORE_SAMPLES);
  const images = tx.objectStore(STORE_IMAGES);
  const pending = await requestToPromise(
    samples.index("key_status").getAll(IDBKeyRange.only([key, "pending"]))
  );
  const existing = pending[0];
  if (!existing) {
    await txDone(tx);
    return false;
  }
  samples.delete(existing.sampleId);
  const hash = existing.image?.sha256;
  if (hash) {
    const remaining = await requestToPromise(
      samples.index("imageSha256").count(IDBKeyRange.only(hash))
    );
    if (remaining === 0) images.delete(hash);
  }
  await txDone(tx);
  emit();
  return true;
}

/**
 * Remove a still-pending sample for an image (e.g. the user reverted every
 * custom edit). A sample already processing/done is left untouched.
 */
export function removePendingByKey(key) {
  if (!enabled) return Promise.resolve(false);
  return serialized(() => removePendingByKeyUnsafe(key));
}

function sanitizeResult(result) {
  if (!result || typeof result !== "object") return null;
  const out = {};
  for (const key of ["ok", "trained", "step", "loss", "lr", "modelVersion", "message"]) {
    const value = result[key];
    if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
      out[key] = value;
    }
  }
  return Object.keys(out).length ? out : null;
}

/**
 * Append (or, for the same still-pending image, update) one custom-edited
 * image. This is the ONLY way data enters the FIFO.
 *
 * @param {object} input
 * @param {string} input.key        stable per-note-image key (dedupe while pending)
 * @param {object} input.record     output of corrections.buildCorrectionRecord()
 * @param {{blob: Blob, mimeType?: string, width?: number, height?: number, bytes?: number, sha256?: string}} input.image
 * @param {string} [input.action]
 * @param {object|null} [input.edit]
 * @param {object} [input.source]
 * @param {object} [input.provenance]
 */
export function enqueueEdit(input = {}) {
  return serialized(async () => {
    if (!enabled) return { queued: false, reason: "disabled" };

    const record = input.record || {};
    if (record.privateNote && !includePrivate) {
      return { queued: false, reason: "private" };
    }
    if (!hasCustomEdits(record)) {
      // No custom edit left (e.g. revert / remove last manual box): drop the
      // pending copy so the FIFO only contains custom-edited images.
      const removed = await removePendingByKeyUnsafe(input.key);
      return { queued: false, reason: "no-custom-edit", removed };
    }
    if (!input.image || !input.image.blob) {
      return { queued: false, reason: "no-image" };
    }

    const now = Date.now();
    const sha = input.image.sha256 || (await sha256Blob(input.image.blob)) || `unhashed-${newId()}`;
    const rejected = (record.predicted || []).filter((r) =>
      (record.rejectedIds || []).map(String).includes(String(r.id))
    );

    const db = await openDb();
    // The pending lookup and the write share one read-write transaction, so the
    // trainer cannot claim the same sample between them (and vice versa).
    const tx = db.transaction([STORE_SAMPLES, STORE_IMAGES], "readwrite");
    const samples = tx.objectStore(STORE_SAMPLES);
    const pending = await requestToPromise(
      samples.index("key_status").getAll(IDBKeyRange.only([input.key, "pending"]))
    );
    const existing = pending[0] || null;
    const sampleId = existing?.sampleId || newId();
    const createdAt = existing?.createdAt || now;

    const edits = Array.isArray(existing?.edits) ? existing.edits.slice() : [];
    edits.push({ action: input.action || "edit", ts: now, edit: input.edit ?? null });

    const sample = {
      schemaVersion: SAMPLE_SCHEMA_VERSION,
      sampleId,
      key: input.key,
      createdAt,
      updatedAt: now,
      status: "pending",
      attempts: existing?.attempts || 0,
      lastError: null,
      processedAt: null,
      result: existing?.result ?? null,
      image: {
        sha256: sha,
        mimeType: input.image.mimeType || record.mimeType || null,
        width: Number(input.image.width ?? record.imageWidth) || 0,
        height: Number(input.image.height ?? record.imageHeight) || 0,
        bytes: Number(input.image.bytes) || 0,
      },
      prediction: record.predicted || [],
      groundTruth: record.corrected || [],
      manual: record.manualBoxes || [],
      rejected: rejected.map((r) => ({ ...r, reason: "false-positive" })),
      counts: {
        predicted: (record.predicted || []).length,
        groundTruth: (record.corrected || []).length,
        manual: (record.manualBoxes || []).length,
        rejected: (record.rejectedIds || []).length,
      },
      settings: {
        mode: record.mode || null,
        blurStrength: record.blurStrength ?? null,
        prompts: record.prompts || [],
      },
      source: input.source || { engine: record.engine || "none", model: record.engine || "none" },
      provenance: input.provenance || {
        docId: record.docId ?? null,
        docName: record.docName ?? null,
        imageIndex: record.imageIndex ?? null,
        imageName: record.imageName ?? null,
        privateNote: Boolean(record.privateNote),
      },
      privateNote: Boolean(record.privateNote),
      edits,
    };

    // Content-addressed: write the image bytes once per unique image.
    const images = tx.objectStore(STORE_IMAGES);
    const existingImage = await requestToPromise(images.get(sha));
    if (!existingImage) {
      images.put({
        sha256: sha,
        blob: input.image.blob,
        mimeType: sample.image.mimeType,
        width: sample.image.width,
        height: sample.image.height,
        bytes: sample.image.bytes,
        createdAt: now,
      });
    }
    samples.put(sample);
    await txDone(tx);
    emit();
    return { queued: true, updated: Boolean(existing), sampleId, imageSha256: sha };
  });
}

/** Counts per status. Cheap: index counts, no image blobs are read. */
export async function getStats() {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readonly");
  const store = tx.objectStore(STORE_SAMPLES);
  const statusIndex = store.index("status");
  const [total, pending, processing, done, error, oldest] = await Promise.all([
    requestToPromise(store.count()),
    requestToPromise(statusIndex.count(IDBKeyRange.only("pending"))),
    requestToPromise(statusIndex.count(IDBKeyRange.only("processing"))),
    requestToPromise(statusIndex.count(IDBKeyRange.only("done"))),
    requestToPromise(statusIndex.count(IDBKeyRange.only("error"))),
    new Promise((resolve, reject) => {
      const req = store.index("status_createdAt").openCursor(pendingRange(), "next");
      req.onsuccess = () => resolve(req.result ? req.result.value : null);
      req.onerror = () => reject(req.error);
    }),
  ]);
  await txDone(tx);
  return {
    total,
    pending,
    processing,
    done,
    error,
    oldestPendingAt: oldest?.createdAt || null,
    oldestPendingSampleId: oldest?.sampleId || null,
  };
}

/** Oldest pending sample metadata, without touching its image bytes. */
export async function peek() {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readonly");
  const sample = await new Promise((resolve, reject) => {
    const req = tx
      .objectStore(STORE_SAMPLES)
      .index("status_createdAt")
      .openCursor(pendingRange(), "next");
    req.onsuccess = () => resolve(req.result ? req.result.value : null);
    req.onerror = () => reject(req.error);
  });
  await txDone(tx);
  return publicSample(sample);
}

/** Metadata listing (never includes image bytes). */
export async function listSamples({ status = null, limit = 100, offset = 0 } = {}) {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readonly");
  const store = tx.objectStore(STORE_SAMPLES);
  const source = status ? store.index("status") : store;
  const out = [];
  await new Promise((resolve, reject) => {
    const req = source.openCursor(status ? IDBKeyRange.only(status) : null, "next");
    let skipped = 0;
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor || out.length >= limit) {
        resolve();
        return;
      }
      if (skipped < offset) {
        skipped += 1;
        cursor.continue();
        return;
      }
      out.push(publicSample(cursor.value));
      cursor.continue();
    };
    req.onerror = () => reject(req.error);
  });
  await txDone(tx);
  return out;
}

/** Read exactly one sample + its image Blob. */
export async function getSampleImage(sampleId) {
  const db = await openDb();
  const tx = db.transaction([STORE_SAMPLES, STORE_IMAGES], "readonly");
  const sample = await requestToPromise(tx.objectStore(STORE_SAMPLES).get(sampleId));
  if (!sample) {
    await txDone(tx);
    return null;
  }
  const image = await requestToPromise(tx.objectStore(STORE_IMAGES).get(sample.image?.sha256));
  await txDone(tx);
  return { sample: publicSample(sample), imageBlob: image?.blob || null };
}

async function claimOldestPending() {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readwrite");
  const samples = tx.objectStore(STORE_SAMPLES);
  const claimed = await new Promise((resolve, reject) => {
    const req = samples.index("status_createdAt").openCursor(pendingRange(), "next");
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) {
        resolve(null);
        return;
      }
      const sample = cursor.value;
      sample.status = "processing";
      sample.updatedAt = Date.now();
      sample.attempts = (sample.attempts || 0) + 1;
      cursor.update(sample);
      resolve(sample);
    };
    req.onerror = () => reject(req.error);
  });
  await txDone(tx);
  return claimed;
}

async function claimPendingByKey(key) {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readwrite");
  const samples = tx.objectStore(STORE_SAMPLES);
  const claimed = await new Promise((resolve, reject) => {
    const req = samples.index("key_status").openCursor(IDBKeyRange.only([key, "pending"]), "next");
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) {
        resolve(null);
        return;
      }
      const sample = cursor.value;
      sample.status = "processing";
      sample.updatedAt = Date.now();
      sample.attempts = (sample.attempts || 0) + 1;
      cursor.update(sample);
      resolve(sample);
    };
    req.onerror = () => reject(req.error);
  });
  await txDone(tx);
  return claimed;
}

async function finishSample(sampleId, patch) {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readwrite");
  const store = tx.objectStore(STORE_SAMPLES);
  const current = await requestToPromise(store.get(sampleId));
  if (current) {
    store.put({ ...current, ...patch, updatedAt: Date.now() });
  }
  await txDone(tx);
  emit();
}

/**
 * Render a white-on-black PNG mask from the corrected rectangles.
 * Generated lazily, one image at a time, only when a trainer asks for it.
 */
export async function rasterizeMaskBlob(sample) {
  const width = Number(sample?.image?.width) || 0;
  const height = Number(sample?.image?.height) || 0;
  if (!width || !height) return null;
  const boxes = (sample.groundTruth || []).map((r) => r.normBox).filter(Boolean);
  if (!boxes.length) return null;

  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#fff";
    for (const b of boxes) {
      ctx.fillRect(
        b[0] * width,
        b[1] * height,
        Math.max(1, (b[2] - b[0]) * width),
        Math.max(1, (b[3] - b[1]) * height)
      );
    }
    return await canvas.convertToBlob({ type: "image/png" });
  }
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#fff";
    for (const b of boxes) {
      ctx.fillRect(
        b[0] * width,
        b[1] * height,
        Math.max(1, (b[2] - b[0]) * width),
        Math.max(1, (b[3] - b[1]) * height)
      );
    }
    return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob), "image/png"));
  }
  return null;
}

async function processClaimed(claimFn, trainer, { withMask = false } = {}) {
  if (typeof trainer !== "function") return { processed: false, reason: "no-trainer" };
  if (busy) return { processed: false, reason: "busy" };
  busy = true;

  let claimed = null;
  try {
    claimed = await claimFn();
    if (!claimed) return { processed: false, reason: "empty" };

    const db = await openDb();
    const tx = db.transaction(STORE_IMAGES, "readonly");
    const image = await requestToPromise(tx.objectStore(STORE_IMAGES).get(claimed.image?.sha256));
    await txDone(tx);
    if (!image?.blob) {
      await finishSample(claimed.sampleId, {
        status: "error",
        lastError: "image blob missing",
        processedAt: Date.now(),
      });
      return { processed: false, reason: "missing-image", sampleId: claimed.sampleId, status: "error" };
    }

    let maskBlob = null;
    if (withMask) {
      try {
        maskBlob = await rasterizeMaskBlob(claimed);
      } catch {
        maskBlob = null;
      }
    }

    let result;
    try {
      result = await trainer({
        sample: publicSample(claimed),
        imageBlob: image.blob,
        maskBlob,
        maskRects: (claimed.groundTruth || []).map((r) => ({
          label: r.label,
          normBox: r.normBox,
          box: r.box,
          source: r.source,
        })),
      });
    } catch (err) {
      const message = err && err.message ? String(err.message) : String(err);
      await finishSample(claimed.sampleId, {
        status: "error",
        lastError: message.slice(0, 1000),
        processedAt: Date.now(),
      });
      return {
        processed: false,
        reason: "trainer-error",
        sampleId: claimed.sampleId,
        status: "error",
        error: message,
      };
    }

    if (result && result.ok === false) {
      const message = result.error || result.message || "trainer reported failure";
      await finishSample(claimed.sampleId, {
        status: "error",
        lastError: String(message).slice(0, 1000),
        processedAt: Date.now(),
        result: sanitizeResult(result),
      });
      return {
        processed: false,
        reason: "trainer-error",
        sampleId: claimed.sampleId,
        status: "error",
        error: String(message),
      };
    }

    await finishSample(claimed.sampleId, {
      status: "done",
      lastError: null,
      processedAt: Date.now(),
      result: sanitizeResult(result),
    });
    return { processed: true, sampleId: claimed.sampleId, status: "done", result: sanitizeResult(result) };
  } catch (err) {
    if (claimed) {
      await finishSample(claimed.sampleId, {
        status: "error",
        lastError: (err && err.message ? err.message : String(err)).slice(0, 1000),
        processedAt: Date.now(),
      }).catch(() => {});
    }
    return {
      processed: false,
      reason: "error",
      sampleId: claimed?.sampleId || null,
      status: "error",
      error: err && err.message ? err.message : String(err),
    };
  } finally {
    claimed = null;
    // `image` / `maskBlob` go out of scope here; nothing is retained.
    busy = false;
  }
}

/**
 * Claim and process exactly ONE image. Backpressure: a second call returns
 * `{processed:false, reason:"busy"}` while one image is in flight.
 *
 * `trainer` receives `{sample, imageBlob, maskBlob, maskRects}` and may return
 * metadata (`{ok, trained, step, loss, ...}`) or throw. On throw the sample is
 * parked as `error` so a failing image never spins the queue.
 */
export function processOne(trainer, { withMask = false } = {}) {
  return processClaimed(claimOldestPending, trainer, { withMask });
}

/** Claim and process the pending sample matching `key` (one image at a time). */
export function processKey(key, trainer, { withMask = false } = {}) {
  if (!key) return Promise.resolve({ processed: false, reason: "empty" });
  return processClaimed(() => claimPendingByKey(key), trainer, { withMask });
}

/** Process only pending samples whose keys are in `keys`, sequentially. */
export async function processKeys(keys, trainer, { withMask = false, onProgress = null } = {}) {
  const uniqueKeys = [...new Set((Array.isArray(keys) ? keys : []).filter(Boolean))];
  let processed = 0;
  const results = [];
  for (const key of uniqueKeys) {
    let result = await processKey(key, trainer, { withMask });
    while (!result.processed && result.reason === "busy") {
      await nextTick();
      result = await processKey(key, trainer, { withMask });
    }
    results.push(result);
    if (result.processed) {
      processed += 1;
      if (typeof onProgress === "function") {
        try {
          onProgress(result, processed);
        } catch {
          // ignore
        }
      }
    } else if (result.reason === "trainer-error") {
      return { processed, results, stopped: "trainer-error" };
    }
    await nextTick();
  }
  return { processed, results, stopped: "done" };
}

function nextTick() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Drain the FIFO one image at a time. Stops on empty, abort, trainer error or
 * `max` images. Never runs two images concurrently.
 */
export async function processAll(trainer, { signal = null, max = Infinity, withMask = false, onProgress = null } = {}) {
  let processed = 0;
  const results = [];
  while (processed < max) {
    if (signal && signal.aborted) return { processed, results, stopped: "aborted" };
    const result = await processOne(trainer, { withMask });
    results.push(result);
    if (!result.processed) {
      if (result.reason === "busy") {
        await nextTick();
        continue;
      }
      return { processed, results, stopped: result.reason };
    }
    processed += 1;
    if (typeof onProgress === "function") {
      try {
        onProgress(result, processed);
      } catch {
        // ignore
      }
    }
    await nextTick();
  }
  return { processed, results, stopped: "max" };
}

/** Move samples stuck in `processing` (crash/reload) back to `pending`. */
export async function recoverStuck({ olderThanMs = STUCK_MS } = {}) {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readwrite");
  const store = tx.objectStore(STORE_SAMPLES);
  const stale = await requestToPromise(
    store.index("status").getAll(IDBKeyRange.only("processing"))
  );
  const cutoff = Date.now() - olderThanMs;
  let recovered = 0;
  for (const sample of stale) {
    if ((sample.updatedAt || 0) < cutoff) {
      store.put({ ...sample, status: "pending", updatedAt: Date.now() });
      recovered += 1;
    }
  }
  await txDone(tx);
  if (recovered) emit();
  return recovered;
}

/** Move every error sample back to pending (manual retry). */
export async function retryErrors() {
  const db = await openDb();
  const tx = db.transaction(STORE_SAMPLES, "readwrite");
  const store = tx.objectStore(STORE_SAMPLES);
  const failed = await requestToPromise(store.index("status").getAll(IDBKeyRange.only("error")));
  for (const sample of failed) {
    store.put({ ...sample, status: "pending", lastError: null, updatedAt: Date.now() });
  }
  await txDone(tx);
  if (failed.length) emit();
  return failed.length;
}

async function deleteOrphanImages(tx, hashes) {
  const samples = tx.objectStore(STORE_SAMPLES);
  const images = tx.objectStore(STORE_IMAGES);
  for (const hash of hashes) {
    if (!hash) continue;
    const count = await requestToPromise(samples.index("imageSha256").count(IDBKeyRange.only(hash)));
    if (count === 0) images.delete(hash);
  }
}

/** Delete processed/error metadata + their images, keeping pending samples. */
export async function purgeProcessed() {
  const db = await openDb();
  const tx = db.transaction([STORE_SAMPLES, STORE_IMAGES], "readwrite");
  const samples = tx.objectStore(STORE_SAMPLES);
  const finished = [
    ...(await requestToPromise(samples.index("status").getAll(IDBKeyRange.only("done")))),
    ...(await requestToPromise(samples.index("status").getAll(IDBKeyRange.only("error")))),
  ];
  const hashes = new Set(finished.map((s) => s.image?.sha256).filter(Boolean));
  for (const sample of finished) samples.delete(sample.sampleId);
  await deleteOrphanImages(tx, hashes);
  await txDone(tx);
  emit();
  return finished.length;
}

/** Wipe the whole FIFO (samples + images + masks). */
export async function clearQueue() {
  const db = await openDb();
  const tx = db.transaction([STORE_SAMPLES, STORE_IMAGES, STORE_MASKS], "readwrite");
  tx.objectStore(STORE_SAMPLES).clear();
  tx.objectStore(STORE_IMAGES).clear();
  tx.objectStore(STORE_MASKS).clear();
  await txDone(tx);
  emit();
  return true;
}

/** Metadata-only JSONL; image/mask Blobs stay in IndexedDB by reference. */
export async function queueJsonl() {
  const rows = await listSamples({ limit: Number.POSITIVE_INFINITY });
  return rows.map((s) => JSON.stringify(s)).join("\n");
}

export async function queueJson() {
  const rows = await listSamples({ limit: Number.POSITIVE_INFINITY });
  return JSON.stringify(rows, null, 2);
}

export function downloadQueue(filename = `anon-gpt-sam3-queue-${Date.now()}.jsonl`) {
  if (typeof document === "undefined" || typeof Blob === "undefined") return false;
  return queueJsonl().then((text) => {
    const blob = new Blob([text], { type: "application/x-ndjson" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    return true;
  });
}

/** Ask the browser to keep this origin's storage (reduces eviction risk). */
export async function requestPersistentStorage() {
  try {
    if (typeof navigator === "undefined" || !navigator.storage?.persist) return false;
    return await navigator.storage.persist();
  } catch {
    return false;
  }
}

export async function getStorageEstimate() {
  try {
    if (typeof navigator === "undefined" || !navigator.storage?.estimate) return null;
    const { usage = 0, quota = 0 } = await navigator.storage.estimate();
    return { usage, quota, pct: quota ? Math.round((usage / quota) * 1000) / 10 : null };
  } catch {
    return null;
  }
}
