/**
 * Local redacted-PDF library (IndexedDB). Stores only redacted PDFs.
 * Nothing is uploaded anywhere by this module.
 */

const DB_NAME = "anongpt.pdf.library";
const DB_VERSION = 1;
const STORE = "pdfs";

let dbPromise = null;

function getIndexedDB() {
  return typeof indexedDB !== "undefined" ? indexedDB : null;
}

export function isSupported() {
  return Boolean(getIndexedDB());
}

function newId() {
  if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
  return `pdf_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function openDb() {
  if (dbPromise) return dbPromise;
  const idb = getIndexedDB();
  if (!idb) return Promise.reject(new Error("IndexedDB is not available"));
  dbPromise = new Promise((resolve, reject) => {
    const req = idb.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        const store = db.createObjectStore(STORE, { keyPath: "id" });
        store.createIndex("createdAt", "createdAt");
        store.createIndex("name", "name");
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    req.onerror = () => {
      dbPromise = null;
      reject(req.error || new Error("Failed to open PDF library"));
    };
  });
  return dbPromise;
}

function reqToPromise(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function txDone(tx) {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error("Transaction aborted"));
  });
}

export async function saveRedactedPdf({ name, blob, originalName, text = "", meta = {} }) {
  const db = await openDb();
  const item = {
    id: newId(),
    name: String(name || "redacted.pdf"),
    originalName: String(originalName || name || "document.pdf"),
    mimeType: "application/pdf",
    size: Number(blob?.size) || 0,
    createdAt: Date.now(),
    redacted: true,
    text: String(text || ""),
    meta: {
      redactions: meta.redactions ?? null,
      labels: meta.labels ?? [],
      warnings: meta.warnings ?? null,
    },
    blob,
  };
  const tx = db.transaction([STORE], "readwrite");
  tx.objectStore(STORE).put(item);
  await txDone(tx);
  return { ...item, blob: undefined };
}

export async function listRedactedPdfs() {
  const db = await openDb();
  const tx = db.transaction([STORE], "readonly");
  const items = (await reqToPromise(tx.objectStore(STORE).getAll())) || [];
  await txDone(tx);
  return items
    .map(({ blob, ...rest }) => rest)
    .sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
}

export async function getRedactedPdf(id) {
  const db = await openDb();
  const tx = db.transaction([STORE], "readonly");
  const item = await reqToPromise(tx.objectStore(STORE).get(id));
  await txDone(tx);
  return item || null;
}

export async function deleteRedactedPdf(id) {
  const db = await openDb();
  const tx = db.transaction([STORE], "readwrite");
  tx.objectStore(STORE).delete(id);
  await txDone(tx);
}

export async function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma === -1 ? result : result.slice(comma + 1));
    };
    reader.onerror = () => reject(reader.error || new Error("Could not read PDF"));
    reader.readAsDataURL(blob);
  });
}

export function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}
