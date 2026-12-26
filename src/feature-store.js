/**
 * In-app store for standalone anon features.
 *
 * "Downloading" a feature installs it INTO the app: the package is fetched
 * from ./features/<id>.zip and kept in this browser's IndexedDB, never saved
 * as a file on disk. Installed features can be listed or removed from Vault.
 *
 * Privacy invariants:
 *  - local-only storage; nothing is uploaded.
 *  - packages are source-only; no keys, chats, or user documents are stored.
 */

const DB_NAME = "anongpt.features.v1";
const DB_VERSION = 1;
const STORE = "features";

let dbPromise = null;

function getIndexedDB() {
  return typeof indexedDB !== "undefined" ? indexedDB : null;
}

export function isSupported() {
  return Boolean(getIndexedDB());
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
        store.createIndex("installedAt", "installedAt");
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    req.onerror = () => {
      dbPromise = null;
      reject(req.error || new Error("Failed to open the feature store"));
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

/**
 * Download a feature package into app storage. Fetches the zip once and keeps
 * its bytes locally so the feature is available offline afterwards.
 */
export async function installFeature({ id, name, url }) {
  if (!id || !url) throw new Error("installFeature needs an id and url");
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${name || id} (HTTP ${res.status})`);
  const bytes = await res.arrayBuffer();
  if (!bytes.byteLength) throw new Error(`${name || id} package was empty`);

  const item = {
    id,
    name: String(name || id),
    url,
    size: bytes.byteLength,
    installedAt: Date.now(),
    bytes,
  };
  const db = await openDb();
  const tx = db.transaction([STORE], "readwrite");
  tx.objectStore(STORE).put(item);
  await txDone(tx);
  return { ...item, bytes: undefined };
}

export async function listInstalledFeatures() {
  const db = await openDb();
  const tx = db.transaction([STORE], "readonly");
  const items = (await reqToPromise(tx.objectStore(STORE).getAll())) || [];
  await txDone(tx);
  return items
    .map(({ bytes, ...rest }) => rest)
    .sort((a, b) => (b.installedAt || 0) - (a.installedAt || 0));
}

export async function getInstalledFeature(id) {
  const db = await openDb();
  const tx = db.transaction([STORE], "readonly");
  const item = await reqToPromise(tx.objectStore(STORE).get(id));
  await txDone(tx);
  return item || null;
}

export async function removeFeature(id) {
  const db = await openDb();
  const tx = db.transaction([STORE], "readwrite");
  tx.objectStore(STORE).delete(id);
  await txDone(tx);
}

export function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}
