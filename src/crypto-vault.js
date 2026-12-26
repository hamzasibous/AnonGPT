/**
 * WebCrypto AES-GCM Vault for Private Notes.
 * Encrypts private note bodies at rest in localStorage using a PBKDF2-derived key.
 * Keys never leave memory and encrypted notes are never synced anywhere.
 */

const SALT_KEY = "pb-vault-salt";
const VERIFIER_KEY = "pb-vault-verifier";
const ITERATIONS = 120000;

function toBase64(bytes) {
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin);
}

function fromBase64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

async function deriveKey(passphrase, saltBytes) {
  const enc = new TextEncoder();
  const baseKey = await crypto.subtle.importKey(
    "raw",
    enc.encode(passphrase),
    "PBKDF2",
    false,
    ["deriveKey"]
  );
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", salt: saltBytes, iterations: ITERATIONS, hash: "SHA-256" },
    baseKey,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"]
  );
}

export function hasVaultConfigured() {
  return Boolean(localStorage.getItem(VERIFIER_KEY));
}

export async function setupOrUnlockVault(passphrase) {
  if (!passphrase || passphrase.length < 4) {
    throw new Error("Passphrase must be at least 4 characters.");
  }

  let saltB64 = localStorage.getItem(SALT_KEY);
  if (!saltB64) {
    const salt = crypto.getRandomValues(new Uint8Array(16));
    saltB64 = toBase64(salt);
    localStorage.setItem(SALT_KEY, saltB64);
  }
  const key = await deriveKey(passphrase, fromBase64(saltB64));
  const verifier = localStorage.getItem(VERIFIER_KEY);

  if (!verifier) {
    const token = await encryptString(key, "PRIVATE_BRIEF_VAULT_OK");
    localStorage.setItem(VERIFIER_KEY, JSON.stringify(token));
    return key;
  }

  try {
    const parsed = JSON.parse(verifier);
    const plain = await decryptString(key, parsed);
    if (plain !== "PRIVATE_BRIEF_VAULT_OK") throw new Error("Invalid passphrase");
    return key;
  } catch {
    throw new Error("Incorrect vault passphrase.");
  }
}

export async function encryptString(key, plaintext) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const encoded = new TextEncoder().encode(plaintext);
  const cipher = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, encoded);
  return {
    iv: toBase64(iv),
    ct: toBase64(new Uint8Array(cipher)),
  };
}

export async function decryptString(key, payload) {
  const iv = fromBase64(payload.iv);
  const ct = fromBase64(payload.ct);
  const plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv }, key, ct);
  return new TextDecoder().decode(plain);
}

export function clearVaultConfig() {
  localStorage.removeItem(SALT_KEY);
  localStorage.removeItem(VERIFIER_KEY);
}
