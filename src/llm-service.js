/**
 * Bring-your-own LLM API service.
 *
 * Replaces Firebase AI Logic entirely. Every cloud inference call goes to an
 * OpenAI-compatible Chat Completions endpoint the user configures:
 *
 *   POST {baseUrl}/chat/completions
 *   Authorization: Bearer {apiKey}
 *   { "model": "...", "messages": [...], "stream": true }
 *
 * MULTIPLE KEYS: the user can store any number of named API keys
 * ({ id, label, provider, baseUrl, apiKey, model }) and switch which one is
 * active. The active key is used for inference.
 *
 * Privacy invariants:
 *  - Keys live ONLY in this browser's localStorage (or Android SharedPreferences).
 *  - A key is sent ONLY to its own endpoint. Never logged, exported, synced,
 *    or sent to any third party. Nothing leaves the device except the request
 *    to the endpoint the user configured for that key.
 *  - Sensitive content is still redacted/blurred locally before any request
 *    (see src/pii.js + src/ai-engine.js); all cloud-capable chats get PII protection.
 */

const KEYS_STORAGE = "anongpt-llm-keys-v1";
const ACTIVE_STORAGE = "anongpt-llm-active-v1";
const LEGACY_STORAGE = "anongpt-llm-config-v1"; // old single-key format; migrated
const GUARD_KEY = "anongpt-guard-url-v1";
const PDF_REDACTOR_KEY = "anongpt-pdf-redactor-url-v1";
const TOR_STORAGE = "anongpt-tor-v1";

export const DEFAULT_GUARD_URL = "http://localhost:8787";
export const DEFAULT_PDF_REDACTOR_URL = "http://127.0.0.1:8000";

/** Tor relay settings. Requests are relayed by the local guard over SOCKS. */
export const DEFAULT_TOR_CONFIG = Object.freeze({
  enabled: false,
  proxy: "socks5h://127.0.0.1:9050",
  bridges: "",
  bridgeType: "auto",
});

/** Local policy defaults (formerly Firebase Remote Config defaults). */
export const DEFAULT_POLICY = {
  long_note_chars: 4000,
  /** Model name for the user's own LLM API. Empty = use the active key's model. */
  cloud_model: "",
  strict_enterprise_mode: false,
  pii_auto_protect: true,
  enable_multimodal_cloud: true,
};

/** Provider presets that pre-fill a key form. All speak OpenAI Chat Completions. */
export const PROVIDER_PRESETS = Object.freeze({
  custom: {
    label: "Custom (OpenAI-compatible)",
    baseUrl: "",
    model: "",
    keyPlaceholder: "your-api-key",
    help: "Any endpoint implementing POST /chat/completions.",
  },
  openai: {
    label: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
    keyPlaceholder: "sk-...",
    help: "https://platform.openai.com/api-keys",
  },
  openrouter: {
    label: "OpenRouter",
    baseUrl: "https://openrouter.ai/api/v1",
    model: "openai/gpt-4o-mini",
    keyPlaceholder: "sk-or-...",
    help: "https://openrouter.ai/keys — one key, hundreds of models.",
  },
  anthropic: {
    label: "Anthropic (OpenAI-compatible)",
    baseUrl: "https://api.anthropic.com/v1",
    model: "claude-sonnet-4-5",
    keyPlaceholder: "sk-ant-...",
    help: "https://docs.anthropic.com/en/api/openai-sdk",
  },
  gemini: {
    label: "Google Gemini (OpenAI-compatible)",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    model: "gemini-2.5-flash",
    keyPlaceholder: "AIza...",
    help: "https://ai.google.dev/gemini-api/docs/openai",
  },
  groq: {
    label: "Groq",
    baseUrl: "https://api.groq.com/openai/v1",
    model: "openai/gpt-oss-120b",
    keyPlaceholder: "gsk_...",
    help: "https://console.groq.com/keys",
  },
  together: {
    label: "Together AI",
    baseUrl: "https://api.together.xyz/v1",
    model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    keyPlaceholder: "...",
    help: "https://api.together.ai/settings/api-keys",
  },
  mistral: {
    label: "Mistral",
    baseUrl: "https://api.mistral.ai/v1",
    model: "mistral-small-latest",
    keyPlaceholder: "...",
    help: "https://console.mistral.ai/api-keys",
  },
  ollama: {
    label: "Ollama (local)",
    baseUrl: "http://localhost:11434/v1",
    model: "llama3.2",
    keyPlaceholder: "(no key needed)",
    help: "Local models; no API key required.",
  },
  lmstudio: {
    label: "LM Studio (local)",
    baseUrl: "http://localhost:1234/v1",
    model: "",
    keyPlaceholder: "(no key needed)",
    help: "Local models; no API key required.",
  },
});

/** Shape of one stored LLM API key. */
export const EMPTY_LLM_CONFIG = Object.freeze({
  id: "",
  label: "",
  provider: "custom",
  baseUrl: "",
  apiKey: "",
  model: "",
});

/**
 * Parse a curl command for an OpenAI-compatible Chat Completions endpoint.
 * Extracts the URL, Authorization Bearer key and model from the JSON payload.
 * Pure string parsing — the command is never executed.
 */
export function parseCurlConfig(input) {
  const text = String(input || "").replace(/\\\r?\n/g, " ").trim();
  if (!text) return null;

  const curlBody = text.replace(/^\s*curl\s+/i, "");
  const urlMatch = curlBody.match(/https?:\/\/[^\s"'\\]+/i);
  if (!urlMatch) return null;
  const rawUrl = urlMatch[0].replace(/[;,]+$/, "");

  let apiKey = "";
  for (const m of curlBody.matchAll(/(?:-H|--header)\s+['"]([^'"]+)['"]/gi)) {
    const auth = m[1].match(/^\s*Authorization\s*:\s*Bearer\s+(\S+)\s*$/i);
    if (auth) {
      apiKey = auth[1].trim();
      break;
    }
  }
  if (!apiKey) {
    const auth = curlBody.match(/Authorization\s*:\s*Bearer\s+([^\s"']+)/i);
    if (auth) apiKey = auth[1].trim();
  }

  let model = "";
  for (const m of curlBody.matchAll(/(?:-d|--data|--data-raw|--data-binary)(?:\s+|=)(['"])([\s\S]*?)\1/gi)) {
    try {
      const payload = JSON.parse(m[2]);
      if (typeof payload?.model === "string" && payload.model.trim()) {
        model = payload.model.trim();
        break;
      }
    } catch {
      // ignore non-JSON -d payloads
    }
  }
  if (!model) {
    const m = curlBody.match(/"model"\s*:\s*"([^"]+)"/);
    if (m) model = m[1].trim();
  }

  const baseUrl = rawUrl.replace(/\/+$/, "").replace(/\/chat\/completions$/i, "");
  let provider = "custom";
  for (const [id, preset] of Object.entries(PROVIDER_PRESETS)) {
    if (id !== "custom" && preset.baseUrl && baseUrl.toLowerCase().startsWith(preset.baseUrl.toLowerCase())) {
      provider = id;
      break;
    }
  }

  return {
    provider,
    label: provider === "custom" ? "" : PROVIDER_PRESETS[provider].label,
    baseUrl,
    apiKey,
    model,
  };
}

// ---------- persistence (localStorage only; never synced anywhere) ----------

function safeLocalStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

function cleanKey(raw, fallbackId = "") {
  return {
    id: String(raw?.id || fallbackId || newId()),
    label: String(raw?.label || "").trim(),
    provider: String(raw?.provider || "custom"),
    baseUrl: String(raw?.baseUrl || "").trim(),
    apiKey: String(raw?.apiKey || ""),
    model: String(raw?.model || "").trim(),
  };
}

function newId() {
  try {
    return globalThis.crypto?.randomUUID?.() || `key_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  } catch {
    return `key_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  }
}

/** All stored keys. Migrates a legacy single-key config on first read. */
export function loadLlmKeys() {
  const storage = safeLocalStorage();
  if (!storage) return [];
  try {
    const raw = JSON.parse(storage.getItem(KEYS_STORAGE) || "null");
    if (Array.isArray(raw)) return raw.map((k, i) => cleanKey(k, `key_${i}`));
  } catch {
    // fall through to legacy migration
  }
  // legacy single-key migration
  try {
    const legacy = JSON.parse(storage.getItem(LEGACY_STORAGE) || "null");
    if (legacy && (legacy.baseUrl || legacy.apiKey || legacy.model)) {
      const migrated = [cleanKey(legacy, "key_legacy")];
      storage.setItem(KEYS_STORAGE, JSON.stringify(migrated));
      return migrated;
    }
  } catch {
    // ignore
  }
  return [];
}

export function saveLlmKeys(keys) {
  const storage = safeLocalStorage();
  const clean = (Array.isArray(keys) ? keys : []).map((k, i) => cleanKey(k, `key_${i}`));
  if (storage) storage.setItem(KEYS_STORAGE, JSON.stringify(clean));
  return clean;
}

export function loadActiveKeyId() {
  return safeLocalStorage()?.getItem(ACTIVE_STORAGE) || null;
}

export function setActiveKeyId(id) {
  const storage = safeLocalStorage();
  if (!storage) return;
  if (id) storage.setItem(ACTIVE_STORAGE, String(id));
  else storage.removeItem(ACTIVE_STORAGE);
}

/** Switch which stored key is active. */
export function setActiveLlmKey(id) {
  setActiveKeyId(id);
  return loadLlmConfig();
}

/** Add a new key. Returns the stored key. */
export function addLlmKey(config) {
  const keys = loadLlmKeys();
  const key = cleanKey(config);
  keys.push(key);
  saveLlmKeys(keys);
  setActiveKeyId(key.id);
  return key;
}

/** Update an existing key by id. */
export function updateLlmKey(id, config) {
  const keys = loadLlmKeys();
  const idx = keys.findIndex((k) => k.id === id);
  if (idx === -1) return addLlmKey(config);
  keys[idx] = cleanKey({ ...keys[idx], ...config, id });
  saveLlmKeys(keys);
  return keys[idx];
}

/** Remove a key by id; clears active selection if it was active. */
export function removeLlmKey(id) {
  const keys = loadLlmKeys().filter((k) => k.id !== id);
  saveLlmKeys(keys);
  if (loadActiveKeyId() === id) setActiveKeyId(keys[0]?.id || null);
  return keys;
}

// ---------- active key ----------

/** The currently active key (or an empty shape if none). */
export function loadLlmConfig() {
  const keys = loadLlmKeys();
  const activeId = loadActiveKeyId();
  return keys.find((k) => k.id === activeId) || keys[0] || { ...EMPTY_LLM_CONFIG };
}

/**
 * Upsert + activate a key. With an `id`, updates that key; otherwise adds new.
 * Returns the saved key. (Single-key callers keep working.)
 */
export function saveLlmConfig(config) {
  const clean = cleanKey(config);
  if (clean.id && loadLlmKeys().some((k) => k.id === clean.id)) {
    updateLlmKey(clean.id, clean);
    setActiveKeyId(clean.id);
    return loadLlmConfig();
  }
  const { id, ...rest } = clean; // ignore empty id
  return addLlmKey(rest);
}

export function clearLlmConfig() {
  const storage = safeLocalStorage();
  storage?.removeItem(KEYS_STORAGE);
  storage?.removeItem(ACTIVE_STORAGE);
  storage?.removeItem(LEGACY_STORAGE);
}

export function loadGuardUrl() {
  const storage = safeLocalStorage();
  if (!storage) return DEFAULT_GUARD_URL;
  const raw = storage.getItem(GUARD_KEY);
  return raw === null ? DEFAULT_GUARD_URL : raw;
}

export function saveGuardUrl(url) {
  const storage = safeLocalStorage();
  if (!storage) return;
  storage.setItem(GUARD_KEY, String(url ?? "").trim());
}

export function loadPdfRedactorUrl() {
  const storage = safeLocalStorage();
  if (!storage) return DEFAULT_PDF_REDACTOR_URL;
  const raw = storage.getItem(PDF_REDACTOR_KEY);
  return raw === null ? DEFAULT_PDF_REDACTOR_URL : raw;
}

export function savePdfRedactorUrl(url) {
  const storage = safeLocalStorage();
  if (!storage) return;
  storage.setItem(PDF_REDACTOR_KEY, String(url ?? "").trim());
}

// ---------- Tor relay (optional; nothing stored server-side) ----------

export function loadTorConfig() {
  const storage = safeLocalStorage();
  if (!storage) return { ...DEFAULT_TOR_CONFIG };
  try {
    const raw = JSON.parse(storage.getItem(TOR_STORAGE) || "null");
    return {
      enabled: Boolean(raw?.enabled),
      proxy: String(raw?.proxy || DEFAULT_TOR_CONFIG.proxy).trim() || DEFAULT_TOR_CONFIG.proxy,
      bridges: String(raw?.bridges || "").trim(),
      bridgeType: String(raw?.bridgeType || "auto").trim() || "auto",
    };
  } catch {
    return { ...DEFAULT_TOR_CONFIG };
  }
}

export function saveTorConfig(config) {
  const next = {
    enabled: Boolean(config?.enabled),
    proxy: String(config?.proxy || DEFAULT_TOR_CONFIG.proxy).trim() || DEFAULT_TOR_CONFIG.proxy,
    bridges: String(config?.bridges || "").trim(),
    bridgeType: String(config?.bridgeType || "auto").trim() || "auto",
  };
  safeLocalStorage()?.setItem(TOR_STORAGE, JSON.stringify(next));
  return next;
}

export function isTorEnabled() {
  return loadTorConfig().enabled;
}

// ---------- policy (local defaults; no remote config) ----------

export function loadPolicy(llmConfig = null) {
  const llm = llmConfig || loadLlmConfig();
  return {
    ...DEFAULT_POLICY,
    cloud_model: llm.model || DEFAULT_POLICY.cloud_model,
  };
}

// ---------- validation ----------

export function isLlmConfigured(config = null) {
  const cfg = config || loadLlmConfig();
  return Boolean(cfg.baseUrl && cfg.model && isValidHttpUrl(cfg.baseUrl));
}

function isValidHttpUrl(value) {
  try {
    const u = new URL(value);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

// ---------- platform init ----------

export async function initLlmPlatform() {
  const llm = loadLlmConfig();
  const configured = isLlmConfigured(llm);
  return {
    configured,
    guardUrl: loadGuardUrl(),
    pdfRedactorUrl: loadPdfRedactorUrl(),
    policy: loadPolicy(llm),
    llm,
    keys: loadLlmKeys(),
    activeKeyId: loadActiveKeyId(),
  };
}

// ---------- chat completions ----------

function normalizeBaseUrl(baseUrl) {
  return String(baseUrl || "").trim().replace(/\/+$/, "");
}

function chatCompletionsUrl(baseUrl) {
  const base = normalizeBaseUrl(baseUrl);
  if (/\/chat\/completions$/i.test(base)) return base; // user pasted the full endpoint
  return `${base}/chat/completions`;
}

function authHeaders(apiKey) {
  const headers = { "Content-Type": "application/json" };
  const key = String(apiKey || "").trim();
  if (key) headers["Authorization"] = `Bearer ${key}`;
  return headers;
}

async function postJson(url, headers, body, signal) {
  try {
    return await fetch(url, { method: "POST", headers, body: JSON.stringify(body), signal });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new Error(
      `Could not reach ${url}. Check the base URL and that the provider allows browser (CORS) requests. ${err?.message || ""}`.trim()
    );
  }
}

async function readErrorDetail(res) {
  let detail = "";
  try {
    const text = await res.text();
    try {
      const j = JSON.parse(text);
      detail = j?.error?.message || j?.error || j?.message || text;
    } catch {
      detail = text;
    }
  } catch {
    // ignore
  }
  return String(detail || "").slice(0, 500);
}

/**
 * Stream a chat completion from an OpenAI-compatible endpoint.
 * @returns {Promise<{text: string, raw: object|null}>}
 */
export async function chatCompletion({
  config,
  messages,
  model = null,
  onChunk = () => {},
  responseFormat = null,
  signal = null,
  maxTokens = null,
  stream = true,
}) {
  if (!config?.baseUrl) throw new Error("No LLM API base URL configured.");
  const modelName = String(model || config.model || "").trim();
  if (!modelName) throw new Error("No LLM model configured.");

  const url = chatCompletionsUrl(config.baseUrl);
  const headers = authHeaders(config.apiKey);

  const body = {
    model: modelName,
    messages,
    stream: Boolean(stream),
    ...(responseFormat ? { response_format: responseFormat } : {}),
    ...(maxTokens ? { max_tokens: maxTokens } : {}),
  };

  // Optional Tor relay: the browser cannot speak SOCKS, so the local guard
  // forwards this one request through the configured Tor proxy.
  const tor = loadTorConfig();
  const requestUrl = tor.enabled ? `${normalizeBaseUrl(loadGuardUrl())}/tor` : url;
  const requestHeaders = tor.enabled
    ? { "Content-Type": "application/json", "X-AnonGPT-Tor": "1" }
    : headers;
  const requestBody = (payload) =>
    tor.enabled ? { url, headers, body: payload, proxy: tor.proxy } : payload;

  let res = await postJson(requestUrl, requestHeaders, requestBody(body), signal);

  // Some providers don't support SSE streaming; retry once non-streaming.
  if (!res.ok && stream) {
    const firstErr = await readErrorDetail(res);
    res = await postJson(requestUrl, requestHeaders, requestBody({ ...body, stream: false }), signal);
    if (!res.ok) {
      throw new Error(`LLM API error ${res.status}: ${(await readErrorDetail(res)) || firstErr || res.statusText}`);
    }
    return readNonStreaming(res, onChunk);
  }

  if (!res.ok) {
    throw new Error(`LLM API error ${res.status}: ${(await readErrorDetail(res)) || res.statusText}`);
  }

  const contentType = res.headers.get("content-type") || "";
  if (!stream || !contentType.includes("text/event-stream") || !res.body) {
    return readNonStreaming(res, onChunk);
  }

  return readStreaming(res, onChunk);
}

async function readNonStreaming(res, onChunk) {
  const raw = await res.json();
  const choice = raw?.choices?.[0] || {};
  const content = choice?.message?.content ?? choice?.text ?? "";
  const out = typeof content === "string" ? content : extractContentParts(content);
  onChunk(out);
  return { text: out, raw };
}

function extractContentParts(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.map((p) => (typeof p === "string" ? p : p?.text || "")).join("");
  }
  return "";
}

async function readStreaming(res, onChunk) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let accumulated = "";
  let rawLast = null;

  const handleEvent = (data) => {
    if (!data || data === "[DONE]") return;
    let json;
    try {
      json = JSON.parse(data);
    } catch {
      return; // ignore keep-alive / partial lines
    }
    rawLast = json;
    const choice = json?.choices?.[0] || {};
    const delta = choice?.delta || {};
    const piece =
      (typeof delta.content === "string" ? delta.content : extractContentParts(delta.content)) ||
      (typeof choice?.text === "string" ? choice.text : "") ||
      "";
    if (piece) {
      accumulated += piece;
      onChunk(accumulated);
    }
  };

  const processBuffer = (flush) => {
    let idx;
    while ((idx = buffer.indexOf("\n")) !== -1) {
      const line = buffer.slice(0, idx).replace(/\r$/, "");
      buffer = buffer.slice(idx + 1);
      if (line === "") continue;
      if (line.startsWith("data:")) handleEvent(line.slice(5).trim());
    }
    if (flush && buffer.trim()) {
      const line = buffer.replace(/\r$/, "");
      if (line.startsWith("data:")) handleEvent(line.slice(5).trim());
      buffer = "";
    }
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    processBuffer(false);
  }
  buffer += decoder.decode();
  processBuffer(true);

  return { text: accumulated, raw: rawLast };
}

// ---------- connection test ----------

/**
 * Send a tiny probe to verify base URL + key + model.
 * @returns {Promise<{ok: boolean, message: string}>}
 */
export async function testLlmConnection(config = null) {
  const cfg = config || loadLlmConfig();
  if (!cfg.baseUrl) return { ok: false, message: "Enter an API base URL first." };
  if (!isValidHttpUrl(cfg.baseUrl)) return { ok: false, message: "Base URL must be a valid http(s) URL." };
  if (!cfg.model) return { ok: false, message: "Enter a model name first." };
  try {
    const { text } = await chatCompletion({
      config: cfg,
      messages: [{ role: "user", content: "Reply with the single word: ok" }],
      maxTokens: 1,
      stream: false,
    });
    return { ok: true, message: `Connected. Model replied${text ? `: "${String(text).slice(0, 60)}"` : "."}` };
  } catch (err) {
    return { ok: false, message: String(err?.message || err) };
  }
}

/** Fetch available model ids from GET {baseUrl}/models (not all providers support it). */
export async function listModels(config = null) {
  const cfg = config || loadLlmConfig();
  if (!cfg.baseUrl) throw new Error("Enter an API base URL first.");
  const url = `${normalizeBaseUrl(cfg.baseUrl)}/models`;
  const res = await fetch(url, { headers: authHeaders(cfg.apiKey) });
  if (!res.ok) throw new Error(`Models endpoint error ${res.status}: ${(await readErrorDetail(res)) || res.statusText}`);
  const raw = await res.json();
  const list = Array.isArray(raw?.data) ? raw.data : Array.isArray(raw?.models) ? raw.models : Array.isArray(raw) ? raw : [];
  return list.map((m) => (typeof m === "string" ? m : m?.id || m?.name || "")).filter(Boolean).sort();
}
