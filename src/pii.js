/**
 * Client-side PII Firewall with reversible hash-based pseudonymization.
 * Runs 100% locally in the browser and merges with optional Python Guard NER findings.
 * Produces `<type>_<8-hex>` tokens (e.g. `name_aef45c45`) matching `guard/pii.py`.
 */

const GLOBAL_ANON_DB_KEY = "anongpt-anon-dict-v1";

function _safeStorage() {
  try { return globalThis.localStorage ?? null; } catch { return null; }
}

function loadGlobalAnonDict() {
  const storage = _safeStorage();
  if (!storage) return { tokenMap: {}, valueToToken: {} };
  try {
    const raw = JSON.parse(storage.getItem(GLOBAL_ANON_DB_KEY) || "null");
    if (!raw || typeof raw !== "object") return { tokenMap: {}, valueToToken: {} };
    const tokenMap = (raw.tokenMap && typeof raw.tokenMap === "object") ? { ...raw.tokenMap } : {};
    const valueToToken = (raw.valueToToken && typeof raw.valueToToken === "object") ? { ...raw.valueToToken } : {};
    return { tokenMap, valueToToken };
  } catch {
    return { tokenMap: {}, valueToToken: {} };
  }
}

function saveGlobalAnonDict(dict) {
  const storage = _safeStorage();
  if (!storage) return;
  try {
    storage.setItem(GLOBAL_ANON_DB_KEY, JSON.stringify({
      tokenMap: dict?.tokenMap || {},
      valueToToken: dict?.valueToToken || {},
    }));
  } catch {
    // ignore quota/storage errors
  }
}

/** Merge global anon dict into a tokenState so the same value always gets same hash across chat. */
export function applyGlobalAnonDict(tokenState = {}) {
  const db = loadGlobalAnonDict();
  const tokenMap = { ...(db.tokenMap || {}), ...(tokenState.tokenMap || {}) };
  const valueToToken = new Map(Object.entries(db.valueToToken || {}));
  const existing = tokenState.valueToToken instanceof Map ? tokenState.valueToToken : new Map(Object.entries(tokenState.valueToToken || {}));
  for (const [v, t] of existing.entries()) valueToToken.set(v, t);
  // ensure consistency
  for (const [t, v] of Object.entries(tokenMap)) {
    if (v && !valueToToken.has(v)) valueToToken.set(v, t);
  }
  tokenState.tokenMap = tokenMap;
  tokenState.valueToToken = valueToToken;
  return tokenState;
}

/** Persist tokenState mappings back to the global anon dict. */
export function persistGlobalAnonDict(tokenState = {}) {
  const db = loadGlobalAnonDict();
  const tokenMap = { ...(db.tokenMap || {}), ...(tokenState.tokenMap || {}) };
  const valueToToken = { ...(db.valueToToken || {}) };
  const v2t = tokenState.valueToToken instanceof Map ? tokenState.valueToToken : new Map(Object.entries(tokenState.valueToToken || {}));
  for (const [v, t] of v2t.entries()) {
    if (v && t) valueToToken[v] = t;
  }
  for (const [t, v] of Object.entries(tokenMap)) {
    if (v && t && !valueToToken[v]) valueToToken[v] = t;
  }
  saveGlobalAnonDict({ tokenMap, valueToToken });
  return { tokenMap, valueToToken };
}

export function getGlobalAnonDict() {
  const db = loadGlobalAnonDict();
  // normalize valueToToken both ways
  const tokenMap = { ...(db.tokenMap || {}) };
  const valueToToken = { ...(db.valueToToken || {}) };
  for (const [t, v] of Object.entries(tokenMap)) {
    if (v && t && !valueToToken[v]) valueToToken[v] = t;
  }
  return { tokenMap, valueToToken };
}

export function clearGlobalAnonDict() {
  const storage = _safeStorage();
  if (storage) storage.removeItem(GLOBAL_ANON_DB_KEY);
}

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);
const UTF8_ENCODER = typeof TextEncoder !== "undefined" ? new TextEncoder() : null;
const SHA256_W = new Uint32Array(64);

function sha256Hex8(input) {
  const bytes = UTF8_ENCODER
    ? UTF8_ENCODER.encode(input)
    : Uint8Array.from(unescape(encodeURIComponent(input)), (c) => c.charCodeAt(0));
  const bitLen = bytes.length * 8;
  const paddedLen = (((bytes.length + 8) >> 6) + 1) << 6;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const ror = (v, n) => (v >>> n) | (v << (32 - n));

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) SHA256_W[i] = view.getUint32(offset + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const w15 = SHA256_W[i - 15], w2 = SHA256_W[i - 2];
      const s0 = ror(w15, 7) ^ ror(w15, 18) ^ (w15 >>> 3);
      const s1 = ror(w2, 17) ^ ror(w2, 19) ^ (w2 >>> 10);
      SHA256_W[i] = (SHA256_W[i - 16] + s0 + SHA256_W[i - 7] + s1) | 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + SHA256_W[i]) | 0;
      const S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) | 0;
      h = g; g = f; f = e; e = (d + temp1) | 0;
      d = c; c = b; b = a; a = (temp1 + temp2) | 0;
    }
    h0 = (h0 + a) | 0; h1 = (h1 + b) | 0; h2 = (h2 + c) | 0; h3 = (h3 + d) | 0;
    h4 = (h4 + e) | 0; h5 = (h5 + f) | 0; h6 = (h6 + g) | 0; h7 = (h7 + h) | 0;
  }

  return (h0 >>> 0).toString(16).padStart(8, "0");
}

function hashToken(label, value, tokenMap) {
  const prefix = String(label || "entity")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^_+|_+$/g, "") || "entity";
  let attempt = 0;
  for (;;) {
    const raw = attempt === 0 ? value : `${value}#${attempt}`;
    const candidate = `${prefix}_${sha256Hex8(raw)}`;
    const existing = tokenMap[candidate];
    if (existing === undefined || existing === value) return candidate;
    attempt += 1;
  }
}

function luhnValid(digits) {
  let sum = 0;
  let alt = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = Number(digits[i]);
    if (alt) {
      n *= 2;
      if (n > 9) n -= 9;
    }
    sum += n;
    alt = !alt;
  }
  return sum % 10 === 0;
}

const DETECTORS = [
  {
    label: "API_KEY",
    regex: /\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{20,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b/g,
  },
  {
    label: "MRN",
    regex: /\b(?:MRN|Medical\s*Record(?:\s*(?:No\.?|#|ID))?|Patient\s*ID)\s*[:#-]?\s*[A-Z0-9-]{5,14}\b/gi,
  },
  {
    label: "HEALTH_ID",
    regex: /\b(?:Policy|Member|Insurance|Group|Rx|NPI)\s*(?:No\.?|#|ID)?\s*[:#-]?\s*[A-Z0-9-]{6,16}\b/gi,
  },
  {
    label: "DOB",
    regex: /\b(?:DOB|Date\s*of\s*Birth|Birth\s*Date)\s*[:#-]?\s*(?:\d{1,2}[\/-]\d{1,2}[\/-]\d{2,4}|\d{4}[\/-]\d{1,2}[\/-]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b/gi,
  },
  {
    label: "PATIENT",
    regex: /\b(?:Patient(?:\s*Name)?|Name)\s*:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b/g,
  },
  {
    label: "IBAN",
    regex: /\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b/g,
  },
  {
    label: "EMAIL",
    regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g,
  },
  {
    label: "SSN",
    regex: /\b\d{3}-\d{2}-\d{4}\b/g,
  },
  {
    label: "CARD",
    regex: /\b(?:\d[ -]*?){13,19}\b/g,
    validate: (match) => {
      const digits = match.replace(/\D/g, "");
      return digits.length >= 13 && digits.length <= 19 && luhnValid(digits);
    },
  },
  {
    label: "PHONE",
    regex: /(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}\b/g,
    validate: (match) => match.replace(/\D/g, "").length >= 8,
  },
  {
    label: "IPV4",
    regex: /\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b/g,
  },
];

/**
 * Scan text locally for PII/secrets and build a reversible `<type>_<8hex>` token map.
 * @param {string} text
 * @param {Array<{label: string, value: string, token?: string, start?: number, end?: number}>} [extraFindings]
 * @param {{counters?: object, valueToToken?: Map<string,string>, tokenMap?: object}} [tokenState]
 *   Optional shared token state so several texts (chat history + newest prompt)
 *   reuse the same token dictionary consistently.
 */
export function scanAndTokenize(text, extraFindings = [], tokenState = null) {
  const sharedState = tokenState || applyGlobalAnonDict({ counters: {}, valueToToken: new Map(), tokenMap: {} });
  if (!text) {
    const emptyMap = sharedState.tokenMap || {};
    return {
      sensitive: false,
      redacted: "",
      findings: [],
      tokenMap: emptyMap,
      entityMap: Object.fromEntries(Object.entries(emptyMap).map(([k, v]) => [v, k])),
    };
  }

  const matches = [];
  for (const det of DETECTORS) {
    det.regex.lastIndex = 0;
    let m;
    while ((m = det.regex.exec(text)) !== null) {
      const value = m[0];
      if (det.validate && !det.validate(value)) continue;
      matches.push({ start: m.index, end: m.index + value.length, label: det.label, value });
    }
  }

  // Deduplicate extra NER findings by value so repeated entities don't rescan text.
  const seenExtra = new Set();
  for (const f of extraFindings) {
    if (!f?.value || f.value.length < 2 || seenExtra.has(f.value)) continue;
    seenExtra.add(f.value);
    let idx = 0;
    while ((idx = text.indexOf(f.value, idx)) !== -1) {
      matches.push({
        start: idx,
        end: idx + f.value.length,
        label: f.label || "ENTITY",
        value: f.value,
        token: f.token,
      });
      idx += f.value.length;
    }
  }

  // Sort by start ascending, longest span first; drop overlaps
  matches.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const accepted = [];
  let cursor = 0;
  for (const m of matches) {
    if (m.start >= cursor) {
      accepted.push(m);
      cursor = m.end;
    }
  }

  const counters = sharedState.counters || {};
  const valueToToken = sharedState.valueToToken instanceof Map ? sharedState.valueToToken : new Map(Object.entries(sharedState.valueToToken || {}));
  const tokenMap = sharedState.tokenMap || {};
  const findings = [];
  const chunks = [];
  let pos = 0;

  for (const m of accepted) {
    chunks.push(text.slice(pos, m.start));
    let token = valueToToken.get(m.value);
    if (!token) {
      if (m.token && (tokenMap[m.token] === undefined || tokenMap[m.token] === m.value)) {
        token = m.token;
      } else {
        token = hashToken(m.label, m.value, tokenMap);
      }
      valueToToken.set(m.value, token);
      tokenMap[token] = m.value;
    }
    chunks.push(token);
    findings.push({ label: m.label, value: m.value, token, start: m.start, end: m.end });
    pos = m.end;
  }
  chunks.push(text.slice(pos));
  const redacted = chunks.join("");

  sharedState.counters = counters;
  sharedState.valueToToken = valueToToken;
  sharedState.tokenMap = tokenMap;
  persistGlobalAnonDict(sharedState);

  return {
    sensitive: findings.length > 0,
    redacted,
    findings,
    tokenMap,
    entityMap: Object.fromEntries(valueToToken.entries()),
  };
}

/**
 * Tokenize only explicitly supplied spans (used by interactive corrections).
 * `findings` entries need { label, start, end }; `value` is sliced from `text`.
 * Spans are clamped, sorted, and overlaps are dropped.
 */
export function scanAndTokenizeExplicit(text, findings = [], tokenState = null) {
  const sharedState = tokenState || applyGlobalAnonDict({ counters: {}, valueToToken: new Map(), tokenMap: {} });
  const source = String(text || "");
  if (!source || !Array.isArray(findings) || !findings.length) {
    const emptyMap = sharedState.tokenMap || {};
    return {
      sensitive: false,
      redacted: source,
      findings: [],
      tokenMap: emptyMap,
      entityMap: Object.fromEntries(Object.entries(emptyMap).map(([k, v]) => [v, k])),
    };
  }

  const matches = [];
  for (const finding of findings) {
    const start = Number(finding?.start);
    const end = Number(finding?.end);
    if (!Number.isInteger(start) || !Number.isInteger(end)) continue;
    if (start < 0 || end <= start || end > source.length) continue;
    matches.push({
      start,
      end,
      label: finding.label || "ENTITY",
      value: source.slice(start, end),
      token: finding.token,
    });
  }

  matches.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const accepted = [];
  let cursor = 0;
  for (const match of matches) {
    if (match.start >= cursor) {
      accepted.push(match);
      cursor = match.end;
    }
  }

  const valueToToken = sharedState.valueToToken instanceof Map ? sharedState.valueToToken : new Map(Object.entries(sharedState.valueToToken || {}));
  const tokenMap = sharedState.tokenMap || {};
  const outputFindings = [];
  const chunks = [];
  let pos = 0;

  for (const match of accepted) {
    chunks.push(source.slice(pos, match.start));
    let token = valueToToken.get(match.value);
    if (!token) {
      if (match.token && (tokenMap[match.token] === undefined || tokenMap[match.token] === match.value)) {
        token = match.token;
      } else {
        token = hashToken(match.label, match.value, tokenMap);
      }
      valueToToken.set(match.value, token);
      tokenMap[token] = match.value;
    }
    chunks.push(token);
    outputFindings.push({ ...match, token });
    pos = match.end;
  }
  chunks.push(source.slice(pos));

  sharedState.valueToToken = valueToToken;
  sharedState.tokenMap = tokenMap;
  if (!sharedState.counters) sharedState.counters = {};
  persistGlobalAnonDict(sharedState);

  return {
    sensitive: outputFindings.length > 0,
    redacted: chunks.join(""),
    findings: outputFindings,
    tokenMap,
    entityMap: Object.fromEntries(valueToToken.entries()),
  };
}

const REHYDRATE_CACHE = new WeakMap();

function getRehydrateMatcher(tokenMap) {
  const entries = Object.entries(tokenMap).filter(([k]) => Boolean(k));
  if (!entries.length) return null;
  const cached = REHYDRATE_CACHE.get(tokenMap);
  if (cached && cached.count === entries.length) return cached;

  entries.sort((a, b) => b[0].length - a[0].length);
  const exactMap = new Map();
  const lowerMap = new Map();
  const parts = [];
  for (const [token, original] of entries) {
    exactMap.set(token, original);
    const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (/^[a-z0-9_]+$/i.test(token)) {
      lowerMap.set(token.toLowerCase(), original);
      parts.push(`\\b${escaped}\\b`);
    } else {
      parts.push(escaped);
    }
  }
  const matcher = {
    count: entries.length,
    re: new RegExp(parts.join("|"), "gi"),
    exactMap,
    lowerMap,
  };
  REHYDRATE_CACHE.set(tokenMap, matcher);
  return matcher;
}

/**
 * Tokenize exact spans (e.g. from PdfRedactor) using the user's global anon dict.
 * Returns text where each span is replaced by `<type>_<8-hex>` plus the token map.
 */
export function tokenizeSpans(text, spans = [], tokenState = null) {
  const source = String(text || "");
  const sharedState = tokenState || applyGlobalAnonDict({ counters: {}, valueToToken: new Map(), tokenMap: {} });
  const ordered = (Array.isArray(spans) ? spans : [])
    .map((s) => {
      const start = Number(s?.start);
      const end = Number(s?.end);
      if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > source.length) return null;
      return {
        start,
        end,
        value: typeof s.value === "string" && s.value ? s.value : source.slice(start, end),
        label: s.label || "ENTITY",
      };
    })
    .filter(Boolean)
    .sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));

  const accepted = [];
  let cursor = 0;
  for (const item of ordered) {
    if (item.start >= cursor) {
      accepted.push(item);
      cursor = item.end;
    }
  }

  const valueToToken = sharedState.valueToToken instanceof Map ? sharedState.valueToToken : new Map(Object.entries(sharedState.valueToToken || {}));
  const tokenMap = sharedState.tokenMap || {};
  const chunks = [];
  const findings = [];
  let pos = 0;
  for (const item of accepted) {
    chunks.push(source.slice(pos, item.start));
    let token = valueToToken.get(item.value);
    if (!token) {
      token = hashToken(item.label, item.value, tokenMap);
      valueToToken.set(item.value, token);
      tokenMap[token] = item.value;
    }
    chunks.push(token);
    findings.push({ start: item.start, end: item.end, label: item.label, value: item.value, token });
    pos = item.end;
  }
  chunks.push(source.slice(pos));

  sharedState.valueToToken = valueToToken;
  sharedState.tokenMap = tokenMap;
  persistGlobalAnonDict(sharedState);
  return { redacted: chunks.join(""), findings, tokenMap, entityMap: Object.fromEntries(valueToToken.entries()) };
}

/**
 * Restore hashed tokens (e.g. `name_aef45c45`) locally after cloud/hybrid inference.
 * Never transmits the token map off-device.
 */
export function rehydrateText(output, tokenMap) {
  if (!output || !tokenMap) return output;
  const matcher = getRehydrateMatcher(tokenMap);
  if (!matcher) return output;
  matcher.re.lastIndex = 0;
  return output.replace(matcher.re, (match) => {
    if (matcher.exactMap.has(match)) return matcher.exactMap.get(match);
    const lower = match.toLowerCase();
    return matcher.lowerMap.has(lower) ? matcher.lowerMap.get(lower) : match;
  });
}
