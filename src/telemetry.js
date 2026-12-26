/**
 * Local-only telemetry for AnonGPT.
 * Only records policy metadata (never note titles, bodies, prompts, keys). Nothing is synced anywhere.
 */

const STORAGE_KEY = "pb-telemetry-v1";
const MAX_EVENTS = 150;

export function loadTelemetry() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(raw) ? raw : [];
  } catch {
    return [];
  }
}

export function recordTelemetry(event) {
  const entry = {
    id: crypto.randomUUID(),
    task: event.task || "summary",
    policyMode: event.policyMode || "prefer_on_device",
    inferenceSource: event.inferenceSource || "unknown",
    redactedCount: Number(event.redactedCount || 0),
    latencyMs: Number(event.latencyMs || 0),
    charCount: Number(event.charCount || 0),
    platform: "web",
    createdAt: Date.now(),
  };
  const list = loadTelemetry();
  list.unshift(entry);
  if (list.length > MAX_EVENTS) list.length = MAX_EVENTS;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
  return entry;
}

export function clearTelemetry() {
  localStorage.removeItem(STORAGE_KEY);
}

export function summarizeTelemetry(events) {
  const total = events.length;
  let onDevice = 0;
  let inCloud = 0;
  let redactedItems = 0;
  let charsSaved = 0;
  let latencySum = 0;

  for (const e of events) {
    if (e.inferenceSource === "on_device") {
      onDevice++;
      charsSaved += e.charCount || 0;
    } else if (e.inferenceSource === "in_cloud") {
      inCloud++;
    }
    redactedItems += e.redactedCount || 0;
    latencySum += e.latencyMs || 0;
  }

  const onDevicePct = total ? Math.round((onDevice / total) * 100) : 0;
  const avgLatencyMs = total ? Math.round(latencySum / total) : 0;
  // Rough illustrative estimate: ~4 chars/token, ~$0.15/1M blended input+output tokens avoided locally
  const estTokensSaved = Math.round(charsSaved / 4);
  const estUsdSaved = ((estTokensSaved / 1_000_000) * 0.3).toFixed(4);

  return {
    total,
    onDevice,
    inCloud,
    onDevicePct,
    redactedItems,
    avgLatencyMs,
    estTokensSaved,
    estUsdSaved,
  };
}
