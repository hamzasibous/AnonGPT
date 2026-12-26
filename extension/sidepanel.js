// Standalone MV3 Side Panel script.
// Uses dist/sidepanel.bundle.js when built with `npm run build`, and gracefully
// supports local Chrome Prompt API + PII inspection when unbundled.

const $ = (id) => document.getElementById(id);

const PROMPTS = {
  summary: "Summarize this clipped note in 3 concise bullet points.",
  actions: "Extract concrete action items as a checklist.",
  rewrite: "Rewrite this note clearly and concisely.",
};

const DEFAULT_GUARD_URL = "http://127.0.0.1:8787";

function guardBaseUrl() {
  return ($("guard-url")?.value || "").trim().replace(/\/+$/, "");
}

function setGuardBadge(online, detail = "") {
  const el = $("guard");
  if (!el) return;
  el.className = `badge ${online ? "d" : ""}`.trim();
  el.textContent = online ? "🛡 Guard online" : "🛡 Guard offline";
  el.title = online
    ? `Local Guard reachable${detail ? ` · ${detail}` : ""}. /analyze uses the fine-tuned text model.`
    : "Local Guard not reachable; the extension uses its browser-side firewall.";
}

async function probeGuard() {
  const base = guardBaseUrl();
  if (!base) {
    setGuardBadge(false);
    return;
  }
  try {
    const res = await fetch(`${base}/health`, { signal: AbortSignal.timeout(1500) });
    if (!res.ok) throw new Error("offline");
    const health = await res.json();
    const eng = health?.engine || {};
    setGuardBadge(true, [eng.ner, eng.vision].filter(Boolean).join(" / "));
  } catch {
    setGuardBadge(false);
  }
}

async function loadGuardConfig() {
  try {
    const data = await chrome.storage.local.get("pbGuardUrl");
    $("guard-url").value = data?.pbGuardUrl || DEFAULT_GUARD_URL;
  } catch {
    $("guard-url").value = DEFAULT_GUARD_URL;
  }
  await probeGuard();
}

function updateRouteChip() {
  const len = $("body").value.length;
  $("route").textContent = len > 4000 ? "☁ PREFER_IN_CLOUD" : "⚡ PREFER_ON_DEVICE";
}

async function grabActiveTab() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => {
        const sel = window.getSelection()?.toString()?.trim();
        return sel || document.body?.innerText?.slice(0, 8000) || "";
      },
    });
    $("title").value = tab.title || "Web Clip";
    $("body").value = result || "";
    updateRouteChip();
  } catch (err) {
    $("out").textContent = `Could not access tab content: ${err.message}`;
  }
}

async function loadPendingClip() {
  const data = await chrome.storage.local.get("pbPendingClip");
  if (data?.pbPendingClip) {
    $("title").value = data.pbPendingClip.title || "";
    $("body").value = data.pbPendingClip.body || "";
    await chrome.storage.local.remove("pbPendingClip");
    updateRouteChip();
  }
}

$("grab").onclick = grabActiveTab;
$("body").oninput = updateRouteChip;
$("guard-url").addEventListener("change", () => {
  chrome.storage.local.set({ pbGuardUrl: guardBaseUrl() }).catch(() => {});
  probeGuard();
});
$("copy").onclick = () => navigator.clipboard.writeText($("out").textContent).catch(() => {});

$("run").onclick = async () => {
  const body = $("body").value.trim();
  if (!body) {
    $("out").textContent = "Grab a page or paste text first.";
    return;
  }

  const note = { title: $("title").value, body };
  const task = $("task").value;
  $("run").disabled = true;
  $("badges").innerHTML = "";
  $("out").textContent = "Running hybrid inference…";

  try {
    // Attempt bundled Firebase AI Logic client first
    try {
      const bundle = await import("./dist/sidepanel.bundle.js");
      const guardUrl = guardBaseUrl();
      if (guardUrl) await chrome.storage.local.set({ pbGuardUrl: guardUrl }).catch(() => {});
      const cfg = await chrome.storage.local.get("pbFirebaseConfig");
      if (cfg?.pbFirebaseConfig && bundle?.createExtensionHybridClient) {
        const client = bundle.createExtensionHybridClient(cfg.pbFirebaseConfig, "", { guardUrl });
        const r = await client.run(note, PROMPTS[task]);
        const b = document.createElement("span");
        b.className = `badge ${r.source === "on_device" ? "d" : "c"}`;
        b.textContent = r.source === "on_device" ? "Ran on-device" : "Ran in cloud";
        $("badges").appendChild(b);
        if (r.guardUsed) {
          const g = document.createElement("span");
          g.className = "badge d";
          g.textContent = "Fine-tuned Guard";
          g.title = r.guardModelVersion || "Local Guard /analyze";
          $("badges").appendChild(g);
        }
        if (r.redactedCount > 0) {
          const p = document.createElement("span");
          p.className = "badge";
          p.textContent = `🛡 ${r.redactedCount} PII item(s) tokenized`;
          $("badges").appendChild(p);
        }
        $("out").textContent = r.text;
        return;
      }
    } catch {
      // Bundle not built or Firebase config not stored yet — try Chrome built-in LanguageModel directly
    }

    if (typeof LanguageModel !== "undefined") {
      const session = await LanguageModel.create();
      const answer = await session.prompt(`${PROMPTS[task]}\n\n---\n${body}`);
      const b = document.createElement("span");
      b.className = "badge d";
      b.textContent = "Ran on-device (Chrome Prompt API)";
      $("badges").appendChild(b);
      $("out").textContent = answer;
    } else {
      $("out").textContent =
        "Bundle Firebase AI Logic via `cd extension && npm install && npm run build` and store your Firebase config in chrome.storage.local (`pbFirebaseConfig`) for full hybrid cloud fallback.";
    }
  } catch (err) {
    $("out").textContent = `Error: ${err.message}`;
  } finally {
    $("run").disabled = false;
  }
};

loadPendingClip();
updateRouteChip();
loadGuardConfig();
