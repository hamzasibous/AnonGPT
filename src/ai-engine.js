/**
 * AnonGPT hybrid AI engine — no Firebase.
 *
 * Pipeline for every request:
 *   1. Local routing policy (src/router.js): PREFER_ON_DEVICE / PREFER_IN_CLOUD.
 *   2. Local privacy firewall (src/pii.js): PII/PHI tokenized before any cloud call.
 *   3. Local visual blur (optional Python Guard + manual boxes) before any cloud call.
 *   4a. On-device inference via the browser's built-in model (Chrome Gemini Nano Prompt API), or
 *   4b. Cloud inference via the USER'S OWN OpenAI-compatible LLM API (src/llm-service.js).
 *   5. Rehydration: placeholders are restored locally; originals never leave the device.
 *
 * No Private mode: every chat uses regular cloud-capable routing with local PII protection.
 */
import { scanAndTokenize, scanAndTokenizeExplicit, rehydrateText, applyGlobalAnonDict, persistGlobalAnonDict } from "./pii.js";
import { routeFor, normalizeInferenceSource, PolicyMode } from "./router.js";
import { chatCompletion } from "./llm-service.js";

export const DEFAULT_VISUAL_PHI_PROMPTS = [
  "human face",
  "hospital wristband",
  "barcode",
  "patient name label",
  "prescription header",
];

export const REDACTION_NOTICE =
  "Privacy note: sensitive entities in the provided input have been anonymized into hashed placeholders formatted as <type>_<8-char-hex> (for example: name_aef45c45, email_3b91c042, location_7d12e8a0, org_4c09a11e, group_19c4d201, phone_91f02b3c, patient_5e8a1029, dob_7c22b910, mrn_8f12e401, health_id_4410d2e1, ssn_6b31a90e, iban_2d40e7c1, card_5a98b123, ipv4_0f81c3d2, api_key_9e44a10f), and sensitive regions in images are locally blurred. Interpret and use those placeholder values naturally based on their `type_` prefix and surrounding context (for example, `name_` is a person's name, `location_` is a place, `org_` is an organization, `email_` is an email address, `phone_` is a phone number). Never attempt to recover, guess, or decode the original values. Whenever referring to an anonymized entity in your response, copy its exact `type_xxxxxxxx` token verbatim (exact lowercase prefix and 8-character hash, without changing case or adding brackets); the caller restores the originals locally before showing the end user. Do not alter, truncate, reword, or invent tokens.";

export const TASK_PROMPTS = {
  chat:
    "You are AnonGPT, a helpful, general-purpose AI assistant. Hold a normal conversation and answer the user's latest message directly and naturally, the way a chat assistant would. The conversation may include anonymized text with hashed tokens (such as name_aef45c45 or email_3b91c042) and/or locally-blurred images; use those values naturally based on their `type_` prefix and context. Never claim that no message or input was provided when the user has written something. Preserve exact numbers, measurements, and units. Never guess or try to recover blurred or anonymized identifiers; copy tokens such as name_aef45c45 or email_3b91c042 verbatim. If a detail is genuinely missing, ask a short clarifying question instead of refusing.",
  summary:
    "Summarize this medical note or redacted document in 3 concise, high-signal bullet points. Preserve every exact dosage, unit, and lab value. Do not diagnose.",
  patient_plain:
    "Translate this medical note or redacted document into clear, calm, 8th-grade plain language for a patient or caregiver. Explain medical jargon, preserve all exact numbers/dosages, and state clearly this is informational and not medical advice.",
  actions:
    "Extract concrete care, medication, and follow-up action items as a Markdown checklist (- [ ] Timing/Owner — Task). If none, state 'No explicit care actions found.'",
  rewrite:
    "Rewrite this note to be clear, structured, and easy to share with a clinician or caregiver while preserving every factual measurement.",
  brief:
    "Return ONLY a valid JSON object with keys: headline (string), keyPoints (string[]), decisions (string[]), actionItems (array of {task, owner, due}), riskLevel ('low'|'medium'|'high'). Focus keyPoints on clinical findings/symptoms, decisions on medications/care instructions, and actionItems on follow-ups or questions for the doctor.",
  ask:
    "Answer the question using only facts in the note and attached redacted image. Do not diagnose or prescribe; if the note does not contain the answer, say so clearly.",
};

/** System instruction appended for strict-JSON `brief` tasks. */
const BRIEF_JSON_HINT =
  "Respond with ONLY one JSON object, no markdown fences: {\"headline\": string, \"keyPoints\": string[], \"decisions\": string[], \"actionItems\": [{\"task\": string, \"owner\": string, \"due\": string}], \"riskLevel\": \"low\"|\"medium\"|\"high\"}.";

/**
 * Inspect local browser capabilities for on-device AI (Chrome Gemini Nano Prompt API).
 */
export async function checkOnDeviceAvailability() {
  try {
    if (typeof LanguageModel !== "undefined" && typeof LanguageModel.availability === "function") {
      const status = await LanguageModel.availability();
      return { supported: status !== "unavailable", api: "W3C LanguageModel", status };
    }
    if (globalThis.self?.ai?.languageModel?.availability) {
      const status = await self.ai.languageModel.availability();
      return { supported: status !== "unavailable", api: "window.ai.languageModel", status };
    }
    return { supported: false, api: "none", status: "unavailable" };
  } catch (err) {
    return { supported: false, api: "error", status: err.message };
  }
}

/**
 * The Page captures a label per manually drawn box in `manualBoxLabels`.
 * Send the Guard `{normBox, label}` objects so the fine-tuned model and the
 * returned annotated overlay both keep the user's concept name.
 */
export function manualBoxesForGuard(att) {
  const boxes = Array.isArray(att?.manualBoxes) ? att.manualBoxes : [];
  const labels = Array.isArray(att?.manualBoxLabels) ? att.manualBoxLabels : [];
  return boxes.map((box, index) => {
    if (box && typeof box === "object" && !Array.isArray(box)) {
      return {
        ...box,
        label: String(box.label || labels[index] || "manual region").trim() || "manual region",
      };
    }
    const normBox = Array.isArray(box) ? box.slice(0, 4).map(Number) : null;
    const label = String(labels[index] || "manual region").trim() || "manual region";
    return { normBox, label };
  }).filter((box) =>
    (Array.isArray(box.normBox) && box.normBox.length === 4) ||
    (Array.isArray(box.box) && box.box.length === 4)
  );
}

/**
 * Run local SAM 3 visual blurring on attached images before any cloud egress.
 */
export async function runLocalVisualBlur({
  attachments = [],
  guardClient = null,
  visualPrompts = null,
  blurMode = "blur",
  blurStrength = 45,
}) {
  const activePrompts = Array.isArray(visualPrompts) && visualPrompts.length
    ? visualPrompts
    : DEFAULT_VISUAL_PHI_PROMPTS;

  const protectedAttachments = [];
  const regions = [];
  const previews = [];
  let maskedCount = 0;
  let engine = "none";
  let used = false;

  for (const att of attachments) {
    const isImage = Boolean(att?.base64 && att?.mimeType?.startsWith("image/"));
    if (isImage && guardClient) {
      const rejected = new Set((att._rejectedIds || []).map(String));
      const excludeBoxes = (att._predicted || [])
        .filter((r) => rejected.has(String(r.id)) && Array.isArray(r.box))
        .map((r) => r.box);
      const seg = await guardClient("/segment", {
        imageBase64: att.base64,
        prompts: activePrompts,
        mode: blurMode,
        blurStrength,
        manualBoxes: manualBoxesForGuard(att),
        excludeBoxes,
      });
      if (seg && seg.redactedBase64) {
        used = true;
        engine = seg.engine || "local-vision";
        const count = Number(seg.maskedCount) || 0;
        maskedCount += count;
        const itemRegions = Array.isArray(seg.regions) ? seg.regions : [];
        for (const r of itemRegions) {
          regions.push({ ...r, file: att.name });
        }
        protectedAttachments.push({
          ...att,
          base64: seg.redactedBase64,
          mimeType: seg.redactedMimeType || "image/png",
          visualRedacted: true,
        });
        previews.push({
          name: att.name,
          engine,
          mode: seg.mode || blurMode,
          blurStrength: seg.blurStrength || blurStrength,
          maskedCount: count,
          regions: itemRegions,
          originalBase64: att.base64,
          originalMimeType: att.mimeType,
          redactedBase64: seg.redactedBase64,
          redactedMimeType: seg.redactedMimeType || "image/png",
          annotatedBase64: seg.annotatedBase64 || seg.redactedBase64,
          width: Number(seg.width) || null,
          height: Number(seg.height) || null,
          prompts: activePrompts,
        });
        continue;
      }
    }
    protectedAttachments.push(att);
  }

  return { used, engine, maskedCount, regions, previews, protectedAttachments };
}

/**
 * Prepare prompt text and attached photos with AnonGPT's local Text + Visual Blur Firewall.
 */
export async function prepareProtectedInput({
  note,
  question = "",
  guardClient = null,
  piiAutoProtect = true,
  bodyFindings = null,
  questionFindings = null,
  visualPrompts = null,
  blurMode = "blur",
  blurStrength = 45,
  precomputedVisual = null,
}) {
  const decision = routeFor(note, note._policy || {}, { multiNote: Boolean(note._multiNote) });
  const rawAttachments = Array.isArray(note.attachments) ? note.attachments : [];
  if (!piiAutoProtect) {
    return {
      decision,
      safeBody: note.body,
      safeQuestion: question,
      findings: [],
      tokenMap: {},
      guardUsed: false,
      protectedAttachments: rawAttachments,
      visualShield: {
        used: false,
        engine: "blocked-or-disabled",
        maskedCount: 0,
        regions: [],
        previews: [],
      },
    };
  }

  let nerFindings = [];
  let guardBodyFindings = null;
  let guardQuestionFindings = null;
  let guardUsed = false;
  if (guardClient) {
    // Analyze the draft prompt together with the conversation body so spaCy NER
    // can catch names/places/orgs mentioned in the newest user message.
    const guardText = [note.body, question].filter(Boolean).join("\n\n");
    const g = guardText ? await guardClient("/analyze", { text: guardText }) : null;
    if (g && Array.isArray(g.findings)) {
      guardUsed = true;
      const bodyLen = note.body ? note.body.length : 0;
      const qOffset = note.body && question ? bodyLen + 2 : 0;
      guardBodyFindings = [];
      guardQuestionFindings = [];
      for (const f of g.findings) {
        const start = Number(f.start);
        const end = Number(f.end);
        if (Number.isInteger(start) && Number.isInteger(end)) {
          if (note.body && start >= 0 && end <= bodyLen) {
            guardBodyFindings.push(f);
          } else if (question && start >= qOffset && end <= guardText.length) {
            guardQuestionFindings.push({ ...f, start: start - qOffset, end: end - qOffset });
          }
        }
      }
      nerFindings = g.findings.map((f) => ({
        label: f.label,
        value: f.value || guardText.slice(f.start, f.end),
        token: f.token,
      }));
    }
  }

  const tokenState = applyGlobalAnonDict({ counters: {}, valueToToken: new Map(), tokenMap: {} });
  const explicitBodyFindings = Array.isArray(bodyFindings);
  const bodyScan = explicitBodyFindings
    ? scanAndTokenizeExplicit(note.body, bodyFindings, tokenState)
    : guardUsed
      ? scanAndTokenizeExplicit(note.body, guardBodyFindings || [], tokenState)
      : scanAndTokenize(note.body, nerFindings, tokenState);
  const explicitQuestionFindings = Array.isArray(questionFindings);
  const qScan = question
    ? explicitQuestionFindings
      ? scanAndTokenizeExplicit(question, questionFindings, tokenState)
      : guardUsed
        ? scanAndTokenizeExplicit(question, guardQuestionFindings || [], tokenState)
        : scanAndTokenize(question, nerFindings, tokenState)
    : { redacted: "", findings: [], tokenMap: tokenState.tokenMap };
  // Persist the user's global anon dict (value -> hash/token) so it's reused across chats.
  persistGlobalAnonDict(tokenState);

  const activePrompts = Array.isArray(visualPrompts) && visualPrompts.length
    ? visualPrompts
    : Array.isArray(note.visualPrompts) && note.visualPrompts.length
      ? note.visualPrompts
      : DEFAULT_VISUAL_PHI_PROMPTS;

  const visual = precomputedVisual || await runLocalVisualBlur({
    attachments: rawAttachments,
    guardClient,
    visualPrompts: activePrompts,
    blurMode,
    blurStrength,
  });
  if (visual.used) guardUsed = true;

  return {
    decision,
    safeBody: bodyScan.redacted,
    safeQuestion: qScan.redacted,
    findings: [...bodyScan.findings, ...qScan.findings],
    tokenMap: tokenState.tokenMap,
    guardUsed,
    protectedAttachments: visual.protectedAttachments,
    visualShield: {
      used: visual.used,
      engine: visual.engine,
      maskedCount: visual.maskedCount,
      regions: visual.regions,
      previews: visual.previews,
    },
  };
}

// ---------- on-device inference (browser built-in model; never any egress) ----------

async function runOnDeviceModel(instruction, safeText, { onChunk, rehydrate, tokenMap }) {
  const availability = await checkOnDeviceAvailability();
  if (!availability.supported || availability.status === "unavailable") {
    throw new Error(
      "On-device AI is unavailable in this browser. Enable Chrome's built-in Gemini Nano, or allow cloud fallback."
    );
  }

  let session = null;
  try {
    if (typeof LanguageModel !== "undefined" && typeof LanguageModel.create === "function") {
      session = await LanguageModel.create();
    } else if (globalThis.self?.ai?.languageModel?.create) {
      session = await self.ai.languageModel.create();
    } else {
      throw new Error("On-device AI is unavailable in this browser.");
    }

    const promptText = `${instruction}\n\n---\n${safeText}`;
    let rawOut = "";

    if (typeof session.promptStreaming === "function") {
      const stream = session.promptStreaming(promptText);
      for await (const chunk of stream) {
        // Chrome yields incremental string chunks; append defensively.
        const piece = typeof chunk === "string" ? chunk : (chunk?.content ?? chunk?.text ?? "");
        if (piece) {
          // Some implementations emit the full string so far; only append new tail.
          if (piece.startsWith(rawOut)) rawOut = piece;
          else rawOut += piece;
          onChunk(rehydrate ? rehydrateText(rawOut, tokenMap) : rawOut);
        }
      }
    } else {
      rawOut = await session.prompt(promptText);
      onChunk(rehydrate ? rehydrateText(rawOut, tokenMap) : rawOut);
    }
    return rawOut;
  } finally {
    try { session?.destroy?.(); } catch { /* ignore */ }
  }
}

// ---------- cloud inference (user's own LLM API) ----------

async function runCloudModel({
  llm,
  model,
  instruction,
  safeText,
  attachments,
  multimodal,
  task,
  onChunk,
  rehydrate,
  tokenMap,
}) {
  const content = [{ type: "text", text: safeText }];
  if (multimodal && Array.isArray(attachments)) {
    for (const att of attachments) {
      if (att.base64 && String(att.mimeType || "").startsWith("image/")) {
        content.push({
          type: "image_url",
          image_url: { url: `data:${att.mimeType};base64,${att.base64}` },
        });
      }
    }
  }

  const messages = [
    { role: "system", content: instruction },
    { role: "user", content },
  ];
  const wantJson = task === "brief";

  const invoke = async (responseFormat) => {
    const { text } = await chatCompletion({
      config: llm,
      model,
      messages,
      stream: true,
      responseFormat,
      onChunk: (accumulated) => onChunk(rehydrate ? rehydrateText(accumulated, tokenMap) : accumulated),
    });
    return text;
  };

  let rawOut;
  if (wantJson) {
    try {
      rawOut = await invoke({ type: "json_object" });
    } catch {
      // Provider may not support response_format; retry plain (instruction demands JSON).
      rawOut = await invoke(null);
    }
  } else {
    rawOut = await invoke(null);
  }
  return rawOut || "";
}

/**
 * Execute hybrid AI inference.
 *
 * - PREFER_ON_DEVICE: on-device first; protected cloud fallback via the user's own LLM API.
 * - PREFER_IN_CLOUD: user's own LLM API after local redaction/blur.
 */
export async function executeHybridAI({
  llm = null,             // user's own LLM API config { baseUrl, apiKey, model, configured }
  note,
  task,
  question = "",
  tone = "patient-friendly",
  rehydrate = true,
  guardClient = null,
  policy = {},
  onChunk = () => {},
  bodyFindings = null,
  questionFindings = null,
  visualPrompts = null,
  blurMode = "blur",
  blurStrength = 45,
  precomputedVisual = null,
}) {
  const startedAt = performance.now();
  const decision = routeFor(note, policy, { multiNote: Boolean(note._multiNote) });

  const prep = await prepareProtectedInput({
    note: { ...note, _policy: policy },
    question,
    guardClient,
    piiAutoProtect: policy.pii_auto_protect !== false,
    bodyFindings,
    questionFindings,
    visualPrompts,
    blurMode,
    blurStrength,
    precomputedVisual,
  });

  let instruction = TASK_PROMPTS[task] || TASK_PROMPTS.chat;
  if (task === "rewrite" && tone) {
    instruction = `Rewrite this health record in a ${tone} tone to be clear and well-structured, keeping every exact measurement and dosage.`;
  } else if (task === "ask") {
    instruction = `${TASK_PROMPTS.ask}\nQuestion: ${prep.safeQuestion}`;
  } else if (task === "synthesize") {
    instruction = "Synthesize these health notes into a chronological timeline: highlight trends, medication/care changes, and 3 questions to bring to a doctor. Do not diagnose.";
  }

  instruction = `${REDACTION_NOTICE}\n\n${instruction}`;
  if (task === "brief") instruction = `${instruction}\n\n${BRIEF_JSON_HINT}`;

  let visualNote = "";
  if (prep.visualShield?.used) {
    const labels = [...new Set((prep.visualShield.regions || []).map((r) => r.label))].join(", ");
    visualNote = prep.visualShield.maskedCount > 0
      ? `\n\n[AnonGPT Local Blur Shield (${prep.visualShield.engine}) blurred ${prep.visualShield.maskedCount} sensitive region(s) locally before cloud inference: ${labels}. Do not guess blurred identifiers.]`
      : `\n\n[AnonGPT Local Blur Shield (${prep.visualShield.engine}) scanned attached image(s): no sensitive visual regions matched.]`;
  }

  // Build the actual user turn. For chat, keep prior turns as conversation
  // context and put the newest user message last, so the model treats this as
  // a normal chat rather than a document with no question.
  let safeText;
  if (task === "chat") {
    const historyText = prep.safeBody?.trim() || "";
    const latest = prep.safeQuestion?.trim() || "";
    safeText = [historyText, latest ? `User: ${latest}` : ""].filter(Boolean).join("\n\n");
    if (!safeText) safeText = "(The user sent an empty message.)";
  } else {
    safeText = prep.safeBody?.trim()
      ? prep.safeBody
      : "(No text provided; analyze the attached locally-blurred image.)";
  }
  const fullInstruction = `${instruction}${visualNote}`;

  const outgoingAttachments = prep.protectedAttachments || note.attachments || [];
  const multimodal =
    decision.cloudAllowed &&
    policy.enable_multimodal_cloud !== false &&
    Array.isArray(outgoingAttachments);

  const cloudModel = policy.cloud_model || llm?.model || "";
  const cloudReady = Boolean(llm?.baseUrl && cloudModel);

  const rehydrateOut = (raw) => (rehydrate ? rehydrateText(raw, prep.tokenMap) : raw);

  // ---- Cloud-capable modes ----
  const requireCloud = () => {
    if (!cloudReady) {
      throw new Error(
        "No LLM API configured. Add your own LLM API key, base URL, and model in Settings to use cloud inference."
      );
    }
  };

  const runCloud = () =>
    runCloudModel({
      llm,
      model: cloudModel,
      instruction: fullInstruction,
      safeText,
      attachments: outgoingAttachments,
      multimodal,
      task,
      onChunk,
      rehydrate,
      tokenMap: prep.tokenMap,
    });

  let effectiveDecision = decision;
  let rawOut = "";
  let source = "in_cloud";

  if (decision.policyMode === PolicyMode.PREFER_ON_DEVICE) {
    // On-device first; protected cloud fallback via the user's own API.
    try {
      rawOut = await runOnDeviceModel(fullInstruction, safeText, {
        onChunk, rehydrate, tokenMap: prep.tokenMap,
      });
      source = "on_device";
    } catch (onDeviceErr) {
      if (!decision.cloudAllowed) throw onDeviceErr;
      requireCloud();
      rawOut = await runCloud();
      source = "in_cloud";
      effectiveDecision = {
        ...decision,
        policyMode: PolicyMode.PREFER_IN_CLOUD,
        why: `${decision.why} (on-device unavailable; your LLM API fallback used)`,
      };
    }
  } else {
    // PREFER_IN_CLOUD
    requireCloud();
    rawOut = await runCloud();
    source = "in_cloud";
  }

  const finalOut = rehydrateOut(rawOut || "");
  const latencyMs = Math.round(performance.now() - startedAt);

  return {
    text: finalOut,
    rawText: rawOut || "",
    source: normalizeInferenceSource(source),
    decision: effectiveDecision,
    redactedCount: prep.findings.length,
    findings: prep.findings,
    tokenMap: prep.tokenMap,
    visualMaskedCount: prep.visualShield?.maskedCount || 0,
    visionEngine: prep.visualShield?.engine || "none",
    visualRegions: prep.visualShield?.regions || [],
    guardUsed: prep.guardUsed,
    latencyMs,
    safeInputPreview: prep.safeBody,
  };
}
