# 3-Minute Demo Script — AnonGPT (GenHacks / #BuildHybridAI)

- **0:00 — Problem & hook**: Open AnonGPT’s ChatGPT-style interface. Explain the problem: people paste sensitive medical/ID documents into cloud AI without control over where data goes.
- **0:25 — Local-first privacy**: Attach or paste a sample document with PII. Click **Preview payload** to show local text tokenization and local blur preview before any cloud request.
- **0:55 — Hybrid AI routing**: Send a normal prompt in Hybrid mode (`PREFER_ON_DEVICE`). Show the response badge: **On-device (Gemini Nano)** when available, or **Cloud (Gemini)** fallback through Firebase AI Logic with protected payload.
- **1:25 — PII payload check**: Show hashed `type_8hex` tokens, reversible local restoration, and locally blurred images in **Preview payload**; no Private mode toggle exists.
- **1:55 — Firebase integration**: Open Diagnostics/Trace to show Firebase AI Logic, App Check, Remote Config, Auth/Firestore sync status, routing decision, latency, and protected-item counts.
- **2:25 — Architecture & impact**: Briefly show `policy/routing-policy.json`, `firestore.rules`, `guard/`, and platform companions. Close with impact: privacy-preserving hybrid AI for healthcare/document workflows.
