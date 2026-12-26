# AnonGPT — Hybrid AI Privacy Chat

**Blur sensitive data locally. Use cloud AI only when your policy allows it.**

AnonGPT is a ChatGPT-style privacy-first companion built for **GenHacks** on the **#BuildHybridAI** track. It uses **Firebase AI Logic** hybrid inference to run prompts on-device with **Gemini Nano** when available, and falls back to **Gemini in Firebase** only after local PHI/PII protection.

---

## Why it fits GenHacks

- **Healthcare & privacy impact**: helps users understand medical/ID documents while minimizing sensitive exposure.
- **Hybrid AI by design**: every request is routed as `PREFER_ON_DEVICE` or `PREFER_IN_CLOUD`.
- **Firebase at the core**: Firebase AI Logic, Auth, Firestore, App Check, and Remote Config power hybrid inference, sync, and live policy control.
- **Local-first safety**: text PII tokenization, local SAM 3 visual blur, AES-GCM vault, and Firestore rules that block private chat uploads.

## Try it in 30 seconds (no Firebase keys required)

```bash
git clone <your-repo-url>
cd projet
python3 run.py
```

Or manage it in the background:

```bash
python3 run.py toggle   # Start/stop Web App (:3000) + Privacy Guard (:8787)
python3 run.py status   # Check status and guard engines
python3 run.py stop     # Stop everything
```

Open **[http://127.0.0.1:3000](http://127.0.0.1:3000)**.

**Works immediately in local-first mode:**
- ChatGPT-style chat UI with local chat history
- Local PII/PHI text firewall and payload preview
- Offline TF-IDF semantic search
- Local SAM 3 blur preview when the Guard is running (install the model from Vault → Anon features)
- Diagnostics showing Nano/Guard/routing state

To enable **live Firebase AI Logic inference, cloud fallback, Auth, Firestore sync, App Check, and Remote Config**, complete the Firebase setup below.

---

## 🔥 Enable Firebase AI Logic + Cloud Sync (3 Minutes)

### Step 1: Create & Enable Firebase Services
In the [Firebase Console](https://console.firebase.google.com/):
1. Create (or select) a Firebase project and register a **Web App** (`</>`).
2. Enable these 5 products:
   - **AI Logic** → Choose **Gemini Developer API**
   - **Authentication** → Enable **Anonymous** and **Google** sign-in providers
   - **Firestore Database** → Create database in production mode
   - **App Check** → Register your Web App (or use debug tokens below)
   - **Remote Config** → *(Optional)* Add parameters:
     - `long_note_chars` (Number, default `4000`)
     - `cloud_model` (String, default `gemini-2.5-flash`)
     - `strict_enterprise_mode` (Boolean, default `false`)
     - `pii_auto_protect` (Boolean, default `true`)
     - `enable_multimodal_cloud` (Boolean, default `true`)

### Step 2: Add Your Config File
```bash
cp firebase-config.example.js firebase-config.js
```
Open `firebase-config.js` and paste your Firebase Web App credentials (`apiKey`, `authDomain`, `projectId`, `storageBucket`, `messagingSenderId`, `appId`). Leave `DEBUG_APPCHECK = true` for local testing.

### Step 3: Authorize Your App Check Debug Token
1. Start the app (`python3 -m http.server 3000`) and open [http://localhost:3000](http://localhost:3000).
2. Open **Browser DevTools → Console** (`F12`). You will see a log like:
   `App Check debug token: XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX`
3. Copy that UUID into **Firebase Console → App Check → Apps → `⋮` → Manage debug tokens → Add debug token**.
4. Refresh the page!

### Step 4: Deploy Firestore Security Rules
```bash
firebase deploy --only firestore:rules
```
This enforces `private == false` at the database layer so no private note can ever be written to Firestore.

---

## 🧠 Enable On-Device Gemini Nano in Chrome (Optional)

Want to see the green **`Ran on-device (Gemini Nano)`** badge?
1. Use **Chrome Desktop v139+** on a machine with sufficient disk/RAM.
2. Open `chrome://flags` and enable:
   - `#prompt-api-for-gemini-nano` (or `#prompt-api-for-gemini-nano-multimodal-input`)
   - `#optimization-guide-on-device-model` → **Enabled BypassPerfRequirement**
3. Relaunch Chrome, open `http://localhost:3000`, and click **`⚙️` (Diagnostics)** in the top-left of the sidebar to check `onDeviceModel.status`.
4. If Gemini Nano isn't enabled, **Hybrid Smart** notes (`PREFER_ON_DEVICE`) automatically fall back to **Gemini Cloud** (`Ran in cloud`) only after local PII/blur protection.

---

## 🛡 Optional: Local Python Privacy Guard (NER + Cosine Search)

AnonGPT already includes a browser-native PII firewall and TF-IDF search. If you also want the local Python microservice (`http://localhost:8787`):

```bash
pip install -r guard/requirements.txt
uvicorn guard.server:app --port 8787
```

The guard uses a local **spaCy NER** model to catch names, places, organizations, and groups in user prompts (in addition to regex/checksum detectors). Install the model once:

```bash
python -m spacy download en_core_web_sm
```

The guard auto-detects it at startup (`/health` shows `ner: spacy:en_core_web_sm`). Disable with `ENABLE_SPACY_NER=0`, or choose another installed model with `SPACY_NER_MODEL=...`.

Install/verify the Guard runtime and the optional spaCy model in one step:

```bash
python3 run.py setup              # install missing deps + en_core_web_sm
python3 run.py setup --no-install # verify only, change nothing
```

Run the automated test suites:

```bash
pytest -v tests/test_guard.py    # Guard unit + HTTP integration tests
npm install                      # once: Node 20+ for the frontend tests
npx playwright install chromium  # once: browser used by the E2E suite
npm run test:unit                # PII tokenizer + training FIFO (node:test)
npm run test:e2e                 # Playwright: edit → Send-only training → undo
```

*(Optional Hugging Face upgrade: set `ENABLE_HF_NER=1` and `ENABLE_HF_EMBEDDINGS=1` after installing `transformers`, `sentence-transformers`, and `torch`.)*

---

## 🧩 Multi-Platform Companions

All platforms share the exact same routing policy ([policy/routing-policy.json](policy/routing-policy.json)) and Firestore schema (`users/{uid}/notes/{noteId}`).

| Platform | Folder | Local AI Engine | How to Run |
|---|---|---|---|
| **Web PWA** | Root ([index.html](index.html), [app.js](app.js)) | Chrome Gemini Nano | `python3 -m http.server 3000` |
| **Chrome Extension** | [extension/](extension/) | Chrome Gemini Nano | `cd extension && npm install && npm run build`, then load unpacked in `chrome://extensions` |
| **Android** | [platforms/android/](platforms/android/) | Same web app + your own LLM API | The APK hosts the real web UI (Archweb look, every web feature) in a WebView bundled from the repo root. Build with `cd platforms/android && gradle :app:assembleDebug` (Android SDK 35 + JDK 17+), or open in Android Studio — no `google-services.json` needed |
| **iOS** | [platforms/ios/](platforms/ios/) | Apple Foundation Models | Open `Package.swift` in Xcode 16+ (iOS 18+), add `GoogleService-Info.plist` |

---

## 🎯 How Routing & Privacy Work

| Sensitivity | `InferenceMode` | Cloud AI | Firestore Sync | Best For |
|---|---|---|---|---|
| **Hybrid Smart** | `PREFER_ON_DEVICE` | Fallback only, after local redaction | Yes | Daily questions, summaries |
| **Long / Multimodal** | `PREFER_IN_CLOUD` | Preferred, with local redaction | Yes | Long docs, image analysis, synthesis |

### Built-in safety and UX
- **Pre-flight PII firewall** ([src/pii.js](src/pii.js)): detects emails, IBANs, SSNs, Luhn-valid cards, phones, IPv4s, MRNs, DOBs, health IDs, and API keys/JWTs. Replaces them with reversible local tokens before cloud inference.
- **Local visual blur** ([src/ai-engine.js](src/ai-engine.js), [guard/vision.py](guard/vision.py)): attached images can be blurred locally through the Python Guard before cloud egress; manual blur boxes are supported in the UI.
- **PDF redaction + local library** ([PdfRedactor/](PdfRedactor/), [src/pdf-library.js](src/pdf-library.js)): every uploaded PDF is redacted by the local PdfRedactor service before use. Redacted PDFs are stored in a browser-local IndexedDB library; click **PDF library** in the composer to pick one before sending. `python3 run.py` starts the redactor automatically (configure its URL in Vault).
- **Downloadable standalone features**: each anon feature can be downloaded on its own into the app from the Vault (text PII firewall, visual blur shield, PDF redactor, local guard, Onionize/Tor). Packages are stored in this browser's IndexedDB, not saved as files; installed features show their status and can be removed in Vault. Packages live in `features/` and are rebuilt with `python3 tools/build_feature_bundles.py`.
- **Editable redaction workflow**: text highlights have per-entity label pickers plus undo/redo (`Ctrl+Z` / `Ctrl+Shift+Z`), and the blur studio can relabel or remove every region sharing a label in one action ([src/manual-boxes.js](src/manual-boxes.js)). Edits stay local until Send.
- **Routing trace & telemetry** ([src/telemetry.js](src/telemetry.js)): inspect on-device ratio, protected items, latency, and the last routing decision. Telemetry sent to Firestore contains no prompt/body content.
- **Firestore hard invariant** ([firestore.rules](firestore.rules), [src/firebase-service.js](src/firebase-service.js)): uploads are written with `private == false`.
---

## 🛠 Troubleshooting

- **Module loading error when opening `index.html` directly (`file://`)**: Always serve over HTTP (`python3 -m http.server 3000` or `npx serve -l 3000 .`) because browsers block ES modules and Service Workers on `file://`.
- **`Error: Firebase AI Logic is not configured yet`**: Make sure you copied `firebase-config.example.js` to `firebase-config.js` and replaced all `YOUR_*` placeholders.
- **403 / App Check error on AI calls**: Verify `DEBUG_APPCHECK = true` in `firebase-config.js` and add the debug token from your browser console into Firebase Console → App Check → Manage debug tokens.
- **PDF redaction fails / "PDF redactor unreachable"**: `python3 run.py` starts PdfRedactor on port 8000 by default. If you run it separately use `cd PdfRedactor && ./deploy.sh`. Set the correct URL in Vault → **PDF Redactor URL** (default `http://127.0.0.1:8000`). Ollama is optional — regex-based redaction works without it.

---

## Devpost submission checklist

For GenHacks, include:

- **Project description**: problem, hybrid AI routing, privacy guarantees, and Firebase products used.
- **Demo video (<3 min, YouTube/Vimeo, embeddable)**: show PII/blur preview, cloud fallback, and diagnostics/trace.
- **Public repo link**: this repository.
- **Track**: **AI, Agentic Systems, Cybersecurity, and Dev Tools** (also strong fit for Healthcare & Environmental).
- **Built with**: JavaScript, Python, Android Kotlin/Compose, SAM 3, scikit-learn, spaCy, PyMuPDF, WebCrypto.

## Project structure

```text
├── index.html                  # ChatGPT-style web chat UI
├── styles.css                  # Responsive ChatGPT-inspired theme
├── app.js                      # Chat state, routing UI, vault, sync, telemetry
├── manifest.webmanifest & sw.js# Offline PWA shell
├── firebase-config.example.js  # Copy to firebase-config.js
├── firebase.json               # Firebase Hosting & Firestore config
├── firestore.rules             # Server-side block on private note uploads
├── policy/routing-policy.json  # Shared hybrid routing policy
├── src/
│   ├── ai-engine.js            # Firebase AI Logic runner (streaming, multimodal, blur prep)
│   ├── router.js               # Hybrid InferenceMode policy router
│   ├── pii.js                  # Browser PII firewall + reversible tokenization
│   ├── manual-boxes.js         # Manual blur region labels + batch relabel/remove
│   ├── crypto-vault.js         # WebCrypto PBKDF2 + AES-GCM vault
│   ├── search.js               # Offline TF-IDF semantic search
│   ├── telemetry.js            # Local + anonymized cloud telemetry
│   └── firebase-service.js     # App Check, Remote Config, Auth, Firestore
├── guard/                      # Optional local Python Guard microservice
├── tests/test_guard.py         # Pytest suite for PII, search, training & HTTP endpoints
├── tests/frontend/             # node:test suites for PII tokens, region labels & training FIFO
├── tests/e2e/                  # Playwright: labels, Send-only training, undo/reset
├── extension/                  # Chrome Extension (Manifest V3 Side Panel)
├── platforms/
│   ├── android/                # Kotlin + Jetpack Compose + Gemini Nano
│   └── ios/                    # SwiftUI + Apple Foundation Models
└── DEMO_SCRIPT.md              # 3-minute demo walkthrough
```

## License
Apache License 2.0 — see [LICENSE](LICENSE).
