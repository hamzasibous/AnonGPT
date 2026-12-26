#!/usr/bin/env python3
"""Build one downloadable ZIP per anon feature for the Vault's download list.

Run from anywhere:  python3 tools/build_feature_bundles.py

Each bundle contains only the source files for that feature plus a short README,
so a user can take a single privacy feature without the rest of AnonGPT.
"""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "features"
OUT.mkdir(exist_ok=True)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def write_bundle(name: str, files: dict[str, str], readme: str, readme_name: str = "README.md") -> None:
    target = OUT / f"{name}.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as zf:
        for arcname, content in files.items():
            zf.writestr(f"{name}/{arcname}", content)
        zf.writestr(f"{name}/{readme_name}", readme)
    print(f"{target.relative_to(ROOT)}  ({target.stat().st_size:,} bytes)")


# 1. Text PII firewall ------------------------------------------------------
write_bundle(
    "anon-text-pii",
    {
        "pii.js": read("src/pii.js"),
        "demo.html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Text PII Firewall — standalone</title></head>
<body><h1>Text PII Firewall</h1>
<textarea id="in" rows="6" cols="80">Email jane@example.com or call 555-123-4567.</textarea><br>
<button id="go">Tokenize locally</button>
<pre id="out"></pre>
<script type="module">
import { scanAndTokenize, rehydrateText } from "./pii.js";
document.getElementById("go").onclick = async () => {
  const r = await scanAndTokenize(document.getElementById("in").value);
  document.getElementById("out").textContent =
    "Safe text:\\n" + r.safeBody + "\\n\\nFindings:\\n" + JSON.stringify(r.findings, null, 2) +
    "\\n\\nRehydrated:\\n" + rehydrateText(r.safeBody, r.tokenMap);
};
</script></body></html>
""",
    },
    """# AnonGPT Text PII Firewall (standalone)

100% local, reversible pseudonymization of emails, phones, SSNs, IBANs,
Luhn-valid cards, MRNs, DOBs, health IDs and API keys. No network calls.

- `pii.js` — the browser module (no dependencies). Import `scanAndTokenize`,
  `scanAndTokenizeExplicit`, `rehydrateText`.
- `demo.html` — open through a local HTTP server (`python3 -m http.server`)
  and click "Tokenize locally".

Tokens look like `email_aef45c45`. Keep `tokenMap` locally to restore them.
""",
)

# 2. Visual blur shield -----------------------------------------------------
write_bundle(
    "anon-visual-blur",
    {
        "vision.py": read("guard/vision.py"),
        "sam3_worker.py": read("tools/sam3_worker.py"),
        "install_sam3.py": read("tools/install_sam3.py"),
        "requirements.txt": read("guard/requirements.txt"),
    },
    """# AnonGPT Visual Blur Shield (standalone)

Local SAM 3 detection and blurring of faces, barcodes, wristbands, patient
labels, IDs and signatures. Images never leave the machine.

- `vision.py` — `VisualPHIGuard`, usable directly from Python.
- `sam3_worker.py` / `install_sam3.py` — SAM 3 worker and local installer.
- `requirements.txt` — install with `pip install -r requirements.txt`.

The module has no AnonGPT-internal imports. SAM 3 runs in an isolated venv
(install it with `tools/install_sam3.py`); OpenCV is used only for image
utilities, never as a detection engine.
""",
)

# 3. PDF redaction ----------------------------------------------------------
pdf_skip = {".venv", "logs", "__pycache__", ".pytest_cache"}
pdf_files: dict[str, str] = {}
for path in sorted((ROOT / "PdfRedactor").rglob("*")):
    if not path.is_file():
        continue
    if any(part in pdf_skip for part in path.parts) or path.name.endswith(".pid"):
        continue
    if path.name == ".env":
        continue  # ship .env.example instead
    arc = str(path.relative_to(ROOT / "PdfRedactor"))
    pdf_files[arc] = path.read_text(encoding="utf-8", errors="replace")

write_bundle(
    "anon-pdf-redactor",
    pdf_files,
    """# AnonGPT PDF Redactor (standalone)

Local FastAPI service that removes sensitive text from uploaded PDFs.
Regex detection works offline; an optional local Ollama model adds context
awareness. No data leaves the host.

Start with `./deploy.sh` (it creates a venv and installs requirements), then
POST a file to `/redact/pdf` for bytes or `/redact/pdf/full` for bytes plus
redacted text. See `SERVICE-README.md` and `/docs` once running.
""",
        readme_name="DOWNLOAD-NOTES.md",
    )

# 4. Local privacy guard ----------------------------------------------------
guard_files = {
    p.name: p.read_text(encoding="utf-8")
    for p in sorted((ROOT / "guard").glob("*.py"))
}
guard_files["requirements.txt"] = read("guard/requirements.txt")
write_bundle(
    "anon-local-guard",
    guard_files,
    """# AnonGPT Local Privacy Guard (standalone)

The local ASGI service behind the text firewall, visual blur and semantic
search. Runs entirely on the user's machine.

Start with `python3 -m uvicorn server:app --host 127.0.0.1 --port 8787`
after installing `requirements.txt`. The web app points at this URL from
Vault → "Local Privacy Guard URL".
""",
)

# 5. Onionize / Tor ---------------------------------------------------------
write_bundle(
    "anon-onionize",
    {
        "tor-config.js": read("src/llm-service.js"),
    },
    """# AnonGPT Onionize / Tor (standalone)

The browser-side Tor settings used by AnonGPT: `loadTorConfig`,
`saveTorConfig`, `isTorEnabled` and the `/tor` guard proxy route.

`tor-config.js` is the source module (`src/llm-service.js`) that stores the
configuration locally. When Onionize is enabled, LLM requests are routed
through the local guard's `/tor` endpoint using the configured proxy or
bridges. Keep this local; do not paste API keys into bridge strings.
""",
)

print("Done. Bundles are in features/ — rerun this script after changing source.")
