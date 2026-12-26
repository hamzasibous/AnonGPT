# Local PDF Redactor

A small FastAPI service that accepts a PDF (or plain text) and returns it with
personally identifiable information **actually removed**, using a local
[Ollama](https://ollama.com) model. No cloud APIs are used.

> **Real redaction, not black boxes.** PyMuPDF's redaction API deletes the
> underlying text and blanks image pixels in the marked area. Copy/paste and
> `pdftotext` will not recover the removed content.

## Features

- `POST /redact/pdf` — multipart upload → redacted PDF bytes (true redaction).
- `POST /redact/text` — JSON text in → redacted text with a findings report.
- Local PII detection via Ollama (names, addresses, IDs, etc.).
- Deterministic regex safety net for emails, phone numbers, SSNs, credit-card
  numbers and IPv4 addresses.
- Tesseract OCR for scanned / image-only PDFs.
- Optional metadata/XMP scrubbing and annotation removal.
- Per-request overrides (model, OCR, regex, LLM, replacement text) via form fields.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/download) running locally with a model pulled
- Tesseract OCR (`tesseract-ocr` and the language packs you need)

```bash
# Debian/Ubuntu
sudo apt-get install -y tesseract-ocr tesseract-ocr-fra   # add languages as needed

# macOS
brew install tesseract
```

## Setup & deploy (toggler)

Install Ollama and pull a model first (see Requirements above), then use the
one-command deploy script:

```bash
cd PdfRedactor
chmod +x deploy.sh

./deploy.sh                 # start if stopped, STOP if running
./deploy.sh status          # is it up?
./deploy.sh logs            # tail logs/pdf-redactor.log
./deploy.sh restart         # stop + start
./deploy.sh foreground      # run in this terminal (Ctrl-C to stop)

./deploy.sh --pull-model    # start and pull OLLAMA_MODEL if missing
./deploy.sh --start-ollama  # start `ollama serve` automatically if unreachable
./deploy.sh --port 9000     # override bind port
```

On first run the script creates `.venv` from `.env.example`, installs
`requirements.txt`, checks Tesseract/Ollama, then starts the API in the
background and writes its PID to `.pdf-redactor.pid`. Running it again stops
the server. If Ollama is unavailable the API still starts and falls back to
regex-only redaction (with a warning).

Open <http://127.0.0.1:8000/docs> for the interactive Swagger UI.

Alternative deployment targets (also toggles):

```bash
./deploy.sh service   # toggle a systemd --user service (persists across reboots)
./deploy.sh docker    # toggle a Docker container
./deploy.sh check     # prerequisites only, no start/stop
```

## Usage

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Redact plain text

```bash
curl -X POST http://127.0.0.1:8000/redact/text \
  -H 'Content-Type: application/json' \
  -d '{"text": "Contact Jane Doe at jane.doe@example.com or 555-123-4567."}'
```

```json
{
  "redacted_text": "Contact [REDACTED] at [REDACTED] or [REDACTED].",
  "findings": [
    {"text": "Jane Doe", "label": "NAME", "source": "llm", "count": 1},
    {"text": "jane.doe@example.com", "label": "EMAIL", "source": "regex", "count": 1},
    {"text": "555-123-4567", "label": "PHONE", "source": "regex", "count": 1}
  ],
  "warning": null
}
```

### Redact a PDF

```bash
curl -X POST http://127.0.0.1:8000/redact/pdf \
  -F 'file=@patient-record.pdf' \
  -o redacted.pdf
```

Useful form fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `model` | string | Override the Ollama model for this request |
| `ocr` | bool | Force OCR on/off (`true` / `false`) |
| `regex` | bool | Enable/disable deterministic patterns |
| `llm` | bool | Enable/disable model-based detection |
| `replacement` | string | Text drawn inside the black box (empty = plain box) |
| `scrub_metadata` | bool | Clear PDF metadata and XMP |
| `return_report` | bool | Return JSON findings instead of the PDF bytes |

Example with overrides and a JSON report:

```bash
curl -X POST http://127.0.0.1:8000/redact/pdf \
  -F 'file=@scan.pdf' \
  -F 'ocr=true' \
  -F 'llm=false' \
  -F 'replacement=[REDACTED]' \
  -F 'return_report=true'
```

If the LLM is unavailable, the API still redacts using regexes and reports the
problem in a `warning` (or `X-Warnings` header) rather than failing the request.

## Configuration

All settings come from environment variables — see `.env.example`. The most
important ones:

- `OLLAMA_HOST`, `OLLAMA_MODEL` — local model endpoint and tag.
- `LLM_ENABLED` / `REGEX_ENABLED` — detection sources.
- `OCR_ENABLED`, `OCR_LANG`, `OCR_DPI` — scanned-document handling.
- `REPLACEMENT_TEXT`, `FILL_COLOR` — redaction appearance.
- `SCRUB_METADATA`, `REMOVE_ANNOTATIONS` — privacy hygiene.
- `MAX_UPLOAD_MB` — upload size cap.

The app loads `.env` only if you export it into the process environment (via
`source .env` as above, or your process manager). To load it automatically, add
`python-dotenv` and call `load_dotenv()` in `app/config.py`.

## Docker (optional)

`./deploy.sh docker` builds the image and toggles a container named
`pdf-redactor`. It rewrites `OLLAMA_HOST=...localhost...` to
`host.docker.internal` automatically so the container can reach Ollama on the
host. On Linux, Ollama must listen on all interfaces
(`OLLAMA_HOST=0.0.0.0:11434`) for that to work. `./deploy.sh stop` also removes
the container; `./deploy.sh logs` shows its logs.

## Tests

```bash
python -m pytest tests -q
```

The tests use a fake findings list (no Ollama needed) and assert that the
sensitive strings are gone from the extracted text of the output PDF.

## Limitations / notes

- Always visually inspect the output before sharing. Redaction based on model
  output can miss context-dependent values; the regex + LLM combination lowers
  that risk but does not eliminate it.
- LLMs may return slightly altered strings. The detector only accepts findings
  that match verbatim text in the document, so altered suggestions are skipped.
- OCR quality depends on scan resolution; low-confidence words are ignored.
- If you need certified redaction for legal/compliance use, add a human review
  step and validate against your jurisdiction's requirements.
