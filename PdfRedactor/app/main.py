"""FastAPI application for local PDF / text redaction.

Endpoints:
  GET  /health        - check the local Ollama connection and model
  POST /redact/text   - JSON text in, JSON redacted text out
  POST /redact/pdf    - PDF upload in, truly redacted PDF bytes out
"""

from __future__ import annotations

import base64
from typing import Annotated

import fitz
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import Settings, settings
from .detector import detect_findings, summarize, to_spans, to_spans
from .llm import OllamaClient, OllamaError
from .pdf_redactor import analyze_pdf, apply_redactions

app = FastAPI(
    title="Local PDF Redactor",
    description="Redact PII from PDFs and plain text using a local Ollama model.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

client = OllamaClient(
    host=settings.ollama_host,
    model=settings.ollama_model,
    timeout=settings.ollama_timeout,
    max_tokens=settings.max_output_tokens,
)


class TextRequest(BaseModel):
    text: str = Field(min_length=1)
    regex: bool | None = None
    ner: bool | None = None
    llm: bool | None = None
    model: str | None = None
    replacement: str = "[REDACTED]"


def _effective_settings(**overrides) -> Settings:
    return settings.with_overrides(**overrides)


def _header_safe(value: str) -> str:
    """HTTP headers must be latin-1; model-provided labels are untrusted."""
    return value.encode("latin-1", "replace").decode("latin-1")


def _is_pdf(data: bytes) -> bool:
    return b"%PDF" in data[:1024]


def _check_upload(data: bytes) -> None:
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb} MB limit",
        )
    if not _is_pdf(data):
        raise HTTPException(status_code=400, detail="File does not look like a PDF")
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.page_count == 0:
                raise HTTPException(status_code=400, detail="PDF has no pages")
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not open PDF: {exc}") from exc


@app.get("/health")
def health() -> JSONResponse:
    # Optional Ollama status (only relevant when LLM detection is enabled).
    models = client.tags(settings.health_timeout) if settings.llm_enabled else None
    reachable = models is not None
    model_present = reachable and any(
        str(entry.get("name", "")) == settings.ollama_model
        or str(entry.get("name", "")).split(":")[0] == settings.ollama_model.split(":")[0]
        for entry in (models or [])
    )
    ner_mode = None
    if settings.ner_enabled:
        try:
            from .detector import _get_pii_guard

            guard = _get_pii_guard()
            ner_mode = getattr(guard, "ner_mode", None) if guard else "unavailable"
        except Exception:
            ner_mode = "unavailable"
    status = "ok" if (not settings.llm_enabled or reachable) else "degraded"
    return JSONResponse(
        content={
            "status": status,
            "ollama_host": settings.ollama_host,
            "ollama_reachable": reachable,
            "model": settings.ollama_model,
            "model_present": model_present,
            "ocr_enabled": settings.ocr_enabled,
            "regex_enabled": settings.regex_enabled,
            "ner_enabled": settings.ner_enabled,
            "ner_mode": ner_mode,
            "llm_enabled": settings.llm_enabled,
        },
        status_code=200 if status == "ok" else 503,
    )


@app.post("/redact/text")
def redact_text(request: TextRequest) -> JSONResponse:
    effective = _effective_settings(
        regex_enabled=request.regex,
        ner_enabled=request.ner,
        llm_enabled=request.llm,
    )
    findings, warnings = detect_findings(
        request.text,
        effective,
        client,
        use_regex=request.regex,
        use_ner=request.ner,
        use_llm=request.llm,
        model=request.model,
    )
    spans = to_spans(request.text, findings)

    redacted = request.text
    for span in reversed(spans):
        redacted = redacted[: span.start] + request.replacement + redacted[span.end :]

    return JSONResponse(
        content={
            "redacted_text": redacted,
            "findings": summarize(findings, spans),
            "warning": " ".join(warnings) if warnings else None,
        }
    )


def _redact_text_with_spans(text: str, findings, replacement: str) -> str:
    """Replace detected spans for the text preview sent alongside a PDF."""
    spans = to_spans(text, findings)
    redacted = text
    for span in reversed(spans):
        redacted = redacted[: span.start] + replacement + redacted[span.end :]
    return redacted


def _process_pdf(
    data: bytes,
    effective: Settings,
    model: str | None,
    regex: bool | None,
    ner: bool | None,
    llm: bool | None,
):
    """Blocking pipeline, executed in a worker thread by the endpoint."""
    analysis = analyze_pdf(data, effective)
    findings, warnings = detect_findings(
        analysis.text,
        effective,
        client,
        use_regex=regex,
        use_ner=ner,
        use_llm=llm,
        model=model,
    )
    redacted_bytes, report = apply_redactions(data, findings, effective, analysis)
    return redacted_bytes, report, findings, warnings, analysis


@app.post("/redact/pdf")
async def redact_pdf(
    file: Annotated[UploadFile, File(description="PDF file to redact")],
    model: Annotated[str | None, Form()] = None,
    ocr: Annotated[bool | None, Form()] = None,
    regex: Annotated[bool | None, Form()] = None,
    ner: Annotated[bool | None, Form()] = None,
    llm: Annotated[bool | None, Form()] = None,
    replacement: Annotated[str | None, Form()] = None,
    scrub_metadata: Annotated[bool | None, Form()] = None,
    return_report: Annotated[bool, Form()] = False,
) -> Response:
    data = await file.read()
    _check_upload(data)

    effective = _effective_settings(
        ollama_model=model,
        ocr_enabled=ocr,
        regex_enabled=regex,
        ner_enabled=ner,
        llm_enabled=llm,
        replacement=replacement,
        scrub_metadata=scrub_metadata,
    )

    try:
        redacted_bytes, report, findings, warnings, _analysis = await run_in_threadpool(
            _process_pdf, data, effective, model, regex, ner, llm
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Redaction failed: {exc}") from exc

    labels = sorted({_header_safe(finding.label) for finding in findings})
    if return_report:
        return JSONResponse(
            content={
                "report": report,
                "findings": [
                    {"text": f.text, "label": f.label, "source": f.source}
                    for f in findings
                ],
                "warning": " ".join(warnings) if warnings else None,
            }
        )

    headers = {
        "Content-Disposition": 'attachment; filename="redacted.pdf"',
        "X-Redactions": str(report["total_rects"]),
        "X-Redaction-Labels": ",".join(labels),
    }
    if warnings:
        headers["X-Warnings"] = _header_safe(" ".join(warnings)[:400])

    return Response(content=redacted_bytes, media_type="application/pdf", headers=headers)


@app.post("/redact/pdf/full")
async def redact_pdf_full(
    file: Annotated[UploadFile, File(description="PDF file to redact")],
    model: Annotated[str | None, Form()] = None,
    ocr: Annotated[bool | None, Form()] = None,
    regex: Annotated[bool | None, Form()] = None,
    ner: Annotated[bool | None, Form()] = None,
    llm: Annotated[bool | None, Form()] = None,
    replacement: Annotated[str | None, Form()] = None,
    scrub_metadata: Annotated[bool | None, Form()] = None,
    text_replacement: Annotated[str, Form()] = "[REDACTED]",
) -> JSONResponse:
    """Redact a PDF and return the bytes plus redacted text for chat context.

    The PDF bytes are base64-encoded in JSON so the browser can save them to the
    local PDF library and include the redacted text in the LLM prompt.
    """
    data = await file.read()
    _check_upload(data)

    effective = _effective_settings(
        ollama_model=model,
        ocr_enabled=ocr,
        regex_enabled=regex,
        ner_enabled=ner,
        llm_enabled=llm,
        replacement=replacement,
        scrub_metadata=scrub_metadata,
    )

    try:
        redacted_bytes, report, findings, warnings, analysis = await run_in_threadpool(
            _process_pdf, data, effective, model, regex, ner, llm
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Redaction failed: {exc}") from exc

    spans = to_spans(analysis.text, findings)
    return JSONResponse(
        content={
            "pdf_base64": base64.b64encode(redacted_bytes).decode("ascii"),
            "redacted_text": _redact_text_with_spans(analysis.text, findings, text_replacement),
            "text": analysis.text,
            "spans": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": analysis.text[s.start:s.end],
                    "label": s.finding.label,
                    "source": s.finding.source,
                }
                for s in spans
            ],
            "report": report,
            "findings": [
                {"text": f.text, "label": f.label, "source": f.source}
                for f in findings
            ],
            "warning": " ".join(warnings) if warnings else None,
        }
    )
