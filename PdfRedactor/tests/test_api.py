"""API-level smoke tests (LLM disabled, so no local model is needed)."""

from __future__ import annotations

import fitz
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_shape():
    response = client.get("/health")
    assert response.status_code in {200, 503}
    assert "ollama_reachable" in response.json()


def test_text_endpoint():
    response = client.post(
        "/redact/text",
        json={
            "text": "Reach jane@example.com or 555-123-4567.",
            "llm": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "jane@example.com" not in body["redacted_text"]
    assert "555-123-4567" not in body["redacted_text"]
    assert {item["label"] for item in body["findings"]} == {"EMAIL", "PHONE"}


def test_pdf_endpoint_truly_removes_text():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Email: jane@example.com", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/redact/pdf",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"llm": False, "ocr": "false"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["x-redactions"] == "1"

    with fitz.open(stream=response.content, filetype="pdf") as result:
        assert "jane@example.com" not in result[0].get_text()


def test_pdf_full_endpoint_returns_redacted_pdf_and_text():
    import base64

    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Email: jane@example.com", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/redact/pdf/full",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"llm": False, "ocr": "false", "text_replacement": "[REDACTED]"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "jane@example.com" not in body["redacted_text"]
    assert "[REDACTED]" in body["redacted_text"]
    assert body["report"]["total_rects"] == 1
    result_bytes = base64.b64decode(body["pdf_base64"])
    with fitz.open(stream=result_bytes, filetype="pdf") as result:
        assert "jane@example.com" not in result[0].get_text()


def test_pdf_endpoint_report_mode():
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Email: jane@example.com", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/redact/pdf",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"llm": False, "ocr": "false", "return_report": "true"},
    )
    assert response.status_code == 200
    assert response.json()["report"]["total_rects"] == 1


def test_rejects_non_pdf():
    response = client.post(
        "/redact/pdf",
        files={"file": ("bad.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400
