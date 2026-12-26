"""Smoke tests: no Ollama required."""

from __future__ import annotations

from dataclasses import replace

import fitz

from app.config import Settings
from app.detector import Finding, find_all, regex_findings
from app.pdf_redactor import analyze_pdf, apply_redactions


def _make_pdf(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Patient: Jane Doe", fontsize=12)
    page.insert_text((72, 120), "Email: jane.doe@example.com", fontsize=12)
    page.insert_text((72, 140), "Phone: 555-123-4567", fontsize=12)
    path = tmp_path / "sample.pdf"
    doc.save(path)
    doc.close()
    return path


def test_regex_detector():
    text = "Mail jane.doe@example.com or call 555-123-4567. SSN 123-45-6789."
    labels = {finding.label for finding in regex_findings(text)}
    assert {"EMAIL", "PHONE", "SSN"} <= labels


def test_find_all_indices():
    text = "Jane DOE\n jane   doe"
    spans = find_all(text, "jane doe")
    assert len(spans) == 2
    for start, end in spans:
        assert text[start:end].lower().replace("\n", " ").split() == ["jane", "doe"]


def test_true_redaction_removes_text(tmp_path):
    path = _make_pdf(tmp_path)
    data = path.read_bytes()
    settings = replace(Settings(), ocr_enabled=False, llm_enabled=False)

    analysis = analyze_pdf(data, settings)
    assert "Jane Doe" in analysis.text

    findings = [
        Finding("Jane Doe", "NAME", "test"),
        Finding("jane.doe@example.com", "EMAIL", "test"),
        Finding("555-123-4567", "PHONE", "test"),
    ]
    redacted, report = apply_redactions(data, findings, settings, analysis)

    with fitz.open(stream=redacted, filetype="pdf") as doc:
        text = doc[0].get_text()
    assert "Jane Doe" not in text
    assert "jane.doe@example.com" not in text
    assert "555-123-4567" not in text
    assert report["total_rects"] > 0
