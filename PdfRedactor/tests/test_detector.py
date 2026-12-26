"""Detector tests with a stubbed local model (no Ollama needed)."""

from __future__ import annotations

from dataclasses import replace

from app.config import Settings
from app.detector import chunk_text, llm_findings
from app.llm import parse_json_loose


class StubClient:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls = 0

    def generate_json(self, prompt: str, model: str | None = None) -> str:
        self.calls += 1
        return self.replies[min(self.calls - 1, len(self.replies) - 1)]


def test_parse_json_loose_handles_fences_and_prose():
    raw = 'Here you go:\n```json\n[{"text": "Jane Doe", "type": "NAME"}]\n```\n'
    assert parse_json_loose(raw) == [{"text": "Jane Doe", "type": "NAME"}]


def test_llm_findings_keeps_only_verbatim_text():
    text = "Patient: Jane Doe. Email: jane@example.com"
    reply = """[
      {"text": "Jane Doe", "type": "NAME"},
      {"text": "Jon Du", "type": "NAME"},
      {"text": "jane@example.com", "type": "EMAIL", "reason": "ignored"}
    ]"""
    findings, warnings = llm_findings(
        text, StubClient([reply]), replace(Settings())
    )
    assert not warnings
    assert [item.text for item in findings] == ["Jane Doe", "jane@example.com"]
    assert {item.label for item in findings} == {"NAME", "EMAIL"}


def test_llm_findings_failure_degrades_to_warning():
    class BrokenClient:
        def generate_json(self, prompt: str, model: str | None = None) -> str:
            raise RuntimeError("connection refused")

    findings, warnings = llm_findings("Some text", BrokenClient(), replace(Settings()))
    assert findings == []
    assert warnings and "connection refused" in warnings[0]


def test_chunking_respects_limits():
    text = "A sentence. " * 1000
    chunks = chunk_text(text, size=200, max_chars=500)
    assert chunks
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert "A sentence." in chunks[-1]
