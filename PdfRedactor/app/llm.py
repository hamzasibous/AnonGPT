"""Tiny Ollama client.

Ollama exposes a plain HTTP API, so we only need ``httpx``. Everything is
synchronous on purpose: the API endpoints run the CPU/PDF work in a thread
pool via FastAPI, and a single short-lived client keeps things simple.
"""

from __future__ import annotations

import json
from typing import Any

import httpx


class OllamaError(RuntimeError):
    """Raised when the local Ollama server cannot be used."""


def parse_json_loose(raw: str) -> Any:
    """Parse a JSON value from a model reply that may include prose/fences."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for opener in ("[", "{"):
        idx = text.find(opener)
        while idx != -1:
            try:
                value, _ = decoder.raw_decode(text[idx:])
                return value
            except json.JSONDecodeError:
                idx = text.find(opener, idx + 1)
    raise ValueError("Model did not return valid JSON")


class OllamaClient:
    def __init__(
        self,
        host: str,
        model: str,
        timeout: float = 180.0,
        max_tokens: int = 2048,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self._client = httpx.Client(base_url=self.host, timeout=timeout)

    def tags(self, timeout: float = 3.0) -> list[dict] | None:
        """One GET /api/tags; None when Ollama is unreachable or replies badly."""
        try:
            response = self._client.get("/api/tags", timeout=timeout)
            response.raise_for_status()
            return response.json().get("models", [])
        except (httpx.HTTPError, ValueError):
            return None

    def is_reachable(self, timeout: float = 3.0) -> bool:
        return self.tags(timeout) is not None

    def has_model(self, model: str | None = None, timeout: float = 3.0) -> bool:
        name = model or self.model
        models = self.tags(timeout)
        if models is None:
            return False
        return any(
            str(entry.get("name", "")) == name
            or str(entry.get("name", "")).split(":")[0] == name.split(":")[0]
            for entry in models
        )

    def generate_json(self, prompt: str, model: str | None = None) -> str:
        payload = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_predict": self.max_tokens,
            },
        }
        try:
            response = self._client.post("/api/generate", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.host}: {exc}") from exc
        try:
            return str(response.json().get("response", ""))
        except ValueError as exc:
            raise OllamaError("Ollama returned a non-JSON response") from exc
