"""Configuration loaded from environment variables.

Nothing here talks to the network; it is just typed access to ``os.environ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() else default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() else default


def _get_rgb(name: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        parts = tuple(float(p.strip()) for p in raw.split(","))
        if len(parts) == 3 and all(0.0 <= p <= 1.0 for p in parts):
            return parts  # type: ignore[return-value]
    except ValueError:
        pass
    return default


@dataclass(frozen=True)
class Settings:
    # Local Ollama instance. No data leaves this host if Ollama is local.
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_timeout: float = 180.0
    health_timeout: float = 3.0
    max_output_tokens: int = 2048

    # Upload / document limits
    max_upload_mb: int = 25
    llm_chunk_chars: int = 5000
    llm_max_chars: int = 60000

    # Detection
    regex_enabled: bool = True
    ner_enabled: bool = True
    llm_enabled: bool = False

    # OCR for image-only / scanned pages
    ocr_enabled: bool = True
    ocr_lang: str = "eng"
    ocr_dpi: int = 200
    ocr_min_confidence: int = 30
    ocr_min_chars: int = 20  # OCR a page if it has fewer native text characters

    # Redaction appearance / hygiene
    replacement: str = ""  # "" = plain black box; e.g. "[REDACTED]"
    fill_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scrub_metadata: bool = True
    remove_annotations: bool = True

    allowed_origins: list[str] = field(default_factory=lambda: ["*"])

    @classmethod
    def from_env(cls) -> "Settings":
        origins = os.getenv("ALLOWED_ORIGINS", "*")
        return cls(
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            ollama_timeout=_get_float("OLLAMA_TIMEOUT", 180.0),
            health_timeout=_get_float("HEALTH_TIMEOUT", 3.0),
            max_output_tokens=_get_int("MAX_OUTPUT_TOKENS", 2048),
            max_upload_mb=_get_int("MAX_UPLOAD_MB", 25),
            llm_chunk_chars=_get_int("LLM_CHUNK_CHARS", 5000),
            llm_max_chars=_get_int("LLM_MAX_CHARS", 60000),
            regex_enabled=_get_bool("REGEX_ENABLED", True),
            ner_enabled=_get_bool("NER_ENABLED", True),
            llm_enabled=_get_bool("LLM_ENABLED", False),
            ocr_enabled=_get_bool("OCR_ENABLED", True),
            ocr_lang=os.getenv("OCR_LANG", "eng"),
            ocr_dpi=_get_int("OCR_DPI", 200),
            ocr_min_confidence=_get_int("OCR_MIN_CONFIDENCE", 30),
            ocr_min_chars=_get_int("OCR_MIN_CHARS", 20),
            replacement=os.getenv("REPLACEMENT_TEXT", ""),
            fill_color=_get_rgb("FILL_COLOR", (0.0, 0.0, 0.0)),
            scrub_metadata=_get_bool("SCRUB_METADATA", True),
            remove_annotations=_get_bool("REMOVE_ANNOTATIONS", True),
            allowed_origins=[o.strip() for o in origins.split(",") if o.strip()] or ["*"],
        )

    def with_overrides(self, **changes: Any) -> "Settings":
        """Return a copy with request-level overrides applied."""
        clean = {k: v for k, v in changes.items() if v is not None}
        return replace(self, **clean)


settings = Settings.from_env()
