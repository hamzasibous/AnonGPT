"""PDF text extraction and *true* redaction.

Drawing black rectangles on top of text is not redaction: the original text is
still copyable and extractable. This module uses PyMuPDF's redaction API, which
removes the underlying text and (for scanned pages) blanks the image pixels.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Sequence

import fitz
import pytesseract
from PIL import Image

from .config import Settings
from .detector import Finding


@dataclass(frozen=True)
class Word:
    rect: fitz.Rect
    text: str
    source: str  # "text" | "ocr"


@dataclass
class PdfAnalysis:
    text: str
    words_by_page: list[list[Word]]
    sources_by_page: list[str]


# --------------------------------------------------------------------------- #
# Word extraction
# --------------------------------------------------------------------------- #


def _ocr_words(page: fitz.Page, settings: Settings) -> list[Word]:
    """Recognise words on an image-only page using local Tesseract OCR."""
    pixmap = page.get_pixmap(dpi=settings.ocr_dpi, alpha=False)
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))

    data = pytesseract.image_to_data(
        image,
        lang=settings.ocr_lang,
        config="--psm 6",
        output_type=pytesseract.Output.DICT,
    )

    scale = 72.0 / settings.ocr_dpi  # pixels -> PDF points
    words: list[Word] = []
    for index, raw_text in enumerate(data.get("text", [])):
        text = str(raw_text).strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError, IndexError):
            continue
        if confidence < settings.ocr_min_confidence:
            continue

        left = float(data["left"][index])
        top = float(data["top"][index])
        width = float(data["width"][index])
        height = float(data["height"][index])
        rect = fitz.Rect(
            left * scale,
            top * scale,
            (left + width) * scale,
            (top + height) * scale,
        )
        words.append(Word(rect, text, "ocr"))
    return words


def page_words(page: fitz.Page, settings: Settings) -> tuple[list[Word], str]:
    """Return words for a page, using OCR when there is no usable text layer."""
    native = [
        Word(fitz.Rect(*item[:4]), str(item[4]), "text")
        for item in page.get_text("words")
        if str(item[4]).strip()
    ]
    native_chars = sum(len(word.text) for word in native)

    if settings.ocr_enabled and native_chars < settings.ocr_min_chars:
        try:
            ocr = _ocr_words(page, settings)
        except Exception:  # noqa: BLE001 - OCR is an enhancement, not fatal
            ocr = []
        if ocr:
            return ocr, "ocr"

    return native, "text" if native else "none"


def analyze_pdf(data: bytes, settings: Settings) -> PdfAnalysis:
    """Extract words and text from every page (once) for detection."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        words_by_page: list[list[Word]] = []
        sources: list[str] = []
        parts: list[str] = []

        for page in doc:
            words, source = page_words(page, settings)
            words_by_page.append(words)
            sources.append(source)
            parts.append(" ".join(word.text for word in words))

        return PdfAnalysis(
            text="\n\n".join(parts),
            words_by_page=words_by_page,
            sources_by_page=sources,
        )


# --------------------------------------------------------------------------- #
# Mapping findings back to word rectangles
# --------------------------------------------------------------------------- #


def _normalized_index(words: Sequence[Word]) -> tuple[str, list[int]]:
    """Join words with spaces; map each normalized char to its word index."""
    chars: list[str] = []
    owners: list[int] = []
    for word_index, word in enumerate(words):
        if chars:
            chars.append(" ")
            owners.append(-1)
        for char in word.text:
            if char.isspace():
                continue
            chars.append(char.lower())
            owners.append(word_index)
    return "".join(chars), owners


def _compact_index(words: Sequence[Word]) -> tuple[str, list[int], dict[int, tuple[int, int]]]:
    """Alphanumeric-only index, tolerant of punctuation differences."""
    chars: list[str] = []
    owners: list[int] = []
    bounds: dict[int, tuple[int, int]] = {}
    for word_index, word in enumerate(words):
        start = len(chars)
        for char in word.text:
            if char.isalnum():
                chars.append(char.lower())
                owners.append(word_index)
        bounds[word_index] = (start, len(chars))
    return "".join(chars), owners, bounds


def _simple_find_all(text: str, needle: str) -> list[tuple[int, int]]:
    results: list[tuple[int, int]] = []
    position = 0
    while needle:
        found = text.find(needle, position)
        if found < 0:
            break
        results.append((found, found + len(needle)))
        position = found + len(needle)
    return results


def _owners(owners: Sequence[int], start: int, end: int) -> set[int]:
    matched = {owners[i] for i in range(start, end) if owners[i] >= 0}
    if not matched:
        return set()
    if matched != set(range(min(matched), max(matched) + 1)):
        return set()  # partial/gapped match - ignore
    return matched


class WordIndex:
    """Maps a sensitive string to the word rectangles it covers."""

    def __init__(self, words: Sequence[Word]) -> None:
        self.words = words
        self.normalized, self.normalized_owners = _normalized_index(words)
        self.compact, self.compact_owners, self.compact_bounds = _compact_index(words)

    def word_indices_for(self, needle: str) -> set[int]:
        normalized = " ".join(needle.split()).lower()
        if not normalized:
            return set()

        matched: set[int] = set()
        for start, end in _simple_find_all(self.normalized, normalized):
            matched |= _owners(self.normalized_owners, start, end)
        if matched:
            return matched

        # Fallback: punctuation/casing differences. Only for long values so a
        # short common substring cannot accidentally redact a whole word.
        compact_needle = "".join(c for c in normalized if c.isalnum())
        if len(compact_needle) >= 8:
            for start, end in _simple_find_all(self.compact, compact_needle):
                indices = _owners(self.compact_owners, start, end)
                if not indices:
                    continue
                first, last = min(indices), max(indices)
                if self.compact_bounds.get(first, (-1, -1))[0] != start:
                    continue
                if self.compact_bounds.get(last, (-1, -1))[1] != end:
                    continue
                matched |= indices
        return matched


def _merge_rects(rects: Sequence[fitz.Rect], gap: float = 2.0) -> list[fitz.Rect]:
    """Merge nearby rectangles to avoid dozens of tiny annotations."""
    merged: list[fitz.Rect] = []
    for rect in sorted(rects, key=lambda r: (r.y0, r.x0)):
        current = fitz.Rect(rect)
        placed = False
        for existing in merged:
            if (
                existing.x0 - gap <= current.x1
                and current.x0 - gap <= existing.x1
                and existing.y0 - gap <= current.y1
                and current.y0 - gap <= existing.y1
            ):
                existing |= current
                placed = True
                break
        if not placed:
            merged.append(current)
    return merged


# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #


def apply_redactions(
    data: bytes,
    findings: Sequence[Finding],
    settings: Settings,
    analysis: PdfAnalysis,
) -> tuple[bytes, dict]:
    """Remove all occurrences of ``findings`` from the PDF. Returns bytes+report."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        per_page: list[dict] = []

        for page_index, page in enumerate(doc):
            words = (
                analysis.words_by_page[page_index]
                if page_index < len(analysis.words_by_page)
                else []
            )

            if settings.remove_annotations:
                for annot in list(page.annots() or []):
                    page.delete_annot(annot)

            index = WordIndex(words)
            rects: list[fitz.Rect] = []
            for finding in findings:
                for word_index in index.word_indices_for(finding.text):
                    rects.append(words[word_index].rect)

            if rects:
                for rect in _merge_rects(rects):
                    page.add_redact_annot(
                        rect,
                        text=settings.replacement or None,
                        fontsize=8,
                        fill=settings.fill_color,
                        text_color=(1, 1, 1),
                        cross_out=False,
                    )
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_PIXELS,
                    graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                    text=fitz.PDF_REDACT_TEXT_REMOVE,
                )

            per_page.append(
                {
                    "page": page_index + 1,
                    "text_source": (
                        analysis.sources_by_page[page_index]
                        if page_index < len(analysis.sources_by_page)
                        else "none"
                    ),
                    "words": len(words),
                    "rects": len(rects),
                }
            )

        if settings.scrub_metadata:
            doc.set_metadata({})
            if hasattr(doc, "del_xml_metadata"):
                doc.del_xml_metadata()

        output = doc.tobytes(garbage=4, deflate=True, clean=True)

    report = {
        "pages": per_page,
        "total_rects": sum(page["rects"] for page in per_page),
    }
    return output, report
