"""Local PII detection and reversible tokenization engine.

Runs deterministic pattern + checksum detectors (Luhn, IBAN, SSN, API keys, emails,
phones, IPv4) out of the box, and upgrades automatically with a local spaCy NER
model (default `en_core_web_sm`) when spaCy and the model are installed. A
Hugging Face NER pipeline is still supported when `transformers` is installed and
`ENABLE_HF_NER=1`.

Supports incremental local fine-tuning whenever a user corrects text
anonymisation (adding missed entities, removing false positives, or adjusting
entity boundaries). Updates both the trainable spaCy NER pipeline (when spaCy is
installed) and a fast context-aware BIO/span classifier persisted locally.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import pathlib
import pickle
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def luhn_valid(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    alt = False
    for d in reversed(digits):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


@dataclass(frozen=True)
class Detector:
    label: str
    pattern: re.Pattern[str]
    validator: Optional[Callable[[str], bool]] = None


DETECTORS: list[Detector] = [
    Detector(
        "API_KEY",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{20,}|"
            r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
        ),
    ),
    Detector(
        "MRN",
        re.compile(
            r"\b(?:MRN|Medical\s*Record(?:\s*(?:No\.?|#|ID))?|Patient\s*ID)\s*[:#-]?\s*[A-Z0-9-]{5,14}\b",
            re.IGNORECASE,
        ),
    ),
    Detector(
        "HEALTH_ID",
        re.compile(
            r"\b(?:Policy|Member|Insurance|Group|Rx|NPI)\s*(?:No\.?|#|ID)?\s*[:#-]?\s*[A-Z0-9-]{6,16}\b",
            re.IGNORECASE,
        ),
    ),
    Detector(
        "DOB",
        re.compile(
            r"\b(?:DOB|Date\s*of\s*Birth|Birth\s*Date)\s*[:#-]?\s*"
            r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b",
            re.IGNORECASE,
        ),
    ),
    Detector(
        "PATIENT",
        re.compile(r"\b(?:Patient(?:\s*Name)?|Name)\s*:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b"),
    ),
    Detector(
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
    ),
    Detector(
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    Detector("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    Detector(
        "CARD",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        validator=luhn_valid,
    ),
    Detector(
        "PHONE",
        re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}\b"),
        validator=lambda m: sum(c.isdigit() for c in m) >= 8,
    ),
    Detector(
        "IPV4",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"),
    ),
]


# spaCy entity labels worth tokenizing before a prompt leaves the device.
# Dates/times/numbers are intentionally excluded: they are usually needed for
# the answer and redacting every one would make normal chat unusable.
SPACY_ENTITY_LABELS: dict[str, str] = {
    "PERSON": "NAME",
    "PER": "NAME",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "LOCATION",
    "ORG": "ORG",
    "NORP": "GROUP",
}

_NON_TOKEN_CHARS_RE = re.compile(r"[^a-z0-9_]+")
_SPEAKER_PREFIXES = frozenset({"User", "AnonGPT"})
_WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]")

REDACTION_PROMPT_NOTICE = (
    "Sensitive entities in the text have been replaced with hashed placeholders "
    "formatted as <type>_<8-char-hex> (e.g., name_aef45c45, email_3b91c042, "
    "location_7d12e8a0, org_4c09a11e). Interpret and use those values naturally "
    "based on their `type_` prefix and surrounding context, and copy each exact "
    "token verbatim into your response so the caller can restore the originals locally."
)


def _default_model_dir() -> pathlib.Path:
    raw = os.getenv("ANONGPT_MODEL_DIR")
    if raw:
        return pathlib.Path(os.path.expanduser(raw))
    return pathlib.Path(os.path.expanduser("~/.local/share/anongpt/models"))


def _normalize_label(raw_label: str) -> str:
    upper = (raw_label or "ENTITY").strip().upper()
    return SPACY_ENTITY_LABELS.get(upper, upper)


def _hash_token(label: str, value: str, token_map: dict[str, str]) -> str:
    """Build a deterministic `<type>_<8-hex>` placeholder, resolving rare collisions."""
    prefix = _NON_TOKEN_CHARS_RE.sub("_", label.strip().lower()).strip("_") or "entity"
    attempt = 0
    while True:
        raw = value if attempt == 0 else f"{value}#{attempt}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        candidate = f"{prefix}_{digest}"
        existing = token_map.get(candidate)
        if existing is None or existing == value:
            return candidate
        attempt += 1


@functools.lru_cache(maxsize=8192)
def _word_shape(word: str) -> str:
    chars: list[str] = []
    for ch in word:
        if ch.isupper():
            chars.append("X")
        elif ch.islower():
            chars.append("x")
        elif ch.isdigit():
            chars.append("d")
        else:
            chars.append(ch)
    if len(chars) <= 4:
        return "".join(chars)
    # Collapse long runs while keeping head/tail cues
    return "".join(chars[:2]) + "*" + "".join(chars[-2:])


def _tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _WORD_TOKEN_RE.finditer(text)]


def _token_features(tokens: list[tuple[str, int, int]], idx: int) -> dict[str, Any]:
    word = tokens[idx][0]
    lower = word.lower()
    feats: dict[str, Any] = {
        "bias": 1.0,
        "w.lower": lower,
        "w.shape": _word_shape(word),
        "w.prefix2": lower[:2],
        "w.prefix3": lower[:3],
        "w.suffix2": lower[-2:],
        "w.suffix3": lower[-3:],
        "w.istitle": word.istitle(),
        "w.isupper": word.isupper(),
        "w.islower": word.islower(),
        "w.isdigit": word.isdigit(),
        "w.has_digit": any(c.isdigit() for c in word),
        "w.ispunct": len(word) == 1 and not word.isalnum(),
        "w.len_bucket": min(len(word) // 3, 5),
    }
    for offset in (-2, -1, 1, 2):
        j = idx + offset
        tag = f"n{offset:+d}"
        if 0 <= j < len(tokens):
            nw = tokens[j][0]
            nl = nw.lower()
            feats[f"{tag}.lower"] = nl
            feats[f"{tag}.shape"] = _word_shape(nw)
            feats[f"{tag}.istitle"] = nw.istitle()
            feats[f"{tag}.isupper"] = nw.isupper()
            feats[f"{tag}.ispunct"] = len(nw) == 1 and not nw.isalnum()
        else:
            feats[f"{tag}.edge"] = "BOS" if j < 0 else "EOS"

    prev_w = tokens[idx - 1][0].lower() if idx > 0 else "<BOS>"
    next_w = tokens[idx + 1][0].lower() if idx + 1 < len(tokens) else "<EOS>"
    feats["prev1_curr"] = f"{prev_w}|{lower}"
    feats["curr_next1"] = f"{lower}|{next_w}"
    return feats


def _span_context_tokens(
    tokens: list[tuple[str, int, int]], start: int, end: int
) -> tuple[str, str, str, str]:
    left = [t[0].lower() for t in tokens if t[2] <= start]
    right = [t[0].lower() for t in tokens if t[1] >= end]
    l1 = left[-1] if len(left) >= 1 else "<BOS>"
    l2 = left[-2] if len(left) >= 2 else "<BOS>"
    r1 = right[0] if len(right) >= 1 else "<EOS>"
    r2 = right[1] if len(right) >= 2 else "<EOS>"
    return l2, l1, r1, r2


def _span_features(
    tokens: list[tuple[str, int, int]],
    start: int,
    end: int,
    label: str,
    value: str,
    source: str,
) -> dict[str, Any]:
    l2, l1, r1, r2 = _span_context_tokens(tokens, start, end)
    words = [t[0] for t in tokens if t[2] > start and t[1] < end]
    first_w = words[0].lower() if words else ""
    last_w = words[-1].lower() if words else ""
    return {
        "bias": 1.0,
        "val.lower": value.lower(),
        "val.shape": _word_shape(value),
        "label": label,
        "source": source,
        "word_count": len(words),
        "has_colon": ":" in value,
        "has_digit": any(c.isdigit() for c in value),
        "all_title": all(w[0].isupper() for w in words if w and w[0].isalpha()) if words else False,
        "first_w": first_w,
        "last_w": last_w,
        "l1": l1,
        "l2": l2,
        "r1": r1,
        "r2": r2,
        "l1_first": f"{l1}|{first_w}",
        "last_r1": f"{last_w}|{r1}",
    }


class PIIGuard:
    """Combines deterministic PII detectors with optional spaCy / HF NER and online fine-tuning."""

    _MAX_BIO_REPLAY = 400
    _MAX_SPAN_REPLAY = 1500
    _MAX_SPACY_REPLAY = 150
    _MAX_UNDO = 20

    def __init__(
        self,
        enable_hf: Optional[bool] = None,
        enable_spacy: Optional[bool] = None,
        spacy_nlp: object = None,
        model_dir: Optional[str | pathlib.Path] = None,
        load_finetuned: Optional[bool] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._spacy = None
        self._spacy_model = ""
        if spacy_nlp is not None:
            self._spacy = spacy_nlp
            self._spacy_model = "injected"
        else:
            if enable_spacy is None:
                enable_spacy = os.getenv("ENABLE_SPACY_NER", "1") == "1"
            if enable_spacy:
                try:
                    import spacy  # type: ignore

                    model_name = os.getenv("SPACY_NER_MODEL", "en_core_web_sm")
                    # Disable unused pipeline components so NER stays fast.
                    self._spacy = spacy.load(
                        model_name,
                        disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
                    )
                    self._spacy_model = model_name
                except Exception:
                    # spaCy is optional: keep the deterministic detectors working.
                    self._spacy = None
                    self._spacy_model = ""

        if enable_hf is None:
            enable_hf = os.getenv("ENABLE_HF_NER", "0") == "1"
        self._ner = None
        hf_model = ""
        if enable_hf:
            try:
                from transformers import pipeline  # type: ignore

                hf_model = os.getenv("HF_NER_MODEL", "dslim/bert-base-NER")
                self._ner = pipeline("ner", model=hf_model, aggregation_strategy="simple")
            except Exception:
                self._ner = None
                hf_model = ""

        self._base_modes: list[str] = []
        if self._spacy is not None:
            self._base_modes.append(f"spacy:{self._spacy_model}")
        if self._ner is not None:
            self._base_modes.append(f"hf:{hf_model}")

        if model_dir is not None:
            self.model_dir: Optional[pathlib.Path] = pathlib.Path(model_dir)
        elif enable_spacy is False and enable_hf is False and not os.getenv("ANONGPT_MODEL_DIR"):
            # Keep explicit non-ML test instances isolated from disk state unless model_dir is passed.
            self.model_dir = None
        else:
            self.model_dir = _default_model_dir()

        if load_finetuned is None:
            load_finetuned = self.model_dir is not None

        # Incremental fine-tuning state
        self._ft_step: int = 0
        self._ft_last_loss: Optional[float] = None
        self._bio_replay: dict[str, tuple[list[dict[str, Any]], list[str], list[float]]] = {}
        self._bio_vec: Optional[DictVectorizer] = None
        self._bio_clf: Optional[LogisticRegression] = None

        self._span_replay: list[tuple[dict[str, Any], int, float]] = []
        self._span_vec: Optional[DictVectorizer] = None
        self._span_clf: Optional[LogisticRegression] = None
        self._rejected_contexts: set[tuple[str, str, str, str]] = set()
        self._rejected_values: dict[str, int] = {}
        self._accepted_values: dict[str, int] = {}

        self._spacy_adapter: Any = None
        self._spacy_optimizer: Any = None
        self._spacy_replay: dict[str, tuple[str, list[tuple[int, int, str]]]] = {}
        self._undo_stack: list[dict[str, Any]] = []

        if load_finetuned and self.model_dir is not None:
            self._load_finetuned_state()

        self.ner_mode = self._compute_ner_mode()

    def _compute_ner_mode(self) -> str:
        base = " + ".join(self._base_modes) or "deterministic-rules"
        if self._ft_step > 0:
            return f"{base} + fine-tuned(step={self._ft_step})"
        return base

    def _is_trainable_spacy(self, nlp: object) -> bool:
        return (
            nlp is not None
            and hasattr(nlp, "update")
            and hasattr(nlp, "make_doc")
            and hasattr(nlp, "has_pipe")
            and callable(getattr(nlp, "has_pipe"))
            and nlp.has_pipe("ner")
        )

    def _adapter_path(self) -> Optional[pathlib.Path]:
        if self.model_dir is None:
            return None
        return self.model_dir / "text_adapter.pkl"

    def _spacy_disk_path(self) -> Optional[pathlib.Path]:
        if self.model_dir is None:
            return None
        return self.model_dir / "spacy_ner_adapter"

    def _load_finetuned_state(self) -> None:
        adapter_path = self._adapter_path()
        if adapter_path and adapter_path.is_file():
            try:
                with adapter_path.open("rb") as fh:
                    state = pickle.load(fh)
                self._ft_step = int(state.get("step", 0))
                self._ft_last_loss = state.get("last_loss")
                self._bio_replay = state.get("bio_replay", {})
                self._bio_vec = state.get("bio_vec")
                self._bio_clf = state.get("bio_clf")
                self._span_replay = state.get("span_replay", [])
                self._span_vec = state.get("span_vec")
                self._span_clf = state.get("span_clf")
                self._rejected_contexts = state.get("rejected_contexts", set())
                self._rejected_values = state.get("rejected_values", {})
                self._accepted_values = state.get("accepted_values", {})
                self._spacy_replay = state.get("spacy_replay", {})
                self._undo_stack = state.get("undo_stack", [])
            except Exception:
                pass

        spacy_path = self._spacy_disk_path()
        if spacy_path and spacy_path.is_dir():
            try:
                import spacy  # type: ignore

                loaded = spacy.load(spacy_path)
                if self._is_trainable_spacy(self._spacy):
                    self._spacy = loaded
                else:
                    self._spacy_adapter = loaded
            except Exception:
                pass

    def _save_finetuned_state(self) -> None:
        if self.model_dir is None:
            return
        try:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            adapter_path = self._adapter_path()
            if adapter_path is not None:
                tmp = adapter_path.with_suffix(".pkl.tmp")
                with tmp.open("wb") as fh:
                    pickle.dump(
                        {
                            "step": self._ft_step,
                            "last_loss": self._ft_last_loss,
                            "bio_replay": self._bio_replay,
                            "bio_vec": self._bio_vec,
                            "bio_clf": self._bio_clf,
                            "span_replay": self._span_replay,
                            "span_vec": self._span_vec,
                            "span_clf": self._span_clf,
                            "rejected_contexts": self._rejected_contexts,
                            "rejected_values": self._rejected_values,
                            "accepted_values": self._accepted_values,
                            "spacy_replay": self._spacy_replay,
                            "undo_stack": self._undo_stack[-self._MAX_UNDO :],
                        },
                        fh,
                    )
                os.replace(tmp, adapter_path)

            active_spacy = (
                self._spacy if self._is_trainable_spacy(self._spacy) else self._spacy_adapter
            )
            spacy_path = self._spacy_disk_path()
            if active_spacy is not None and spacy_path is not None:
                active_spacy.to_disk(spacy_path)
        except Exception:
            pass

    def reset_finetuning(self) -> dict:
        """Reset all locally fine-tuned text NER weights and replay state."""
        with self._lock:
            self._ft_step = 0
            self._ft_last_loss = None
            self._bio_replay = {}
            self._bio_vec = None
            self._bio_clf = None
            self._span_replay = []
            self._span_vec = None
            self._span_clf = None
            self._rejected_contexts = set()
            self._rejected_values = {}
            self._accepted_values = {}
            self._spacy_adapter = None
            self._spacy_optimizer = None
            self._spacy_replay = {}
            self._undo_stack = []
            adapter_path = self._adapter_path()
            if adapter_path and adapter_path.exists():
                adapter_path.unlink(missing_ok=True)
            spacy_path = self._spacy_disk_path()
            if spacy_path and spacy_path.is_dir():
                import shutil

                shutil.rmtree(spacy_path, ignore_errors=True)
            self.ner_mode = self._compute_ner_mode()
            return {"ok": True, "step": 0, "nerMode": self.ner_mode}

    def _refit_bio_and_span(self) -> tuple[float, float]:
        all_bio_feats: list[dict[str, Any]] = []
        all_bio_labels: list[str] = []
        all_bio_weights: list[float] = []
        for feats_list, lbls_list, w_list in self._bio_replay.values():
            all_bio_feats.extend(feats_list)
            all_bio_labels.extend(lbls_list)
            all_bio_weights.extend(w_list)

        bio_loss = 0.0
        distinct_bio = set(all_bio_labels)
        if len(distinct_bio) >= 2 and all_bio_feats:
            vec = DictVectorizer(sparse=True)
            X_bio = vec.fit_transform(all_bio_feats)
            clf = LogisticRegression(C=3.0, max_iter=400)
            clf.fit(X_bio, all_bio_labels, sample_weight=all_bio_weights)
            self._bio_vec = vec
            self._bio_clf = clf
            try:
                bio_loss = float(log_loss(all_bio_labels, clf.predict_proba(X_bio), labels=clf.classes_))
            except Exception:
                bio_loss = 0.0
        else:
            self._bio_vec = None
            self._bio_clf = None

        span_loss = 0.0
        span_ys = [y for _, y, _ in self._span_replay]
        if 0 in span_ys and 1 in span_ys:
            svec = DictVectorizer(sparse=True)
            X_span = svec.fit_transform([f for f, _, _ in self._span_replay])
            sclf = LogisticRegression(C=3.0, class_weight="balanced", max_iter=400)
            sclf.fit(X_span, span_ys, sample_weight=[w for _, _, w in self._span_replay])
            self._span_vec = svec
            self._span_clf = sclf
            try:
                span_loss = float(log_loss(span_ys, sclf.predict_proba(X_span), labels=sclf.classes_))
            except Exception:
                span_loss = 0.0
        else:
            self._span_vec = None
            self._span_clf = None

        return bio_loss, span_loss

    def undo_last_finetuning(self) -> dict:
        """Roll back the most recent text anonymisation fine-tuning step."""
        with self._lock:
            if not self._undo_stack:
                return {
                    "ok": True,
                    "undone": False,
                    "step": self._ft_step,
                    "lastLoss": self._ft_last_loss,
                    "nerMode": self.ner_mode,
                    "canUndo": False,
                    "message": "No fine-tuning step to undo.",
                }
            snap = self._undo_stack.pop()
            self._ft_step = int(snap["step"])
            self._ft_last_loss = snap["last_loss"]
            self._bio_replay = dict(snap["bio_replay"])
            self._span_replay = list(snap["span_replay"])
            self._rejected_contexts = set(snap["rejected_contexts"])
            self._rejected_values = dict(snap["rejected_values"])
            self._accepted_values = dict(snap["accepted_values"])
            self._spacy_replay = dict(snap["spacy_replay"])

            self._refit_bio_and_span()
            self._spacy_adapter = None
            self._spacy_optimizer = None
            if self._spacy_replay and not self._is_trainable_spacy(self._spacy):
                # Re-initialize spaCy adapter cleanly on remaining replay examples
                items = list(self._spacy_replay.values())
                self._spacy_replay = {}
                for t, ents in items:
                    self._update_spacy_adapter(t, ents)

            self.ner_mode = self._compute_ner_mode()
            self._save_finetuned_state()
            return {
                "ok": True,
                "undone": True,
                "step": self._ft_step,
                "lastLoss": self._ft_last_loss,
                "nerMode": self.ner_mode,
                "canUndo": bool(self._undo_stack),
                "message": f"Rolled back text model to step {self._ft_step}.",
            }

    def training_status(self) -> dict:
        with self._lock:
            history = [
                entry["history"]
                for entry in self._undo_stack
                if isinstance(entry, dict) and isinstance(entry.get("history"), dict)
            ]
            return {
                "step": self._ft_step,
                "lastLoss": self._ft_last_loss,
                "modelVersion": f"text-ft-{self._ft_step}" if self._ft_step else "base",
                "nerMode": self.ner_mode,
                "bioExamples": len(self._bio_replay),
                "spanExamples": len(self._span_replay),
                "spacyTrainable": self._is_trainable_spacy(self._spacy) or self._spacy_adapter is not None,
                "canUndo": bool(self._undo_stack),
                "history": history,
            }

    @staticmethod
    def _extract_spacy_ents(nlp: Any, text: str) -> list[tuple[int, int, str, str]]:
        if nlp is None:
            return []
        spans: list[tuple[int, int, str, str]] = []
        try:
            for ent in nlp(text).ents:
                raw_label = getattr(ent, "label_", "")
                label = SPACY_ENTITY_LABELS.get(raw_label) or (
                    raw_label if raw_label == "CUSTOM" or raw_label in SPACY_ENTITY_LABELS.values() else None
                )
                if not label:
                    continue
                start, end = int(ent.start_char), int(ent.end_char)
                start = max(0, min(start, len(text)))
                end = max(0, min(end, len(text)))
                if end <= start:
                    continue
                while start < end and text[start].isspace():
                    start += 1
                while end > start and text[end - 1].isspace():
                    end -= 1
                value = text[start:end]
                if len(value) < 2 or not any(ch.isalpha() for ch in value):
                    continue
                if (
                    value in _SPEAKER_PREFIXES
                    and (start == 0 or text[start - 1] == "\n")
                    and text[end : end + 1] == ":"
                ):
                    continue
                spans.append((start, end, label, value))
        except Exception:
            return []
        return spans

    def _spacy_spans(self, text: str) -> list[tuple[int, int, str, str]]:
        """Return sensitive spaCy entities as (start, end, label, value) spans."""
        return self._extract_spacy_ents(self._spacy, text)

    def _bio_adapter_spans(
        self, text: str, tokens: list[tuple[str, int, int]]
    ) -> list[tuple[int, int, str, str]]:
        if self._bio_vec is None or self._bio_clf is None or not tokens:
            return []
        feats = [_token_features(tokens, i) for i in range(len(tokens))]
        X = self._bio_vec.transform(feats)
        probs = self._bio_clf.predict_proba(X)
        classes = list(self._bio_clf.classes_)
        o_idx = classes.index("O") if "O" in classes else None

        spans: list[tuple[int, int, str, str]] = []
        cur_label: Optional[str] = None
        cur_start = 0
        cur_end = 0

        def flush() -> None:
            nonlocal cur_label, cur_end
            if cur_label is not None and cur_end > cur_start:
                # Trim trailing sentence punctuation unless the span itself is a single token
                while cur_end > cur_start and text[cur_end - 1] in ".,;:!?":
                    # Preserve single-word abbreviations like "Dr." if there is no space inside
                    if text[cur_end - 1] == "." and " " not in text[cur_start:cur_end]:
                        break
                    cur_end -= 1
                val = text[cur_start:cur_end]
                if len(val.strip()) >= 2:
                    spans.append((cur_start, cur_end, cur_label, val))
            cur_label = None

        for i, (_tok, s, e) in enumerate(tokens):
            row = probs[i]
            best_idx = int(row.argmax())
            tag = str(classes[best_idx])
            best_prob = float(row[best_idx])
            if tag == "O" or best_prob < 0.45:
                # Allow high non-O mass if O probability is low
                if o_idx is not None and (1.0 - float(row[o_idx])) >= 0.55:
                    # Pick best non-O class
                    non_o = [(j, float(row[j])) for j in range(len(classes)) if j != o_idx]
                    best_idx, best_prob = max(non_o, key=lambda x: x[1])
                    tag = str(classes[best_idx])
                else:
                    flush()
                    continue

            if "-" in tag:
                prefix, lbl = tag.split("-", 1)
            else:
                prefix, lbl = "B", tag

            if prefix == "B" or cur_label != lbl:
                flush()
                cur_label = lbl
                cur_start = s
                cur_end = e
            else:
                cur_end = e

        flush()
        return spans

    def _is_span_rejected(
        self,
        tokens: list[tuple[str, int, int]],
        start: int,
        end: int,
        label: str,
        value: str,
        source: str,
    ) -> bool:
        if not self._ft_step:
            return False
        l2, l1, r1, r2 = _span_context_tokens(tokens, start, end)
        key_exact = (value.lower(), label, l1, r1)
        key_any_lbl = (value.lower(), "*", l1, r1)
        if key_exact in self._rejected_contexts or key_any_lbl in self._rejected_contexts:
            return True

        if self._span_vec is not None and self._span_clf is not None:
            feats = _span_features(tokens, start, end, label, value, source)
            X = self._span_vec.transform([feats])
            classes = list(self._span_clf.classes_)
            if 1 in classes and 0 in classes:
                prob_accept = float(self._span_clf.predict_proba(X)[0][classes.index(1)])
                if prob_accept < 0.42:
                    return True
        else:
            rej_n = self._rejected_values.get(value.lower(), 0)
            acc_n = self._accepted_values.get(value.lower(), 0)
            if rej_n > acc_n:
                return True
        return False

    def _normalize_training_spans(
        self, text: str, raw_spans: Optional[list[dict]]
    ) -> list[tuple[int, int, str, str]]:
        if not isinstance(raw_spans, list):
            return []
        spans: list[tuple[int, int, str, str]] = []
        n = len(text)
        for item in raw_spans:
            if not isinstance(item, dict):
                continue
            raw_lbl = str(item.get("label") or "CUSTOM").strip().upper() or "CUSTOM"
            label = SPACY_ENTITY_LABELS.get(raw_lbl, raw_lbl)
            s = item.get("start")
            e = item.get("end")
            if isinstance(s, (int, float)) and isinstance(e, (int, float)):
                start = max(0, min(int(s), n))
                end = max(0, min(int(e), n))
                if end > start:
                    spans.append((start, end, label, text[start:end]))
                    continue
            val = item.get("value")
            if isinstance(val, str) and val:
                idx = text.find(val)
                if idx >= 0:
                    spans.append((idx, idx + len(val), label, val))
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out: list[tuple[int, int, str, str]] = []
        cursor = 0
        for s, e, lbl, val in spans:
            if s >= cursor:
                out.append((s, e, lbl, val))
                cursor = e
        return out

    def _update_spacy_adapter(
        self, text: str, entities: list[tuple[int, int, str]]
    ) -> Optional[float]:
        try:
            import spacy  # type: ignore
            from spacy.training import Example  # type: ignore
        except Exception:
            return None

        if self._is_trainable_spacy(self._spacy):
            nlp = self._spacy
        else:
            if self._spacy_adapter is None:
                nlp = spacy.blank("en")
                nlp.add_pipe("ner")
                self._spacy_adapter = nlp
                self._spacy_optimizer = None
            nlp = self._spacy_adapter

        ner = nlp.get_pipe("ner")
        added_new_label = False
        existing_labels = set(getattr(ner, "labels", ()))
        for _, _, lbl in entities:
            if lbl not in existing_labels:
                ner.add_label(lbl)
                existing_labels.add(lbl)
                added_new_label = True

        # Deduplicate/update replay entry by text hash
        text_key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        self._spacy_replay[text_key] = (text, entities)
        if len(self._spacy_replay) > self._MAX_SPACY_REPLAY:
            oldest = next(iter(self._spacy_replay))
            if oldest != text_key:
                self._spacy_replay.pop(oldest, None)

        if self._spacy_optimizer is None:
            if nlp is self._spacy and not added_new_label:
                self._spacy_optimizer = nlp.resume_training()
            else:
                # Ensure all replay examples are used if initializing blank NER
                spacy.util.fix_random_seed(42)
                if nlp is self._spacy_adapter and not getattr(ner, "is_initialized", True):
                    init_examples = [
                        Example.from_dict(nlp.make_doc(t), {"entities": ents})
                        for t, ents in self._spacy_replay.values()
                    ]
                    self._spacy_optimizer = nlp.initialize(get_examples=lambda: init_examples)
                elif nlp is self._spacy_adapter and len(self._spacy_replay) == 1:
                    init_examples = [
                        Example.from_dict(nlp.make_doc(t), {"entities": ents})
                        for t, ents in self._spacy_replay.values()
                    ]
                    self._spacy_optimizer = nlp.initialize(get_examples=lambda: init_examples)
                else:
                    self._spacy_optimizer = nlp.resume_training()

        replay_items = [(t, ents) for k, (t, ents) in self._spacy_replay.items() if k != text_key]
        if len(replay_items) > 6:
            replay_items = random.Random(42 + self._ft_step).sample(replay_items, 6)
        batch_pairs = [(text, entities)] + replay_items
        examples = [Example.from_dict(nlp.make_doc(t), {"entities": ents}) for t, ents in batch_pairs]

        losses: dict[str, float] = {}
        for _ in range(5):
            losses = {}
            nlp.update(examples, sgd=self._spacy_optimizer, drop=0.0, losses=losses)
        val = losses.get("ner")
        return float(val) if val is not None else None

    def train_from_correction(
        self,
        text: str,
        corrected: list[dict],
        predicted: Optional[list[dict]] = None,
        rejected: Optional[list[dict]] = None,
        action: Optional[str] = None,
    ) -> dict:
        """Fine-tune text anonymisation models incrementally from one user correction."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Field 'text' must be a non-empty string")

        with self._lock:
            norm_corrected = self._normalize_training_spans(text, corrected)
            if predicted is None:
                base_res = self._analyze_unlocked(text)
                norm_predicted = self._normalize_training_spans(text, base_res["findings"])
            else:
                norm_predicted = self._normalize_training_spans(text, predicted)

            corr_set = {(s, e) for s, e, _, _ in norm_corrected}
            if rejected is not None:
                norm_rejected = self._normalize_training_spans(text, rejected)
            else:
                norm_rejected = [
                    p
                    for p in norm_predicted
                    if (p[0], p[1]) not in corr_set
                    and not any(p[0] < cs_e and p[1] > cs_s for cs_s, cs_e, _, _ in norm_corrected)
                ]

            superseded = [
                p
                for p in norm_predicted
                if (p[0], p[1]) not in corr_set
                and any(p[0] < cs_e and p[1] > cs_s for cs_s, cs_e, _, _ in norm_corrected)
            ]

            pred_sig = [(s, e, lbl) for s, e, lbl, _ in norm_predicted]
            corr_sig = [(s, e, lbl) for s, e, lbl, _ in norm_corrected]
            if pred_sig == corr_sig and not norm_rejected:
                return {
                    "ok": True,
                    "trained": False,
                    "reason": "no-edits",
                    "step": self._ft_step,
                    "loss": self._ft_last_loss or 0.0,
                    "modelVersion": f"text-ft-{self._ft_step}" if self._ft_step else "base",
                    "nerMode": self.ner_mode,
                    "message": "Skipped text fine-tuning: no edits relative to predictions.",
                }

            tokens = _tokenize_with_offsets(text)
            bio_labels: list[str] = ["O"] * len(tokens)
            token_weights: list[float] = [1.0] * len(tokens)

            for s, e, lbl, _val in norm_corrected:
                first = True
                for i, (tok, ts, te) in enumerate(tokens):
                    if te > s and ts < e:
                        bio_labels[i] = f"B-{lbl}" if first else f"I-{lbl}"
                        token_weights[i] = 3.0 if any(c.isalnum() for c in tok) else 1.0
                        first = False

            for i, lbl in enumerate(bio_labels):
                if lbl == "O":
                    adj_entity = (i > 0 and bio_labels[i - 1] != "O") or (
                        i + 1 < len(bio_labels) and bio_labels[i + 1] != "O"
                    )
                    if adj_entity:
                        token_weights[i] = max(token_weights[i], 2.5)

            for s, e, _lbl, _val in norm_rejected + superseded:
                for i, (_tok, ts, te) in enumerate(tokens):
                    if te > s and ts < e and bio_labels[i] == "O":
                        token_weights[i] = 3.5

            labels = sorted({lbl for _s, _e, lbl, _v in norm_corrected})
            summary_bits = [f"{len(norm_corrected)} labelled span(s)"]
            if norm_rejected or superseded:
                summary_bits.append(f"{len(norm_rejected) + len(superseded)} rejected")
            if labels:
                summary_bits.append(", ".join(labels[:4]))

            # Save pre-step snapshot so this correction can be rolled back cleanly.
            # The embedded history entry stores no raw text or tokens — only the
            # action, geometry/counts and labels needed for inspection.
            self._undo_stack.append(
                {
                    "step": self._ft_step,
                    "last_loss": self._ft_last_loss,
                    "bio_replay": dict(self._bio_replay),
                    "span_replay": list(self._span_replay),
                    "rejected_contexts": set(self._rejected_contexts),
                    "rejected_values": dict(self._rejected_values),
                    "accepted_values": dict(self._accepted_values),
                    "spacy_replay": dict(self._spacy_replay),
                    "history": {
                        "id": f"text-{uuid.uuid4().hex[:10]}",
                        "ts": time.time(),
                        "step": int(self._ft_step) + 1,
                        "action": str(action or "edit"),
                        "summary": " · ".join(summary_bits),
                        "labels": labels,
                        "textLength": len(text),
                    },
                }
            )
            if len(self._undo_stack) > self._MAX_UNDO:
                self._undo_stack = self._undo_stack[-self._MAX_UNDO :]

            # Update BIO replay buffer
            text_key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            token_feats = [_token_features(tokens, i) for i in range(len(tokens))]
            if token_feats:
                self._bio_replay[text_key] = (token_feats, bio_labels, token_weights)
                if len(self._bio_replay) > self._MAX_BIO_REPLAY:
                    oldest = next(iter(self._bio_replay))
                    if oldest != text_key:
                        self._bio_replay.pop(oldest, None)

            # Update span acceptance / rejection replay + explicit context memory
            for s, e, lbl, val in norm_corrected:
                l2, l1, r1, r2 = _span_context_tokens(tokens, s, e)
                self._rejected_contexts.discard((val.lower(), lbl, l1, r1))
                self._rejected_contexts.discard((val.lower(), "*", l1, r1))
                self._accepted_values[val.lower()] = self._accepted_values.get(val.lower(), 0) + 1
                self._span_replay.append(
                    (_span_features(tokens, s, e, lbl, val, "corrected"), 1, 2.5)
                )

            for s, e, lbl, val in norm_rejected + superseded:
                l2, l1, r1, r2 = _span_context_tokens(tokens, s, e)
                self._rejected_contexts.add((val.lower(), lbl, l1, r1))
                self._rejected_values[val.lower()] = self._rejected_values.get(val.lower(), 0) + 1
                self._span_replay.append(
                    (_span_features(tokens, s, e, lbl, val, "rejected"), 0, 4.0)
                )

            if len(self._span_replay) > self._MAX_SPAN_REPLAY:
                self._span_replay = self._span_replay[-self._MAX_SPAN_REPLAY :]

            bio_loss, span_loss = self._refit_bio_and_span()

            spacy_loss = self._update_spacy_adapter(
                text, [(s, e, lbl) for s, e, lbl, _ in norm_corrected]
            )

            losses = [v for v in (bio_loss, span_loss) if v > 0.0]
            if spacy_loss is not None and math.isfinite(spacy_loss):
                # Normalize spaCy transition loss scale for reporting alongside log-loss
                losses.append(min(spacy_loss / 10.0, 5.0))
            combined_loss = sum(losses) / max(len(losses), 1) if losses else 0.0

            self._ft_step += 1
            self._ft_last_loss = round(float(combined_loss), 4)
            self.ner_mode = self._compute_ner_mode()
            self._save_finetuned_state()

            return {
                "ok": True,
                "trained": True,
                "step": self._ft_step,
                "loss": self._ft_last_loss,
                "lr": 1.0,
                "modelVersion": f"text-ft-{self._ft_step}",
                "nerMode": self.ner_mode,
                "action": action or "correction",
                "learnedSpans": len(norm_corrected),
                "rejectedSpans": len(norm_rejected) + len(superseded),
                "message": (
                    f"Fine-tuned text NER (step {self._ft_step}: "
                    f"{len(norm_corrected)} kept/added, {len(norm_rejected) + len(superseded)} rejected)."
                ),
            }

    def _analyze_unlocked(self, text: str) -> dict:
        if not text:
            return {
                "sensitive": False,
                "findings": [],
                "redacted": "",
                "tokenMap": {},
                "entityMap": {},
            }

        tokens = _tokenize_with_offsets(text) if self._ft_step > 0 else []
        base_spans: list[tuple[int, int, str, str, str]] = []
        for det in DETECTORS:
            for match in det.pattern.finditer(text):
                val = match.group(0)
                if det.validator and not det.validator(val):
                    continue
                base_spans.append((match.start(), match.end(), det.label, val, "detector"))

        for s, e, lbl, val in self._spacy_spans(text):
            base_spans.append((s, e, lbl, val, "spacy"))

        if self._ner is not None:
            try:
                for ent in self._ner(text):
                    label = _normalize_label(ent.get("entity_group", "ENTITY"))
                    start, end = int(ent["start"]), int(ent["end"])
                    if end > start and ent.get("score", 0.0) >= 0.75:
                        base_spans.append((start, end, label, text[start:end], "hf"))
            except Exception:
                pass

        ft_spans: list[tuple[int, int, str, str, str]] = []
        if self._spacy_adapter is not None and self._spacy_adapter is not self._spacy:
            for s, e, lbl, val in self._extract_spacy_ents(self._spacy_adapter, text):
                ft_spans.append((s, e, lbl, val, "spacy_adapter"))

        for s, e, lbl, val in self._bio_adapter_spans(text, tokens):
            ft_spans.append((s, e, lbl, val, "bio_adapter"))

        # Filter rejected base spans using fine-tuned span classifier / negative context memory
        filtered_base: list[tuple[int, int, str, str, str]] = []
        for s, e, lbl, val, src in base_spans:
            if self._ft_step > 0 and self._is_span_rejected(tokens, s, e, lbl, val, src):
                continue
            filtered_base.append((s, e, lbl, val, src))

        # If a fine-tuned span exists strictly inside/overlapping a base span whose boundaries differ,
        # prefer the fine-tuned boundary.
        resolved_base: list[tuple[int, int, str, str, str]] = []
        for s, e, lbl, val, src in filtered_base:
            superseded_by_ft = any(
                (fs != s or fe != e) and fs < e and fe > s
                for fs, fe, _, _, _ in ft_spans
            )
            if superseded_by_ft:
                continue
            resolved_base.append((s, e, lbl, val, src))

        # Combine; on exact same (start, end), keep base detector label if present, else ft_span.
        by_bounds: dict[tuple[int, int], tuple[int, int, str, str]] = {}
        for s, e, lbl, val, _src in ft_spans:
            by_bounds[(s, e)] = (s, e, lbl, val)
        for s, e, lbl, val, _src in resolved_base:
            by_bounds[(s, e)] = (s, e, lbl, val)

        spans = list(by_bounds.values())
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        accepted: list[tuple[int, int, str, str]] = []
        cursor = 0
        for start, end, label, val in spans:
            if start >= cursor:
                accepted.append((start, end, label, val))
                cursor = end

        value_to_token: dict[str, str] = {}
        token_map: dict[str, str] = {}
        findings: list[dict] = []
        chunks: list[str] = []
        pos = 0

        for start, end, label, val in accepted:
            chunks.append(text[pos:start])
            token = value_to_token.get(val)
            if token is None:
                token = _hash_token(label, val, token_map)
                value_to_token[val] = token
                token_map[token] = val
            chunks.append(token)
            findings.append(
                {
                    "label": label,
                    "value": val,
                    "token": token,
                    "start": start,
                    "end": end,
                }
            )
            pos = end

        chunks.append(text[pos:])
        return {
            "sensitive": len(findings) > 0,
            "findings": findings,
            "redacted": "".join(chunks),
            "tokenMap": token_map,
            "entityMap": value_to_token,
        }

    def analyze(self, text: str) -> dict:
        with self._lock:
            return self._analyze_unlocked(text)

    @staticmethod
    def rehydrate(text: str, token_map: dict[str, str]) -> str:
        """Restore hashed placeholders (e.g. name_aef45c45) back to their originals."""
        if not text or not token_map:
            return text
        items = [(k, v) for k, v in token_map.items() if k]
        if not items:
            return text

        items.sort(key=lambda pair: len(pair[0]), reverse=True)
        exact_map = dict(items)
        lower_map = {k.lower(): v for k, v in items}
        parts = []
        for token, _ in items:
            escaped = re.escape(token)
            if re.fullmatch(r"[A-Za-z0-9_]+", token):
                parts.append(rf"\b{escaped}\b")
            else:
                parts.append(escaped)

        pattern = re.compile("|".join(parts), re.IGNORECASE)
        return pattern.sub(
            lambda m: exact_map.get(m.group(0))
            or lower_map.get(m.group(0).lower(), m.group(0)),
            text,
        )
