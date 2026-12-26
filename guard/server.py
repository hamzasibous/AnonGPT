"""Local Privacy & Blur Guard ASGI microservice for AnonGPT.

Never generates AI text (all generation runs strictly through the user's own configured LLM API).
Provides local PII/PHI analysis, SAM 3 visual blurring, and local semantic search.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
from typing import Optional

import requests
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from guard.pii import PIIGuard
from guard.search import SemanticSearchEngine
from guard.vision import VisualPHIGuard

pii_guard = PIIGuard()
search_engine = SemanticSearchEngine()
vision_guard = VisualPHIGuard()

# ---- Optional Tor relay -------------------------------------------------
# The browser cannot talk SOCKS5 directly, so the local guard relays chat
# completions through Tor. Nothing is stored; the request is proxied once.
DEFAULT_TOR_PROXY = os.getenv("ANONGPT_TOR_PROXY", "socks5h://127.0.0.1:9050")
_PROXY_SCHEMES = ("socks5h://", "socks5://", "http://", "https://")
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$")
_FORWARD_HEADERS = ("authorization", "content-type", "accept")


def _normalize_proxy(value: Optional[str]) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"socks5h://{raw}"
    if not raw.lower().startswith(_PROXY_SCHEMES):
        return ""
    parsed = urllib.parse.urlparse(raw)
    if not parsed.hostname or not parsed.port:
        return ""
    return raw


def _valid_target(url: object) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def _valid_origin(origin: Optional[str]) -> bool:
    if not origin:
        return True  # non-browser client on this machine
    return bool(_LOCAL_ORIGIN_RE.match(origin))


def _forward_headers(raw: object) -> dict:
    headers = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(key, str) and isinstance(value, str) and key.lower() in _FORWARD_HEADERS:
                headers[key] = value
    headers.setdefault("Content-Type", "application/json")
    return headers

def _tor_control_ports() -> list[int]:
    ports = [9051, 9151]
    env_port = os.getenv("ANONGPT_TOR_CONTROL")
    if env_port and env_port.isdigit():
        ports.insert(0, int(env_port))
    return list(dict.fromkeys(ports))


def _tor_home() -> pathlib.Path:
    raw = os.getenv("ANONGPT_TOR_HOME") or os.getenv("ANONGPT_TOR_DATA_DIR")
    if raw:
        return pathlib.Path(os.path.expanduser(raw))
    return pathlib.Path(os.path.expanduser("~/.local/share/anongpt/tor"))


def _tor_browser_bin_dirs() -> list[pathlib.Path]:
    return [
        pathlib.Path(
            os.path.expanduser(
                "~/.local/share/torbrowser/tbb/x86_64/tor-browser/Browser/TorBrowser/Tor"
            )
        ),
        pathlib.Path(os.path.expanduser("~/tor-browser/Browser/TorBrowser/Tor")),
        pathlib.Path("/opt/tor-browser/Browser/TorBrowser/Tor"),
    ]


def _tor_binary() -> Optional[str]:
    env_bin = os.getenv("ANONGPT_TOR_BIN")
    if env_bin:
        candidate = pathlib.Path(os.path.expanduser(env_bin))
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("tor")
    if found:
        return found
    for directory in _tor_browser_bin_dirs():
        candidate = directory / "tor"
        if candidate.is_file():
            return str(candidate)
    return None


_TRANSPORT_PLUGINS = {
    "obfs4": "obfs4proxy",
    "snowflake": "snowflake-client",
    # Tor Browser ships meek_lite inside obfs4proxy.
    "meek_lite": "obfs4proxy",
    "webtunnel": "webtunnel-client",
}

_TRANSPORT_ALTERNATIVES = {
    # Tor Browser ships lyrebird (a obfs4proxy fork) as the obfs4/meek plugin.
    "obfs4": ("lyrebird",),
    "meek_lite": ("lyrebird",),
}


def _transport_binary(name: str, alternatives: tuple[str, ...] = ()) -> Optional[str]:
    for candidate_name in (name, *alternatives):
        found = shutil.which(candidate_name)
        if found:
            return found
        for directory in _tor_browser_bin_dirs():
            candidate = directory / candidate_name
            if candidate.is_file():
                return str(candidate)
            candidate = directory / "PluggableTransports" / candidate_name
            if candidate.is_file():
                return str(candidate)
    return None


def _alias_meek(text: str) -> str:
    """Modern Tor uses the meek_lite transport from obfs4proxy."""
    lower = text.lower()
    for prefix in ("meek-azure ", "meek "):
        if lower.startswith(prefix):
            return "meek_lite " + text[len(prefix):].lstrip()
    return text


def _clean_bridges(raw: object) -> list[str]:
    """Normalize pasted bridge lines (one per line, optional 'Bridge ' prefix)."""
    lines = raw if isinstance(raw, list) else str(raw or "").splitlines()
    bridges: list[str] = []
    for line in lines:
        if not isinstance(line, str):
            continue
        text = " ".join(line.strip().split())
        if text.lower().startswith("bridge "):
            text = text[7:].strip()
        if text.lower().startswith("plain "):
            text = text[6:].strip()
        if not text or len(text) > 512:
            continue
        if text.startswith("-"):
            continue
        if any(ord(char) < 32 for char in text):
            continue
        bridges.append(_alias_meek(text))
    return bridges[:8]


def _bridge_tor_args(bridges: list[str]) -> tuple[list[str], str]:
    """Build Tor arguments for bridge lines, resolving pluggable transports."""
    if not bridges:
        return [], ""

    cleaned = [_alias_meek(bridge) for bridge in bridges]
    plugins: dict[str, str] = {}
    for bridge in cleaned:
        kind = bridge.split(" ", 1)[0].lower()
        if kind in _TRANSPORT_PLUGINS:
            if kind not in plugins:
                plugin = _TRANSPORT_PLUGINS[kind]
                binary = _transport_binary(plugin, _TRANSPORT_ALTERNATIVES.get(kind, ()))
                if not binary:
                    names = " or ".join((plugin, *_TRANSPORT_ALTERNATIVES.get(kind, ())))
                    return [], (
                        f"This bridge needs {names}, which is not installed."
                    )
                plugins[kind] = binary
        elif re.match(r"^[A-Za-z]", kind) and ":" not in kind:
            return [], f"Unsupported bridge type: {kind}."

    args = ["--UseBridges", "1"]
    for kind, binary in plugins.items():
        args += ["--ClientTransportPlugin", f"{kind} exec {binary}"]
    for bridge in cleaned:
        args += ["--Bridge", bridge]
    return args, ""


_TOR_START_LOCK = asyncio.Lock()
_TOR_PROCESS: Optional[subprocess.Popen] = None
_TOR_CONFIG_SIG = ""


def _tor_log_tail(home: pathlib.Path, limit: int = 300) -> str:
    try:
        text = (home / "tor.log").read_text(errors="replace").strip()
    except OSError:
        return ""
    return text[-limit:]


async def _tcp_open(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        _reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout
        )
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        return True
    except Exception:
        return False


def _tor_cookie_candidates() -> list[pathlib.Path]:
    candidates: list[pathlib.Path] = []
    env_cookie = os.getenv("ANONGPT_TOR_COOKIE")
    if env_cookie:
        candidates.append(pathlib.Path(env_cookie))
    candidates.append(_tor_home() / "control_auth_cookie")
    roots = [
        os.getenv("ANONGPT_TOR_DATA_DIR"),
        os.path.expanduser("~/.tor"),
        os.path.expanduser("~/.local/share/tor"),
        "/var/run/tor",
        "/run/tor",
        "/var/lib/tor",
    ]
    for root in roots:
        if root:
            candidates.append(pathlib.Path(root) / "control_auth_cookie")
            candidates.append(pathlib.Path(root) / "control.authcookie")
    return candidates


async def _tor_read_reply(reader: asyncio.StreamReader) -> list[str]:
    """Read one Tor control reply (single or multi-line) into text lines."""
    lines: list[str] = []
    while True:
        raw = await reader.readline()
        if not raw:
            return lines
        text = raw.decode(errors="replace").rstrip("\r\n")
        if text.startswith("250+"):
            lines.append(text[4:])
            while True:
                data = await reader.readline()
                if not data:
                    return lines
                entry = data.decode(errors="replace").rstrip("\r\n")
                if entry == ".":
                    break
                lines.append(entry)
            await reader.readline()
            return lines
        if text.startswith("250-"):
            lines.append(text[4:])
            continue
        if text.startswith("250 "):
            lines.append(text[4:])
            return lines
        if text[:1] in ("4", "5"):
            raise RuntimeError(text)
        return lines


async def _tor_getinfo(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, key: str
) -> list[str]:
    writer.write(f"GETINFO {key}\r\n".encode())
    await writer.drain()
    return await _tor_read_reply(reader)


# Relay address/country lookups are cached locally for the process lifetime.
_RELAY_IP_CACHE: dict[str, str] = {}
_COUNTRY_CACHE: dict[str, str] = {}


def _parse_circuits(lines: list[str]) -> list[dict]:
    """Parse Tor circuit-status lines (path is optional on internal circuits)."""
    circuits: list[dict] = []
    for line in lines:
        parts = line.split(" ")
        if len(parts) < 3:
            continue
        status = parts[1]
        if status == "CLOSED":
            continue
        # The path (if present) is the only token without '='; everything
        # else is KEY=VALUE metadata. Circuit-status omits the path for
        # one-hop internal circuits.
        path_token = ""
        meta: dict[str, str] = {}
        for extra in parts[2:]:
            if "=" in extra:
                key, value = extra.split("=", 1)
                meta[key] = value
            elif not path_token:
                path_token = extra
        relays: list[dict] = []
        for hop in path_token.split(","):
            if not hop:
                continue
            body = hop[1:] if hop.startswith("$") else hop
            fingerprint, _, name = body.partition("~")
            fingerprint = fingerprint.strip().upper()
            relays.append(
                {
                    "name": name or fingerprint[:12] or "—",
                    "fingerprint": fingerprint,
                    "country": "",
                }
            )
        circuits.append(
            {
                "id": parts[0],
                "status": status,
                "path": [r["name"] for r in relays],
                "relays": relays,
                "purpose": meta.get("PURPOSE", ""),
                "buildFlags": meta.get("BUILD_FLAGS", ""),
                "created": meta.get("TIME_CREATED", ""),
            }
        )
    return circuits



async def _tor_control_open(
    port: int, cookie_path: Optional[str]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Open an authenticated control-port connection."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    cookie_hex = ""
    if cookie_path:
        try:
            cookie_hex = pathlib.Path(cookie_path).read_bytes().hex()
        except OSError:
            cookie_hex = ""
    auth = f"AUTHENTICATE {cookie_hex}".strip()
    writer.write(f"{auth}\r\n".encode())
    await writer.drain()
    reply = (await reader.readline()).decode(errors="replace")
    if not reply.startswith("250"):
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        raise RuntimeError(reply.strip() or "Tor control authentication failed")
    return reader, writer


async def _tor_control_circuits(port: int, cookie_path: Optional[str]) -> list[dict]:
    reader, writer = await _tor_control_open(port, cookie_path)
    try:
        circuits = _parse_circuits(await _tor_getinfo(reader, writer, "circuit-status"))
        # Best-effort country lookup straight from Tor's own GeoIP data.
        looked_up: set[str] = set()
        for circuit in circuits:
            for relay in circuit["relays"]:
                fingerprint = relay["fingerprint"]
                if not fingerprint:
                    continue
                if fingerprint in looked_up:
                    cached_ip = _RELAY_IP_CACHE.get(fingerprint, "")
                    if cached_ip:
                        relay["country"] = _COUNTRY_CACHE.get(cached_ip, "")
                    continue
                looked_up.add(fingerprint)
                ip = _RELAY_IP_CACHE.get(fingerprint, "")
                if not ip:
                    try:
                        ns = await _tor_getinfo(reader, writer, f"ns/id/${fingerprint}")
                        rline = next((l for l in ns if l.startswith("r ")), "")
                        fields = rline.split()
                        if len(fields) >= 7:
                            ip = fields[6]
                            _RELAY_IP_CACHE[fingerprint] = ip
                    except Exception:
                        ip = ""
                if not ip:
                    continue
                if ip not in _COUNTRY_CACHE:
                    try:
                        info = await _tor_getinfo(reader, writer, f"ip-to-country/{ip}")
                        match = next((l for l in info if l.startswith("ip-to-country/")), "")
                        _COUNTRY_CACHE[ip] = match.split("=", 1)[1].strip().lower() if "=" in match else ""
                    except Exception:
                        _COUNTRY_CACHE[ip] = ""
                relay["country"] = _COUNTRY_CACHE.get(ip, "")

        return circuits
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def _tor_control_bootstrap(port: int, cookie_path: Optional[str]) -> Optional[int]:
    """Read Tor's bootstrap percentage from the control port."""
    reader, writer = await _tor_control_open(port, cookie_path)
    try:
        lines = await _tor_getinfo(reader, writer, "status/bootstrap-phase")
        text = " ".join(lines)
        match = re.search(r"PROGRESS=(\d+)", text)
        return int(match.group(1)) if match else None
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def health(_: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "service": "secdoc-guard",
            "capabilities": {
                "training": True,
                "visionTraining": True,
                "textTraining": True,
            },
            "engine": {
                "ner": pii_guard.ner_mode,
                "search": search_engine.search_mode,
                "vision": vision_guard.vision_mode,
                "training": "online-incremental",
            },
            "sam3": vision_guard.sam3_status(),
            "training": {
                "vision": vision_guard.training_status(),
                "text": pii_guard.training_status(),
            },
        }
    )


async def analyze(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    text = payload.get("text")
    if not isinstance(text, str):
        return JSONResponse({"error": "Field 'text' must be a string"}, status_code=400)

    return JSONResponse(await asyncio.to_thread(pii_guard.analyze, text))


_whisper_model = None
_whisper_lock = threading.Lock()


def _transcribe_audio_bytes(audio_bytes: bytes, suffix: str = ".wav") -> dict:
    """Transcribe audio with local Whisper and run the same NER model on the transcript."""
    global _whisper_model
    try:
        import whisper  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Whisper is not installed. Run: .venv/bin/pip install openai-whisper"
        ) from exc

    model_name = os.getenv("WHISPER_MODEL", "base")
    with _whisper_lock:
        if _whisper_model is None:
            _whisper_model = whisper.load_model(model_name)
        model = _whisper_model

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        result = model.transcribe(tmp_path)
        transcript = (result.get("text") or "").strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    analysis = pii_guard.analyze(transcript) if transcript else {"entities": [], "redacted": "", "tokenMap": {}}
    return {"text": transcript, "analysis": analysis}


async def transcribe(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    audio_b64 = payload.get("audio")
    if not isinstance(audio_b64, str) or not audio_b64.strip():
        return JSONResponse({"error": "Field 'audio' must be a non-empty base64 string"}, status_code=400)

    if "," in audio_b64 and audio_b64.startswith("data:"):
        audio_b64 = audio_b64.split(",", 1)[1]

    try:
        audio_bytes = base64.b64decode(audio_b64, validate=True)
    except Exception:
        return JSONResponse({"error": "Invalid base64 audio data"}, status_code=400)

    filename = payload.get("filename") or "audio.wav"
    suffix = pathlib.Path(str(filename)).suffix or ".wav"
    if not suffix.startswith(".") or len(suffix) > 10:
        suffix = ".wav"

    try:
        result = await asyncio.to_thread(_transcribe_audio_bytes, audio_bytes, suffix)
        return JSONResponse(result)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=501)
    except Exception as exc:
        return JSONResponse({"error": f"Transcription failed: {exc}"}, status_code=500)


async def rehydrate(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    text = payload.get("text")
    token_map = payload.get("tokenMap", {})
    if not isinstance(text, str):
        return JSONResponse({"error": "Field 'text' must be a string"}, status_code=400)
    if not isinstance(token_map, dict):
        return JSONResponse({"error": "Field 'tokenMap' must be an object"}, status_code=400)

    clean_map = {str(k): str(v) for k, v in token_map.items() if isinstance(k, str) and isinstance(v, str)}
    return JSONResponse({"text": pii_guard.rehydrate(text, clean_map)})


async def search(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    query = payload.get("query", "")
    notes = payload.get("notes", [])
    if not isinstance(query, str) or not isinstance(notes, list):
        return JSONResponse({"error": "Invalid query or notes payload"}, status_code=400)

    # TF-IDF fitting is CPU work; keep it off the event loop like /analyze and /segment.
    return JSONResponse(await asyncio.to_thread(search_engine.rank, query, notes))


async def segment(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    image_b64 = payload.get("imageBase64")
    if not isinstance(image_b64, str) or not image_b64.strip():
        return JSONResponse({"error": "Field 'imageBase64' must be a non-empty string"}, status_code=400)

    prompts = payload.get("prompts")
    if prompts is not None and (not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts)):
        return JSONResponse({"error": "Field 'prompts' must be a list of strings"}, status_code=400)

    mode = payload.get("mode", "blur")
    if not isinstance(mode, str):
        return JSONResponse({"error": "Field 'mode' must be a string"}, status_code=400)

    blur_strength = payload.get("blurStrength", 45)
    try:
        blur_strength = int(blur_strength)
    except (TypeError, ValueError):
        return JSONResponse({"error": "Field 'blurStrength' must be an integer"}, status_code=400)

    manual_boxes = payload.get("manualBoxes")
    if manual_boxes is not None and not isinstance(manual_boxes, list):
        return JSONResponse({"error": "Field 'manualBoxes' must be a list"}, status_code=400)

    exclude_boxes = payload.get("excludeBoxes")
    if exclude_boxes is not None and not isinstance(exclude_boxes, list):
        return JSONResponse({"error": "Field 'excludeBoxes' must be a list"}, status_code=400)

    resolution = payload.get("resolution")
    if resolution is not None:
        try:
            resolution = int(resolution)
        except (TypeError, ValueError):
            return JSONResponse({"error": "Field 'resolution' must be an integer"}, status_code=400)

    try:
        result = await asyncio.to_thread(
            vision_guard.segment_and_redact,
            image_b64,
            prompts=prompts,
            mode=mode,
            blur_strength=blur_strength,
            manual_boxes=manual_boxes,
            exclude_boxes=exclude_boxes,
            resolution=resolution,
        )
    except Exception as exc:
        return JSONResponse({"error": f"Failed to process image: {exc}"}, status_code=400)

    return JSONResponse(result)


async def train_one(request: Request) -> JSONResponse:
    """Fine-tune the local visual anonymisation model on one user-corrected image."""
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    image_b64 = payload.get("imageBase64")
    if not isinstance(image_b64, str) or not image_b64.strip():
        return JSONResponse({"error": "Field 'imageBase64' must be a non-empty string"}, status_code=400)

    ground_truth = payload.get("groundTruth", [])
    prediction = payload.get("prediction", [])
    rejected = payload.get("rejected", [])
    prompts = payload.get("prompts")
    if not isinstance(ground_truth, list) or not isinstance(prediction, list) or not isinstance(rejected, list):
        return JSONResponse(
            {"error": "Fields 'groundTruth', 'prediction', and 'rejected' must be lists"},
            status_code=400,
        )
    if prompts is not None and (not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts)):
        return JSONResponse({"error": "Field 'prompts' must be a list of strings"}, status_code=400)

    sample_id = payload.get("sampleId")
    if sample_id is not None and not isinstance(sample_id, str):
        sample_id = str(sample_id)

    try:
        result = await asyncio.to_thread(
            vision_guard.train_one,
            image_b64,
            ground_truth=ground_truth,
            prediction=prediction,
            rejected=rejected,
            prompts=prompts,
            sample_id=sample_id,
            width=payload.get("width"),
            height=payload.get("height"),
        )
    except Exception as exc:
        return JSONResponse({"error": f"Failed to fine-tune image model: {exc}"}, status_code=400)

    return JSONResponse(result)


async def train_text(request: Request) -> JSONResponse:
    """Fine-tune the local text anonymisation model on one user correction."""
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return JSONResponse({"error": "Field 'text' must be a non-empty string"}, status_code=400)

    corrected = payload.get("corrected")
    if corrected is None:
        corrected = payload.get("findings", [])
    if not isinstance(corrected, list):
        return JSONResponse({"error": "Field 'corrected' must be a list"}, status_code=400)

    predicted = payload.get("predicted")
    if predicted is not None and not isinstance(predicted, list):
        return JSONResponse({"error": "Field 'predicted' must be a list"}, status_code=400)

    rejected = payload.get("rejected")
    if rejected is not None and not isinstance(rejected, list):
        return JSONResponse({"error": "Field 'rejected' must be a list"}, status_code=400)

    action = payload.get("action")
    if action is not None and not isinstance(action, str):
        action = str(action)

    try:
        result = await asyncio.to_thread(
            pii_guard.train_from_correction,
            text,
            corrected=corrected,
            predicted=predicted,
            rejected=rejected,
            action=action,
        )
    except Exception as exc:
        return JSONResponse({"error": f"Failed to fine-tune text model: {exc}"}, status_code=400)

    return JSONResponse(result)


async def train_status(_: Request) -> JSONResponse:
    return JSONResponse(
        {
            "vision": vision_guard.training_status(),
            "text": pii_guard.training_status(),
        }
    )


# ---- SAM 3 model install (Vault → Anon features → SAM 3 vision) ----------
_SAM3_INSTALLER_PATH = pathlib.Path(__file__).resolve().parent.parent / "tools" / "install_sam3.py"
_sam3_install_lock = threading.Lock()
_sam3_install_thread: Optional[threading.Thread] = None


def _sam3_installer():
    import importlib.util

    spec = importlib.util.spec_from_file_location("anongpt_sam3_installer", _SAM3_INSTALLER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"SAM 3 installer not found: {_SAM3_INSTALLER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sam3_install_worker(hf_token: Optional[str], mirror: Optional[str]) -> None:
    global _sam3_install_thread
    try:
        installer = _sam3_installer()
        installer.install(hf_token=hf_token, mirror=mirror or installer.DEFAULT_MIRROR)
    except Exception:
        # The installer records the error in its status file.
        pass
    finally:
        vision_guard.refresh_sam3()
        with _sam3_install_lock:
            _sam3_install_thread = None


async def sam3_status(_: Request) -> JSONResponse:
    installer = _sam3_installer()
    status = installer.read_status()
    status["installed"] = installer.STATE_PATH.is_file()
    status["vision"] = vision_guard.sam3_status()
    active = bool(_sam3_install_thread is not None and _sam3_install_thread.is_alive())
    status["installing"] = active
    if status.get("state") == "installing" and not active:
        # A guard restart kills the installer thread; don't leave the UI polling forever.
        status["state"] = "error"
        status["error"] = "Install interrupted (guard restarted); click Install to resume."
        status["message"] = status["error"]
    return JSONResponse(status)


async def sam3_install(request: Request) -> JSONResponse:
    global _sam3_install_thread
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    token = (payload or {}).get("hfToken") or os.getenv("HF_TOKEN")
    mirror = (payload or {}).get("mirror")
    with _sam3_install_lock:
        if _sam3_install_thread is not None and _sam3_install_thread.is_alive():
            return JSONResponse({"ok": True, "started": False, "message": "Install already running."})
        installer = _sam3_installer()
        installer.write_status(
            state="installing",
            step="queued",
            message="Starting SAM 3 install…",
            progress=0.0,
            error=None,
            log=[],
        )
        _sam3_install_thread = threading.Thread(
            target=_sam3_install_worker,
            args=(token if isinstance(token, str) else None, mirror if isinstance(mirror, str) else None),
            daemon=True,
            name="sam3-install",
        )
        _sam3_install_thread.start()
    return JSONResponse({"ok": True, "started": True})


async def sam3_uninstall(_: Request) -> JSONResponse:
    global _sam3_install_thread
    with _sam3_install_lock:
        if _sam3_install_thread is not None and _sam3_install_thread.is_alive():
            return JSONResponse({"ok": False, "error": "Install is running; wait for it to finish."}, status_code=409)
        installer = _sam3_installer()
        await asyncio.to_thread(installer.uninstall)
    vision_guard.refresh_sam3()
    return JSONResponse({"ok": True})


async def train_history(_: Request) -> JSONResponse:
    """Metadata-only replay/correction history for both local adapters."""
    return JSONResponse(
        {
            "vision": vision_guard.training_status().get("history", []),
            "text": pii_guard.training_status().get("history", []),
        }
    )


async def train_reset(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    target = str((payload or {}).get("target", "all")).lower()
    out: dict = {"ok": True}
    if target in ("all", "vision"):
        out["vision"] = await asyncio.to_thread(vision_guard.reset_finetuning)
    if target in ("all", "text"):
        out["text"] = await asyncio.to_thread(pii_guard.reset_finetuning)
    return JSONResponse(out)


async def train_undo(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    target = str((payload or {}).get("target", "all")).lower()
    out: dict = {"ok": True}
    if target in ("all", "vision"):
        out["vision"] = await asyncio.to_thread(vision_guard.undo_last_finetuning)
    if target in ("all", "text"):
        out["text"] = await asyncio.to_thread(pii_guard.undo_last_finetuning)
    return JSONResponse(out)



async def _tor_bootstrap_status() -> tuple[bool, Optional[int]]:
    """Return (control reachable, bootstrap percent) for a local Tor."""
    for port in _tor_control_ports():
        cookies = [str(path) for path in _tor_cookie_candidates() if path.exists()]
        for cookie in cookies or [None]:
            try:
                percent = await asyncio.wait_for(
                    _tor_control_bootstrap(port, cookie), timeout=1.5
                )
                return True, percent
            except Exception:
                continue
    return False, None


async def tor_status(request: Request) -> JSONResponse:
    proxy = _normalize_proxy(request.query_params.get("proxy") or DEFAULT_TOR_PROXY)
    if not proxy:
        return JSONResponse({"error": "Invalid proxy address"}, status_code=400)
    parsed = urllib.parse.urlparse(proxy)
    reachable = await _tcp_open(parsed.hostname, parsed.port, 2.0)
    control, bootstrap = (False, None)
    if reachable:
        control, bootstrap = await _tor_bootstrap_status()
    return JSONResponse(
        {
            "proxy": proxy,
            "reachable": reachable,
            "control": control,
            "bootstrap": bootstrap,
        }
    )


async def _stop_managed_tor() -> None:
    global _TOR_PROCESS, _TOR_CONFIG_SIG
    process = _TOR_PROCESS
    _TOR_PROCESS = None
    _TOR_CONFIG_SIG = ""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    for _ in range(20):
        if process.poll() is not None:
            return
        await asyncio.sleep(0.1)
    if process.poll() is None:
        process.kill()


async def _start_tor(proxy: str, bridges: list[str], bridge_source: str = "custom") -> dict:
    """Start a local Tor with the given bridges (idempotent)."""
    global _TOR_PROCESS, _TOR_CONFIG_SIG

    parsed = urllib.parse.urlparse(proxy)
    host = parsed.hostname or ""
    port = parsed.port or 0
    if host not in ("127.0.0.1", "localhost", "::1"):
        return {"running": False, "error": "Onionize can only start a local Tor proxy."}
    if not port:
        return {"running": False, "error": "Invalid Tor proxy port."}

    signature = f"{host}:{port}|" + "\n".join(bridges)

    # Restart our own Tor when the bridge configuration changed.
    managed_alive = _TOR_PROCESS is not None and _TOR_PROCESS.poll() is None
    if managed_alive and _TOR_CONFIG_SIG != signature:
        await _stop_managed_tor()
        managed_alive = False

    if await _tcp_open(host, port, 0.5):
        if bridges and not managed_alive and bridge_source != "builtin":
            return {
                "running": False,
                "error": "Tor is already running without bridges. Close it, then turn Onionize on again.",
            }
        # Built-in Tor Browser bridges are only applied to Tor we start; if Tor
        # is already listening, reuse it (e.g. Tor Browser's own bridge setup).
        return {"running": True, "started": False}

    binary = _tor_binary()
    if not binary:
        return {"running": False, "error": "Tor is not installed."}

    bridge_args, bridge_error = _bridge_tor_args(bridges)
    if bridge_error:
        return {"running": False, "error": bridge_error}

    home = _tor_home()
    try:
        home.mkdir(parents=True, exist_ok=True)
        os.chmod(home, 0o700)
        (home / "tor.log").touch()
    except OSError:
        return {"running": False, "error": "The Tor data folder is not writable."}

    if _TOR_PROCESS is None or _TOR_PROCESS.poll() is not None:
        control_port = _tor_control_ports()[0]
        # Skip the distro torrc: Debian/Ubuntu set "User debian-tor", which
        # makes Tor refuse to run as a normal user. Our config is explicit.
        torrc = home / "torrc"
        try:
            torrc.touch(exist_ok=True)
        except OSError:
            return {"running": False, "error": "The Tor data folder is not writable."}
        args = [
            binary,
            "--defaults-torrc",
            str(torrc),
            "-f",
            str(torrc),
            "--SocksPort",
            f"{host}:{port}",
            "--ControlPort",
            f"127.0.0.1:{control_port}",
            "--CookieAuthentication",
            "1",
            "--DataDirectory",
            str(home),
            "--Log",
            f"notice file {home / 'tor.log'}",
            "--ClientOnly",
            "1",
            *bridge_args,
        ]
        try:
            _TOR_PROCESS = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
        except OSError:
            _TOR_PROCESS = None
            return {"running": False, "error": "Tor could not start."}
        _TOR_CONFIG_SIG = signature

    process = _TOR_PROCESS
    for _ in range(50):
        if process is not None and process.poll() is not None:
            details = _tor_log_tail(home)
            _TOR_PROCESS = None
            _TOR_CONFIG_SIG = ""
            return {"running": False, "error": "Tor could not start.", "details": details}
        if await _tcp_open(host, port, 0.3):
            return {
                "running": True,
                "started": True,
                "pid": process.pid if process else None,
            }
        await asyncio.sleep(0.2)

    return {"running": False, "starting": True}


async def tor_start(request: Request) -> JSONResponse:
    """Start (or restart) the local Tor process, applying bridge lines."""
    if not _valid_origin(request.headers.get("origin")):
        return JSONResponse({"error": "Origin not allowed"}, status_code=403)
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        payload = {}
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    proxy = _normalize_proxy(payload.get("proxy") or DEFAULT_TOR_PROXY)
    if not proxy:
        return JSONResponse({"error": "Invalid Tor proxy address"}, status_code=400)

    bridges = _clean_bridges(payload.get("bridges"))
    bridge_source = str(payload.get("bridgeSource") or "custom").strip() or "custom"

    async with _TOR_START_LOCK:
        result = await _start_tor(proxy, bridges, bridge_source)
    return JSONResponse(result)


async def tor_chat(request: Request) -> JSONResponse | StreamingResponse:
    """Relay one OpenAI-compatible request through Tor without storing it."""
    if not _valid_origin(request.headers.get("origin")):
        return JSONResponse({"error": "Origin not allowed"}, status_code=403)
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    target = payload.get("url")
    body = payload.get("body")
    if not _valid_target(target):
        return JSONResponse({"error": "Field 'url' must be an http(s) URL"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "Field 'body' must be a JSON object"}, status_code=400)

    proxy = _normalize_proxy(payload.get("proxy") or DEFAULT_TOR_PROXY)
    if not proxy:
        return JSONResponse({"error": "Invalid Tor proxy address"}, status_code=400)

    headers = _forward_headers(payload.get("headers"))


    events: "queue.Queue[tuple]" = queue.Queue()

    def worker() -> None:
        session = requests.Session()
        session.trust_env = False
        try:
            resp = session.post(
                target,
                headers=headers,
                json=body,
                stream=True,
                timeout=(15, 300),
                proxies={"http": proxy, "https": proxy},
            )
            events.put(("head", resp.status_code, resp.headers.get("content-type", ""), resp))
            try:
                for chunk in resp.iter_content(chunk_size=4096):
                    if chunk:
                        events.put(("data", chunk))
            finally:
                resp.close()
            events.put(("end",))
        except Exception as exc:  # noqa: BLE001 - surfaced to the app
            events.put(("error", f"Tor request failed: {exc}"))
        finally:
            session.close()

    threading.Thread(target=worker, daemon=True).start()
    head = await asyncio.to_thread(events.get)
    if head[0] == "error":
        return JSONResponse({"error": head[1]}, status_code=502)

    _, status_code, content_type, response = head
    media_type = content_type or "application/json"

    async def relay():
        try:
            while True:
                item = await asyncio.to_thread(events.get)
                if item[0] == "data":
                    yield item[1]
                elif item[0] == "end":
                    break
                else:
                    break
        finally:
            try:
                response.close()
            except Exception:
                pass

    return StreamingResponse(
        relay(),
        status_code=status_code,
        media_type=media_type,
        headers={"Cache-Control": "no-store"},
    )


async def tor_relays(_: Request) -> JSONResponse:
    """Best-effort view of the current Tor circuits (relay path nicknames)."""
    errors: list[str] = []
    for port in _tor_control_ports():
        cookies = [str(p) for p in _tor_cookie_candidates() if p.exists()]
        for cookie in cookies or [None]:
            try:
                circuits = await asyncio.wait_for(_tor_control_circuits(port, cookie), timeout=4.0)
                return JSONResponse(
                    {
                        "available": True,
                        "controlPort": port,
                        "circuits": circuits,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - fall through to next candidate
                errors.append(f"{port}: {exc}")

    return JSONResponse(
        {
            "available": False,
            "circuits": [],
            "error": "Tor control port not reachable. Enable 'ControlPort 9051' and cookie authentication in torrc.",
            "details": errors[-2:],
        }
    )

app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/analyze", analyze, methods=["POST"]),
        Route("/transcribe", transcribe, methods=["POST"]),
        Route("/rehydrate", rehydrate, methods=["POST"]),
        Route("/search", search, methods=["POST"]),
        Route("/segment", segment, methods=["POST"]),
        Route("/train-one", train_one, methods=["POST"]),
        Route("/train-text", train_text, methods=["POST"]),
        Route("/train/status", train_status, methods=["GET"]),
        Route("/train/history", train_history, methods=["GET"]),
        Route("/train/reset", train_reset, methods=["POST"]),
        Route("/train/undo", train_undo, methods=["POST"]),
        Route("/sam3/status", sam3_status, methods=["GET"]),
        Route("/sam3/install", sam3_install, methods=["POST"]),
        Route("/sam3/uninstall", sam3_uninstall, methods=["POST"]),
        Route("/tor", tor_chat, methods=["POST"]),
        Route("/tor/status", tor_status, methods=["GET"]),
        Route("/tor/start", tor_start, methods=["POST"]),
        Route("/tor/relays", tor_relays, methods=["GET"]),
    ],
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    ],
)
