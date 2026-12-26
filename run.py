#!/usr/bin/env python3
"""Single-script launcher to turn the AnonGPT app ON and OFF.

Starts/stops all local services:
  1. Web PWA static server (default: http://127.0.0.1:3000)
  2. Local SAM 3 + PHI Guard ASGI server (default: http://127.0.0.1:8787)
  3. Local PdfRedactor ASGI server for uploaded PDFs (default: http://127.0.0.1:8000)

Usage:
  python3 run.py                 # Start foreground (Ctrl+C turns everything off)
  python3 run.py start --daemon  # Turn ON in background
  python3 run.py stop            # Turn OFF background services
  python3 run.py toggle          # Turn ON if off, or OFF if running
  python3 run.py status          # Check running state & Guard/PdfRedactor health
  python3 run.py setup           # Install/verify Guard deps and en_core_web_sm
  python3 run.py setup --no-install  # Verify only (no downloads)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
PID_FILE = ROOT / ".secdoc.pids.json"
LEGACY_PID_FILE = ROOT / ".private-brief.pids.json"
LOG_DIR = ROOT / ".logs"
PDF_REDACTOR_DIR = ROOT / "PdfRedactor"
DEFAULT_PDF_REDACTOR_PORT = 8000


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            state = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
            if state == "Z":
                return False
        except (OSError, IndexError):
            pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def can_bind_port(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # Match what uvicorn/http.server do: a port in TIME_WAIT from a just
        # stopped process is still bindable with SO_REUSEADDR.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def load_state() -> dict:
    for path in (PID_FILE, LEGACY_PID_FILE):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return {}


def save_state(state: dict) -> None:
    PID_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def clear_state() -> None:
    for path in (PID_FILE, LEGACY_PID_FILE):
        if path.exists():
            path.unlink()


def terminate_process(pid: int, name: str, timeout: float = 3.0) -> None:
    if not is_pid_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_pid_alive(pid):
            print(f"Stopped {name} (PID {pid})")
            return
        time.sleep(0.1)

    try:
        os.kill(pid, signal.SIGKILL)
        print(f"Force-stopped {name} (PID {pid})")
    except OSError:
        pass


def resolve_guard_python(explicit: Optional[str] = None) -> str:
    """Pick explicit/env Python or a local venv containing uvicorn, else sys.executable."""
    candidate = explicit or os.getenv("SECDOC_GUARD_PYTHON")
    if candidate:
        return candidate

    venv_pythons = [
        ROOT / ".venv" / "bin" / "python",
        ROOT / "venv" / "bin" / "python",
        ROOT / ".venv" / "Scripts" / "python.exe",
    ]
    for vp in venv_pythons:
        if vp.exists():
            try:
                chk = subprocess.run(
                    [str(vp), "-c", "import uvicorn"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                if chk.returncode == 0:
                    return str(vp)
            except Exception:
                pass
    return sys.executable


def resolve_pdf_redactor_python(explicit: Optional[str] = None) -> str:
    """Pick a Python with the PdfRedactor deps (fastapi + fitz), preferring its venv."""
    candidate = explicit or os.getenv("PDF_REDACTOR_PYTHON")
    if candidate:
        return candidate

    venv_pythons = [
        PDF_REDACTOR_DIR / ".venv" / "bin" / "python",
        PDF_REDACTOR_DIR / "venv" / "bin" / "python",
        PDF_REDACTOR_DIR / ".venv" / "Scripts" / "python.exe",
    ]
    for vp in venv_pythons:
        if vp.exists():
            try:
                chk = subprocess.run(
                    [str(vp), "-c", "import uvicorn, fastapi, fitz"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                if chk.returncode == 0:
                    return str(vp)
            except Exception:
                pass
    return sys.executable


def load_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines (like PdfRedactor/.env) without importing dotenv."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def fetch_pdf_redactor_health(url: str, timeout: float = 1.5) -> Optional[dict]:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # /health returns 503 when Ollama is offline; regex redaction still works.
        if exc.code == 503:
            try:
                return json.loads(exc.read().decode("utf-8"))
            except (json.JSONDecodeError, OSError):
                return {"status": "degraded", "ollama_reachable": False}
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        pass
    return None


def fetch_guard_health(url: str, timeout: float = 1.5) -> Optional[dict]:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        pass
    return None


def stop_app() -> bool:
    state = load_state()
    processes = state.get("processes", {})
    if not processes:
        print("AnonGPT is already OFF.")
        clear_state()
        return False

    for name, info in processes.items():
        pid = int(info.get("pid", 0))
        if is_pid_alive(pid):
            terminate_process(pid, name)
        else:
            print(f"{name} (PID {pid}) was not running.")

    clear_state()
    print("AnonGPT is now OFF.")
    return True


def wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_in_use(host, port):
            return True
        time.sleep(0.15)
    return False


def start_app(
    web_port: int = 3000,
    guard_port: int = 8787,
    host: str = "127.0.0.1",
    with_guard: bool = True,
    daemon: bool = False,
    open_browser: bool = False,
    guard_python: Optional[str] = None,
    sam3_mode: str = "auto",
    pdf_redactor_port: int = DEFAULT_PDF_REDACTOR_PORT,
    with_pdf_redactor: bool = True,
    pdf_redactor_python: Optional[str] = None,
) -> int:
    existing = load_state().get("processes", {})
    if any(is_pid_alive(int(info.get("pid", 0))) for info in existing.values()):
        print("AnonGPT is already ON. Run `python3 run.py stop` or `python3 run.py status`.")
        return 0

    if not can_bind_port(host, web_port):
        print(f"Port {web_port} is already in use. Try `--web-port <port>`.", file=sys.stderr)
        return 1
    if with_guard and not can_bind_port(host, guard_port):
        print(f"Port {guard_port} is already in use. Try `--guard-port <port>` or `--no-guard`.", file=sys.stderr)
        return 1
    if with_pdf_redactor and not can_bind_port(host, pdf_redactor_port):
        print(
            f"Port {pdf_redactor_port} is already in use. Try `--pdf-redactor-port <port>` or `--no-pdf-redactor`.",
            file=sys.stderr,
        )
        return 1

    LOG_DIR.mkdir(exist_ok=True)
    web_log = open(LOG_DIR / "web.log", "w", encoding="utf-8")
    guard_log = open(LOG_DIR / "guard.log", "w", encoding="utf-8") if with_guard else None
    pdf_log = open(LOG_DIR / "pdf-redactor.log", "w", encoding="utf-8") if with_pdf_redactor else None

    started: dict[str, subprocess.Popen] = {}
    state: dict = {
        "app": "secdoc",
        "host": host,
        "web_port": web_port,
        "guard_port": guard_port if with_guard else None,
        "pdf_redactor_port": pdf_redactor_port if with_pdf_redactor else None,
        "processes": {},
    }

    try:
        web_proc = subprocess.Popen(
            [sys.executable, "-m", "http.server", str(web_port), "--bind", host],
            cwd=str(ROOT),
            stdout=web_log,
            stderr=subprocess.STDOUT,
            start_new_session=daemon,
        )
        started["web"] = web_proc
        state["processes"]["web"] = {"pid": web_proc.pid, "url": f"http://{host}:{web_port}"}

        guard_py = None
        if with_guard:
            guard_py = resolve_guard_python(guard_python)
            guard_env = os.environ.copy()
            if sam3_mode == "on":
                guard_env["ENABLE_SAM3"] = "1"
            elif sam3_mode == "off":
                guard_env["ENABLE_SAM3"] = "0"
            else:
                guard_env.setdefault("ENABLE_SAM3", "auto")

            guard_proc = subprocess.Popen(
                [
                    guard_py,
                    "-m",
                    "uvicorn",
                    "guard.server:app",
                    "--host",
                    host,
                    "--port",
                    str(guard_port),
                ],
                cwd=str(ROOT),
                env=guard_env,
                stdout=guard_log,
                stderr=subprocess.STDOUT,
                start_new_session=daemon,
            )
            started["guard"] = guard_proc
            state["processes"]["guard"] = {"pid": guard_proc.pid, "url": f"http://{host}:{guard_port}"}

        pdf_py = None
        if with_pdf_redactor:
            if not PDF_REDACTOR_DIR.is_dir():
                raise RuntimeError(f"PdfRedactor directory not found: {PDF_REDACTOR_DIR}")
            pdf_py = resolve_pdf_redactor_python(pdf_redactor_python)
            pdf_env = os.environ.copy()
            pdf_env.update(load_env_file(PDF_REDACTOR_DIR / ".env"))
            pdf_proc = subprocess.Popen(
                [
                    pdf_py,
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    host,
                    "--port",
                    str(pdf_redactor_port),
                ],
                cwd=str(PDF_REDACTOR_DIR),
                env=pdf_env,
                stdout=pdf_log,
                stderr=subprocess.STDOUT,
                start_new_session=daemon,
            )
            started["pdf-redactor"] = pdf_proc
            state["processes"]["pdf-redactor"] = {
                "pid": pdf_proc.pid,
                "url": f"http://{host}:{pdf_redactor_port}",
            }

        if not wait_for_port(host, web_port, timeout=6.0):
            raise RuntimeError(f"Web server failed to start on {host}:{web_port}. Check {LOG_DIR / 'web.log'}")

        if with_guard and not wait_for_port(host, guard_port, timeout=18.0):
            print(
                f"Warning: Local Blur Guard did not open port {guard_port} in time (check {LOG_DIR / 'guard.log'}). Web app is still running.",
                file=sys.stderr,
            )
        if with_pdf_redactor and not wait_for_port(host, pdf_redactor_port, timeout=18.0):
            print(
                f"Warning: PdfRedactor did not open port {pdf_redactor_port} in time "
                f"(check {LOG_DIR / 'pdf-redactor.log'}). PDF upload/redaction will be unavailable.",
                file=sys.stderr,
            )

        save_state(state)

        print("AnonGPT is ON:")
        print(f"  Web App:     http://{host}:{web_port}")
        if with_guard and started["guard"].poll() is None:
            guard_url = f"http://{host}:{guard_port}"
            health = fetch_guard_health(guard_url)
            eng = health.get("engine", {}) if health else {}
            vision = eng.get("vision", "starting")
            ner = eng.get("ner", "starting")
            print(f"  Blur Guard:  {guard_url}/health (vision={vision}, ner={ner}, python={guard_py})")
        if with_pdf_redactor and started["pdf-redactor"].poll() is None:
            pdf_url = f"http://{host}:{pdf_redactor_port}"
            health = fetch_pdf_redactor_health(pdf_url)
            ollama = "ok" if health and health.get("ollama_reachable") else "offline"
            print(f"  PdfRedactor: {pdf_url}/health (ollama={ollama}, python={pdf_py})")
        print(f"  Logs:        {LOG_DIR}")

        if open_browser:
            webbrowser.open(f"http://{host}:{web_port}")

        if daemon:
            print("Running in background. Run `python3 run.py stop` (or `toggle`) to turn it OFF.")
            return 0

        print("Press Ctrl+C to turn AnonGPT OFF...")

        def handle_signal(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        while True:
            if web_proc.poll() is not None:
                raise RuntimeError(f"Web server exited unexpectedly (code {web_proc.returncode}).")
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nShutting down AnonGPT...")
        stop_app()
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        for name, proc in started.items():
            terminate_process(proc.pid, name)
        clear_state()
        return 1
    finally:
        web_log.close()
        if guard_log is not None:
            guard_log.close()
        if pdf_log is not None:
            pdf_log.close()


def check_status() -> int:
    state = load_state()
    processes = state.get("processes", {})
    if not processes:
        print("AnonGPT is OFF.")
        return 1

    any_alive = False
    for name, info in processes.items():
        pid = int(info.get("pid", 0))
        url = info.get("url", "")
        alive = is_pid_alive(pid)
        any_alive = any_alive or alive
        status = "RUNNING" if alive else "DEAD"
        extra = ""
        if alive and name == "guard" and url:
            health = fetch_guard_health(url)
            if health:
                eng = health.get("engine", {})
                extra = f" (200 OK · vision={eng.get('vision', '?')}, ner={eng.get('ner', '?')})"
            else:
                extra = " (unhealthy)"
        if alive and name == "pdf-redactor" and url:
            health = fetch_pdf_redactor_health(url)
            if health:
                ollama = "ok" if health.get("ollama_reachable") else "offline"
                extra = f" (200 OK · ollama={ollama})"
            else:
                extra = " (unhealthy)"
        print(f"  {name:12s}: {status:7s} PID={pid} {url}{extra}")

    if not any_alive:
        clear_state()
        print("Cleaned up stale PID file. AnonGPT is OFF.")
        return 1
    return 0


def toggle_app(args: argparse.Namespace) -> int:
    state = load_state()
    processes = state.get("processes", {})
    if any(is_pid_alive(int(info.get("pid", 0))) for info in processes.values()):
        stop_app()
        return 0
    return start_app(
        web_port=args.web_port,
        guard_port=args.guard_port,
        host=args.host,
        with_guard=not args.no_guard,
        daemon=True,
        open_browser=args.open,
        guard_python=args.guard_python,
        sam3_mode=args.sam3,
        pdf_redactor_port=args.pdf_redactor_port,
        with_pdf_redactor=not args.no_pdf_redactor,
        pdf_redactor_python=args.pdf_redactor_python,
    )


def module_available(python: str, module: str) -> bool:
    try:
        check = subprocess.run(
            [python, "-c", f"import {module}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        return check.returncode == 0
    except Exception:
        return False


def setup_guard(args: argparse.Namespace) -> int:
    """Install/verify the local Guard runtime and the optional spaCy NER model."""
    python = resolve_guard_python(args.guard_python)
    print(f"AnonGPT setup using: {python}")

    core_modules = [
        ("Starlette", "starlette"),
        ("Uvicorn", "uvicorn"),
        ("Requests", "requests"),
        ("PySocks", "socks"),
        ("scikit-learn", "sklearn"),
        ("NumPy", "numpy"),
        ("Pillow", "PIL"),
        ("OpenCV", "cv2"),
    ]
    missing = [(name, module) for name, module in core_modules if not module_available(python, module)]

    if missing and not args.no_install:
        print("Installing Guard requirements from guard/requirements.txt …")
        subprocess.run(
            [python, "-m", "pip", "install", "-r", str(ROOT / "guard" / "requirements.txt")],
            check=False,
        )
        missing = [(name, module) for name, module in core_modules if not module_available(python, module)]

    if missing:
        print("Missing Guard dependencies: " + ", ".join(name for name, _ in missing))
    else:
        print("Guard core dependencies: OK")

    # spaCy NER is optional but is the main first-run quality upgrade.
    if not module_available(python, "spacy"):
        if args.no_install:
            print("spaCy: not installed (skipped; run `python3 run.py setup` to install it).")
        else:
            print("Installing spaCy …")
            subprocess.run([python, "-m", "pip", "install", "spacy>=3.8.0"], check=False)

    if module_available(python, "spacy"):
        if module_available(python, "en_core_web_sm"):
            print("spaCy model: en_core_web_sm OK")
        elif args.no_install:
            print("spaCy model: en_core_web_sm missing (install with `python -m spacy download en_core_web_sm`).")
        else:
            print("Downloading the en_core_web_sm spaCy model …")
            subprocess.run([python, "-m", "spacy", "download", "en_core_web_sm"], check=False)
            print("spaCy model:", "OK" if module_available(python, "en_core_web_sm") else "NOT INSTALLED")
    elif not args.no_install:
        print("spaCy: NOT INSTALLED")

    # SAM 3 is optional and large; report its state without downloading weights.
    sam3_state = pathlib.Path(
        os.getenv("ANONGPT_MODEL_DIR") or (pathlib.Path.home() / ".local/share/anongpt/models")
    ) / "sam3.json"
    sam3_ready = sam3_state.is_file()
    print("SAM 3 visual model:", "OK" if sam3_ready else "not installed (install from Vault → Anon features → SAM 3 vision)")
    if args.with_sam3 and not sam3_ready:
        print("  Run: python3 tools/install_sam3.py  (or use the Vault button in the web app).")

    # Final import check exercises guard.server (routes, adapters, policy).
    try:
        check = subprocess.run(
            [python, "-c", "from guard.server import app; print('routes:', len(app.routes))"],
            cwd=str(ROOT),
            timeout=60,
        )
    except Exception as exc:
        print(f"Guard import check failed: {exc}")
        return 1

    if check.returncode != 0:
        print("Guard import check failed. Fix the missing dependency above, then run setup again.")
        return 1

    print("Setup complete. Start the app with `python3 run.py` (or `python3 run.py toggle`).")
    return 0 if not missing else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Turn AnonGPT ON and OFF from one Python script.")
    parser.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=["start", "stop", "restart", "toggle", "status", "setup"],
        help="Action to perform (default: start)",
    )
    parser.add_argument("--web-port", type=int, default=3000, help="Port for Web PWA server (default: 3000)")
    parser.add_argument("--guard-port", type=int, default=8787, help="Port for Local Blur Guard server (default: 8787)")
    parser.add_argument("--pdf-redactor-port", type=int, default=DEFAULT_PDF_REDACTOR_PORT, help="Port for PdfRedactor server (default: 8000)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--no-guard", action="store_true", help="Start Web App without the local Python Guard")
    parser.add_argument("--no-pdf-redactor", action="store_true", help="Start Web App without PdfRedactor (PDF uploads will not be redacted)")
    parser.add_argument("--guard-python", default=None, help="Python interpreter for Guard (defaults to the current Python)")
    parser.add_argument("--pdf-redactor-python", default=None, help="Python interpreter for PdfRedactor (defaults to PdfRedactor/.venv)")
    parser.add_argument(
        "--sam3",
        choices=["auto", "on", "off"],
        default="auto",
        help="Deprecated: SAM 3 is detected from the installed model (default: auto)",
    )
    parser.add_argument("--daemon", "-d", action="store_true", help="Run in background so you can stop it later")
    parser.add_argument("--open", action="store_true", help="Open Web App in default browser")
    parser.add_argument("--no-install", action="store_true", help="With `setup`: verify dependencies without installing anything")
    parser.add_argument("--with-sam3", action="store_true", help="With `setup`: also report/install optional SAM 3 visual model guidance")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "stop":
        stop_app()
        return 0
    if args.command == "status":
        return check_status()
    if args.command == "toggle":
        return toggle_app(args)
    if args.command == "setup":
        return setup_guard(args)
    if args.command == "restart":
        stop_app()
        return start_app(
            web_port=args.web_port,
            guard_port=args.guard_port,
            host=args.host,
            with_guard=not args.no_guard,
            daemon=args.daemon,
            open_browser=args.open,
            guard_python=args.guard_python,
            sam3_mode=args.sam3,
            pdf_redactor_port=args.pdf_redactor_port,
            with_pdf_redactor=not args.no_pdf_redactor,
            pdf_redactor_python=args.pdf_redactor_python,
        )
    return start_app(
        web_port=args.web_port,
        guard_port=args.guard_port,
        host=args.host,
        with_guard=not args.no_guard,
        daemon=args.daemon,
        open_browser=args.open,
        guard_python=args.guard_python,
        sam3_mode=args.sam3,
        pdf_redactor_port=args.pdf_redactor_port,
        with_pdf_redactor=not args.no_pdf_redactor,
        pdf_redactor_python=args.pdf_redactor_python,
    )


if __name__ == "__main__":
    raise SystemExit(main())
