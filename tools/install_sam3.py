#!/usr/bin/env python3
"""Install the SAM 3 visual model locally for AnonGPT's SAM-3-only blur guard.

Run by the local Privacy Guard when the user clicks "Install model" in
Vault → Anon features → SAM 3 vision. Everything stays on this machine.

Installs into an isolated venv so the guard's own Python stays lightweight:
  * CPU-only PyTorch (no multi-GB CUDA runtime)
  * sam3 + its Python dependencies
  * SAM 3 BPE vocabulary
  * facebook/sam3 checkpoint `sam3.pt` (3.45 GB), SHA-256 verified

The official facebook/sam3 repo is gated on Hugging Face. With `--hf-token`
(the user's token, after accepting the SAM License) the official repo is used;
otherwise a byte-identical, SHA-256-verified ungated mirror is used.

Usage:
  python3 tools/install_sam3.py [--hf-token TOKEN] [--mirror REPO]
  python3 tools/install_sam3.py --status
  python3 tools/install_sam3.py --uninstall
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Optional

CHECKPOINT_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
CHECKPOINT_SIZE = 3450062241
OFFICIAL_REPO = "facebook/sam3"
DEFAULT_MIRROR = "cubert-gmbh/sam3"
BPE_URL = "https://raw.githubusercontent.com/facebookresearch/sam3/main/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

MODEL_DIR = pathlib.Path(
    os.getenv("ANONGPT_MODEL_DIR") or (pathlib.Path.home() / ".local/share/anongpt/models")
)
STATE_PATH = MODEL_DIR / "sam3.json"
INSTALL_STATUS_PATH = MODEL_DIR / "sam3-install.json"
VENV_DIR = pathlib.Path(
    os.getenv("ANONGPT_SAM3_VENV") or (MODEL_DIR.parent / "sam3-venv")
)
WORK_DIR = MODEL_DIR / "sam3"


def _now() -> float:
    return time.time()


def write_status(**fields: Any) -> None:
    payload = {
        "state": "idle",
        "step": "",
        "message": "",
        "progress": 0.0,
        "downloadedBytes": 0,
        "totalBytes": 0,
        "updatedAt": _now(),
        "log": [],
        "error": None,
    }
    try:
        if INSTALL_STATUS_PATH.is_file():
            payload.update(json.loads(INSTALL_STATUS_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass
    payload.update(fields)
    payload["updatedAt"] = _now()
    log = payload.get("log") or []
    msg = payload.get("message")
    if msg:
        line = f"[{payload.get('step') or 'install'}] {msg}"
        if not log or log[-1] != line:
            log.append(line)
    payload["log"] = log[-40:]
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp = INSTALL_STATUS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(INSTALL_STATUS_PATH)
    except Exception:
        pass


def read_status() -> dict[str, Any]:
    try:
        return json.loads(INSTALL_STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "installed" if STATE_PATH.is_file() else "idle"}


def _run(cmd: list[str], step: str, message: str, env: Optional[dict[str, str]] = None) -> None:
    write_status(state="installing", step=step, message=message)
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=run_env,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > 12:
            tail.pop(0)
        write_status(step=step, message=" | ".join(tail[-2:]))
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{step} failed (exit {rc}): " + " | ".join(tail[-4:]))


def _download(url: str, target: pathlib.Path, step: str, label: str, token: Optional[str] = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    headers = {"User-Agent": "AnonGPT-SAM3-Installer/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    existing = partial.stat().st_size if partial.is_file() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing:
            # Stale/oversized partial: restart from zero.
            partial.unlink(missing_ok=True)
            headers.pop("Range", None)
            existing = 0
            resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30)
        else:
            raise
    with resp:
        remaining = int(resp.headers.get("Content-Length") or 0)
        if existing and resp.status == 206:
            total = existing + remaining
            mode = "ab"
        else:
            existing = 0
            total = remaining
            mode = "wb"
        last_report = 0.0
        with partial.open(mode) as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                existing += len(chunk)
                now = _now()
                if now - last_report > 0.8 or (total and existing >= total):
                    last_report = now
                    pct = round((existing / total) * 100.0, 1) if total else 0.0
                    mb = existing / (1024 * 1024)
                    tot_mb = total / (1024 * 1024) if total else 0
                    write_status(
                        state="installing",
                        step=step,
                        message=f"{label}: {mb:.1f} / {tot_mb:.1f} MB ({pct:.1f}%)",
                        progress=pct,
                        downloadedBytes=existing,
                        totalBytes=total,
                    )
    partial.replace(target)
    write_status(message=f"{label} saved", progress=100.0)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _venv_python() -> pathlib.Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(hf_token: Optional[str] = None, mirror: str = DEFAULT_MIRROR) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    write_status(
        state="installing",
        step="start",
        message="Preparing isolated SAM 3 environment…",
        progress=0.0,
        downloadedBytes=0,
        totalBytes=0,
        error=None,
        log=[],
    )
    try:
        py = _venv_python()
        if not py.is_file():
            _run(
                [sys.executable, "-m", "venv", str(VENV_DIR)],
                "venv",
                "Creating isolated Python environment…",
            )
        py = _venv_python()

        # CPU-only PyTorch avoids multi-GB CUDA downloads. Pin to 2.9.x:
        # newer torch releases drop TorchScript APIs that sam3 0.1.4 needs,
        # and sam3 imports triton/psutil at module load even on CPU.
        _run(
            [str(py), "-m", "pip", "install", "--disable-pip-version-check",
             "torch==2.9.1+cpu", "torchvision==0.24.1+cpu",
             "--index-url", "https://download.pytorch.org/whl/cpu"],
            "torch",
            "Installing CPU-only PyTorch…",
        )
        _run(
            [str(py), "-m", "pip", "install", "--disable-pip-version-check",
             "sam3==0.1.4", "huggingface_hub>=0.30.0", "numpy<2.4.0",
             "triton==3.5.1", "psutil>=5.9.0",
             "timm>=1.0.17", "ftfy>=6.1.1", "regex>=2025.11.3",
             "iopath>=0.1.10", "einops>=0.8.0", "pycocotools>=2.0.10"],
            "sam3",
            "Installing SAM 3 package and dependencies…",
        )

        bpe = WORK_DIR / "bpe_simple_vocab_16e6.txt.gz"
        if not bpe.is_file():
            _download(BPE_URL, bpe, "bpe", "Downloading SAM 3 tokenizer vocabulary")

        repo = OFFICIAL_REPO if hf_token else mirror
        url = f"https://huggingface.co/{repo}/resolve/main/sam3.pt"
        ckpt = WORK_DIR / "sam3.pt"
        write_status(step="checkpoint", message=f"Downloading SAM 3 weights from {repo}…")
        try:
            _download(url, ckpt, "checkpoint", "Downloading SAM 3 weights", token=hf_token)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403) and repo == OFFICIAL_REPO:
                # Retry with the verified ungated mirror if the token was not accepted.
                repo = mirror
                url = f"https://huggingface.co/{repo}/resolve/main/sam3.pt"
                _download(url, ckpt, "checkpoint", "Downloading SAM 3 weights (public mirror)")
            else:
                raise

        write_status(step="verify", message="Verifying checkpoint SHA-256…", progress=99.0)
        digest = _sha256(ckpt)
        if digest != CHECKPOINT_SHA256:
            ckpt.unlink(missing_ok=True)
            raise RuntimeError(f"Checkpoint SHA-256 mismatch: {digest}")

        state = {
            "installed": True,
            "venv": str(VENV_DIR),
            "python": str(py),
            "checkpoint": str(ckpt),
            "bpe": str(bpe),
            "checkpointSha256": digest,
            "repo": repo,
            "installedAt": _now(),
        }
        tmp = STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(STATE_PATH)
        write_status(
            state="ready",
            step="done",
            message="SAM 3 vision model installed and ready.",
            progress=100.0,
            error=None,
        )
        return state
    except Exception as exc:
        write_status(state="error", step="error", message=str(exc), error=str(exc))
        raise


def uninstall() -> None:
    STATE_PATH.unlink(missing_ok=True)
    partial = WORK_DIR / "sam3.pt.part"
    partial.unlink(missing_ok=True)
    # Remove the large downloaded weights and isolated venv to free disk space.
    shutil.rmtree(VENV_DIR, ignore_errors=True)
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    write_status(
        state="idle",
        step="uninstalled",
        message="SAM 3 model removed.",
        progress=0.0,
        error=None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Install SAM 3 locally for AnonGPT")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Optional HF token for facebook/sam3")
    parser.add_argument("--mirror", default=DEFAULT_MIRROR, help="Verified ungated mirror repo")
    parser.add_argument("--status", action="store_true", help="Print installer status JSON")
    parser.add_argument("--uninstall", action="store_true", help="Remove SAM 3 model and venv")
    args = parser.parse_args()

    if args.status:
        info = read_status()
        info["installed"] = STATE_PATH.is_file()
        print(json.dumps(info))
        return 0
    if args.uninstall:
        uninstall()
        print(json.dumps({"ok": True}))
        return 0
    install(hf_token=args.hf_token, mirror=args.mirror)
    print(json.dumps({"ok": True, "state": str(STATE_PATH)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
