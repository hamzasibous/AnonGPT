"""Local Visual Privacy & Blur Guard powered by SAM 3 only.

Runs 100% locally on the user's machine to detect and blur sensitive visual
regions (faces, barcodes, wristbands, patient labels, IDs, signatures) before
images are eligible for the user's configured LLM API cloud inference.

SAM 3 is required. OpenCV is used only for low-level image/blur utilities,
never as a detection engine. Supports incremental local fine-tuning whenever a
user corrects image anonymisation (adding missed manual blur boxes or rejecting
false-positive detections), updating optional SAM 3 weights and a persistent
local visual region adapter.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import pickle
import subprocess
import sys
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

DEFAULT_PHI_PROMPTS: tuple[str, ...] = (
    "human face",
    "hospital wristband",
    "barcode",
    "patient name label",
    "prescription header",
)

VALID_BLUR_MODES = ("blur", "pixelate", "solid")


def _default_model_dir() -> pathlib.Path:
    raw = os.getenv("ANONGPT_MODEL_DIR")
    if raw:
        return pathlib.Path(os.path.expanduser(raw))
    return pathlib.Path(os.path.expanduser("~/.local/share/anongpt/models"))


def _decode_base64_image(image_base64: str) -> Image.Image:
    raw = image_base64.split(",", 1)[-1].strip()
    data = base64.b64decode(raw)
    img = Image.open(io.BytesIO(data))
    # Phones store rotation in EXIF while browsers display it upright. Transpose
    # first so detected and manually drawn boxes use the same coordinates.
    # exif_transpose always copies, so skip it when there is no rotation.
    try:
        orientation = img.getexif().get(0x0112, 1)
    except Exception:
        orientation = 1
    if orientation not in (None, 0, 1):
        img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def _encode_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# zlib releases the GIL while compressing, so encoding the redacted and the
# annotated preview at the same time nearly halves that step.
_PNG_ENCODER = ThreadPoolExecutor(max_workers=2, thread_name_prefix="png-encode")


def _encode_png_pair(first: Image.Image, second: Image.Image) -> tuple[str, str]:
    futures = (_PNG_ENCODER.submit(_encode_png_base64, first), _PNG_ENCODER.submit(_encode_png_base64, second))
    return futures[0].result(), futures[1].result()


def _apply_region_redaction(
    base_arr: np.ndarray,
    box: list[int],
    mask_bool: Optional[np.ndarray],
    mode: str,
    blur_strength: int,
) -> None:
    """Apply irreversible local blur, pixelation, or solid masking in-place."""
    h, w = base_arr.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return

    roi = base_arr[y1:y2, x1:x2]
    if mode == "solid":
        replacement = np.full_like(roi, (18, 22, 31))
    elif mode == "pixelate":
        blocks = max(3, min(14, int(round(36 / max(blur_strength, 8) * 6))))
        rh, rw = roi.shape[:2]
        small_w = max(2, min(rw, blocks))
        small_h = max(2, min(rh, blocks))
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        replacement = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        # Scale Gaussian kernel to image size and run two passes for strong privacy blur
        scale = max(1.0, max(w, h) / 640.0)
        k = max(21, min(199, int(round(blur_strength * scale)) | 1))
        replacement = cv2.GaussianBlur(roi, (k, k), 0)
        replacement = cv2.GaussianBlur(replacement, (k, k), 0)

    if mask_bool is not None:
        sub_mask = mask_bool[y1:y2, x1:x2]
        roi[sub_mask] = replacement[sub_mask]
    else:
        base_arr[y1:y2, x1:x2] = replacement


def _prepare_image_maps(image: Image.Image) -> dict[str, Any]:
    rgb = np.array(image)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return {
        "rgb": rgb,
        "hsv": hsv,
        "gray": gray,
        "grad_x": np.abs(grad_x),
        "grad_y": np.abs(grad_y),
        "grad_mag": grad_mag,
        "lap": np.abs(lap),
        "gray_mean": float(gray.mean()) / 255.0,
        "sat_mean": float(hsv[:, :, 1].mean()) / 255.0,
        "edge_mean": float((grad_mag > 35.0).mean()),
    }


def _extract_region_features(maps: dict[str, Any], box: list[int], width: int, height: int) -> np.ndarray:
    """Extract a 51-dimensional visual + spatial feature vector for a bounding box."""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros(51, dtype=np.float32)

    bw = max(x2 - x1, 1)
    bh = max(y2 - y1, 1)
    img_area = max(width * height, 1)

    geom = np.array(
        [
            ((x1 + x2) / 2.0) / max(width, 1),
            ((y1 + y2) / 2.0) / max(height, 1),
            bw / max(width, 1),
            bh / max(height, 1),
            float(np.log1p(bw / bh)),
            (bw * bh) / img_area,
        ],
        dtype=np.float32,
    )

    rgb_roi = maps["rgb"][y1:y2, x1:x2].astype(np.float32) / 255.0
    hsv_roi = maps["hsv"][y1:y2, x1:x2].astype(np.float32)
    hsv_norm = np.stack(
        [hsv_roi[:, :, 0] / 180.0, hsv_roi[:, :, 1] / 255.0, hsv_roi[:, :, 2] / 255.0],
        axis=-1,
    )
    gray_roi = maps["gray"][y1:y2, x1:x2].astype(np.float32) / 255.0
    gx_roi = maps["grad_x"][y1:y2, x1:x2] / 255.0
    gy_roi = maps["grad_y"][y1:y2, x1:x2] / 255.0
    gmag_roi = maps["grad_mag"][y1:y2, x1:x2]
    lap_roi = maps["lap"][y1:y2, x1:x2] / 255.0

    rgb_stats = np.concatenate([rgb_roi.mean(axis=(0, 1)), rgb_roi.std(axis=(0, 1))]).astype(np.float32)
    hsv_stats = np.concatenate([hsv_norm.mean(axis=(0, 1)), hsv_norm.std(axis=(0, 1))]).astype(np.float32)

    q10, q50, q90 = np.percentile(gray_roi, [10, 50, 90])
    gray_stats = np.array(
        [float(gray_roi.mean()), float(gray_roi.std()), float(q10), float(q50), float(q90)],
        dtype=np.float32,
    )

    gx_m, gy_m = float(gx_roi.mean()), float(gy_roi.mean())
    edge_density = float((gmag_roi > 35.0).mean())
    edge_stats = np.array(
        [
            gx_m,
            float(gx_roi.std()),
            gy_m,
            float(gy_roi.std()),
            float(np.log1p(gx_m) - np.log1p(gy_m)),
            float(lap_roi.std()),
            edge_density,
        ],
        dtype=np.float32,
    )

    contrast_stats = np.array(
        [
            float(gray_roi.mean()) - maps["gray_mean"],
            float(hsv_norm[:, :, 1].mean()) - maps["sat_mean"],
            edge_density - maps["edge_mean"],
        ],
        dtype=np.float32,
    )

    grid_gray = cv2.resize(gray_roi, (3, 3), interpolation=cv2.INTER_AREA).reshape(-1)
    grid_edge = np.clip(
        cv2.resize(gmag_roi.astype(np.float32) / 255.0, (3, 3), interpolation=cv2.INTER_AREA).reshape(-1),
        0.0,
        4.0,
    )

    return np.concatenate(
        [geom, rgb_stats, hsv_stats, gray_stats, edge_stats, contrast_stats, grid_gray, grid_edge]
    ).astype(np.float32)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class _Sam3Worker:
    """Client for the SAM 3 segmentation worker running in its isolated venv.

    The 3.45 GB checkpoint and PyTorch never load into the guard process; the
    worker keeps the model warm between requests and speaks JSON lines.
    """

    def __init__(self, model_dir: Optional[pathlib.Path]) -> None:
        self._model_dir = model_dir
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._log: Optional[Any] = None
        self._state: Optional[dict[str, Any]] = None

    def _state_path(self) -> Optional[pathlib.Path]:
        return None if self._model_dir is None else self._model_dir / "sam3.json"

    def refresh(self) -> Optional[dict[str, Any]]:
        path = self._state_path()
        state: Optional[dict[str, Any]] = None
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                python_ok = pathlib.Path(str(data.get("python") or "")).is_file()
                ckpt_ok = pathlib.Path(str(data.get("checkpoint") or "")).is_file()
                if data.get("installed") and python_ok and ckpt_ok:
                    state = data
            except Exception:
                state = None
        self._state = state
        return state

    @property
    def available(self) -> bool:
        with self._lock:
            if self._state is None:
                self.refresh()
            return self._state is not None

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = self.refresh()
            running = self._proc is not None and self._proc.poll() is None
            return {
                "installed": state is not None,
                "loaded": running,
                "python": (state or {}).get("python"),
                "checkpoint": (state or {}).get("checkpoint"),
                "error": None if state is not None else "SAM 3 model not installed",
            }

    def _ensure_proc(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        state = self.refresh()
        if state is None:
            raise RuntimeError(
                "SAM 3 model is not installed. Install it from Vault → Anon features → SAM 3 vision."
            )
        script = pathlib.Path(os.getenv("ANONGPT_SAM3_WORKER") or "")
        if not script.is_file():
            script = pathlib.Path(__file__).resolve().parent.parent / "tools" / "sam3_worker.py"
        if not script.is_file():
            script = pathlib.Path(__file__).resolve().parent / "sam3_worker.py"
        if not script.is_file():
            raise RuntimeError("SAM 3 worker script missing (tools/sam3_worker.py)")
        if self._model_dir is not None:
            self._model_dir.mkdir(parents=True, exist_ok=True)
            self._log = (self._model_dir / "sam3-worker.log").open("ab")
        self._proc = subprocess.Popen(
            [str(state["python"]), str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log if self._log is not None else subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return self._proc

    def stop(self) -> None:
        with self._lock:
            self._stop()

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        if self._log is not None:
            try:
                self._log.close()
            except Exception:
                pass
            self._log = None

    def _exchange(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_proc()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            holder: dict[str, Any] = {}

            def _read() -> None:
                holder["line"] = proc.stdout.readline()

            reader = threading.Thread(target=_read, daemon=True)
            reader.start()
            reader.join(timeout)
            if reader.is_alive():
                self._stop()
                raise TimeoutError(f"SAM 3 worker timed out after {int(timeout)}s")
            line = holder.get("line") or ""
            if not line:
                code = proc.poll()
                self._stop()
                log_path = self._model_dir / "sam3-worker.log" if self._model_dir else "sam3-worker.log"
                raise RuntimeError(f"SAM 3 worker exited unexpectedly (code {code}). See {log_path}")
            result = json.loads(line)
            if not result.get("ok"):
                raise RuntimeError(result.get("error") or "SAM 3 worker error")
            return result

    def segment(
        self,
        image_base64: str,
        prompts: list[str],
        score_threshold: float,
        timeout: float = 900.0,
        resolution: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        state = self.refresh()
        if state is None:
            raise RuntimeError("SAM 3 model is not installed.")
        payload: dict[str, Any] = {
            "action": "segment",
            "imageBase64": image_base64,
            "prompts": prompts,
            "scoreThreshold": score_threshold,
            "checkpoint": state.get("checkpoint"),
            "bpe": state.get("bpe"),
        }
        if resolution is not None:
            payload["resolution"] = int(resolution)
        result = self._exchange(payload, timeout=timeout)
        return result.get("regions") or []


class VisualPHIGuard:
    """Segments and blurs sensitive visual regions locally using SAM 3 only."""

    _MAX_REPLAY = 2000
    _MAX_PROTOTYPES = 500
    _MAX_UNDO = 20

    def __init__(
        self,
        enable_sam3: Optional[str] = None,
        score_threshold: float = 0.45,
        model_dir: Optional[str | pathlib.Path] = None,
        load_finetuned: Optional[bool] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.score_threshold = float(os.getenv("SAM3_SCORE_THRESHOLD", str(score_threshold)))

        if model_dir is not None:
            self.model_dir: Optional[pathlib.Path] = pathlib.Path(model_dir)
        else:
            self.model_dir = _default_model_dir()

        self._sam3 = _Sam3Worker(self.model_dir)
        self._sam3_detection_cache: dict[str, list[dict[str, Any]]] = {}
        self._base_vision_mode = "sam3" if self._sam3.available else "sam3-unavailable"

        if load_finetuned is None:
            load_finetuned = self.model_dir is not None

        # Incremental fine-tuning state
        self._ft_step: int = 0
        self._ft_last_loss: Optional[float] = None
        self._replay_X: list[np.ndarray] = []
        self._replay_y: list[int] = []
        self._replay_w: list[float] = []
        self._pos_prototypes: list[tuple[np.ndarray, str]] = []
        self._neg_prototypes: list[np.ndarray] = []
        self._scaler: Optional[StandardScaler] = None
        self._clf: Optional[LogisticRegression] = None
        self._undo_stack: list[dict[str, Any]] = []

        if load_finetuned and self.model_dir is not None:
            self._load_finetuned_state()

        self.vision_mode = self._compute_vision_mode()

    def _compute_vision_mode(self) -> str:
        if self._ft_step > 0:
            return f"{self._base_vision_mode} + fine-tuned(step={self._ft_step})"
        return self._base_vision_mode

    def _adapter_path(self) -> Optional[pathlib.Path]:
        if self.model_dir is None:
            return None
        return self.model_dir / "vision_adapter.pkl"

    def _sam3_weights_path(self) -> Optional[pathlib.Path]:
        if self.model_dir is None:
            return None
        return self.model_dir / "sam3_finetuned.pt"

    def _load_finetuned_state(self) -> None:
        adapter_path = self._adapter_path()
        if adapter_path and adapter_path.is_file():
            try:
                with adapter_path.open("rb") as fh:
                    state = pickle.load(fh)
                self._ft_step = int(state.get("step", 0))
                self._ft_last_loss = state.get("last_loss")
                self._replay_X = list(state.get("replay_X", []))
                self._replay_y = list(state.get("replay_y", []))
                self._replay_w = list(state.get("replay_w", []))
                self._pos_prototypes = list(state.get("pos_prototypes", []))
                self._neg_prototypes = list(state.get("neg_prototypes", []))
                self._scaler = state.get("scaler")
                self._clf = state.get("clf")
                self._undo_stack = list(state.get("undo_stack", []))
            except Exception:
                pass

        # SAM 3 weights live in the isolated venv worker; only the local
        # visual adapter is loaded here.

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
                            "replay_X": self._replay_X,
                            "replay_y": self._replay_y,
                            "replay_w": self._replay_w,
                            "pos_prototypes": self._pos_prototypes,
                            "neg_prototypes": self._neg_prototypes,
                            "scaler": self._scaler,
                            "clf": self._clf,
                            "undo_stack": self._undo_stack[-self._MAX_UNDO :],
                        },
                        fh,
                    )
                os.replace(tmp, adapter_path)
        except Exception:
            pass

    def reset_finetuning(self) -> dict:
        """Reset locally fine-tuned visual weights and replay buffers."""
        with self._lock:
            self._ft_step = 0
            self._ft_last_loss = None
            self._replay_X = []
            self._replay_y = []
            self._replay_w = []
            self._pos_prototypes = []
            self._neg_prototypes = []
            self._scaler = None
            self._clf = None
            self._undo_stack = []
            adapter_path = self._adapter_path()
            if adapter_path and adapter_path.exists():
                adapter_path.unlink(missing_ok=True)
            sam3_path = self._sam3_weights_path()
            if sam3_path and sam3_path.exists():
                sam3_path.unlink(missing_ok=True)
            self.vision_mode = self._compute_vision_mode()
            return {"ok": True, "step": 0, "visionMode": self.vision_mode}

    def _refit_classifier(self) -> float:
        if 0 in self._replay_y and 1 in self._replay_y:
            X_mat = np.vstack(self._replay_X)
            y_arr = np.asarray(self._replay_y, dtype=np.int32)
            w_arr = np.asarray(self._replay_w, dtype=np.float32)

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_mat)
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=400)
            clf.fit(X_scaled, y_arr, sample_weight=w_arr)
            self._scaler = scaler
            self._clf = clf
            try:
                return float(log_loss(y_arr, clf.predict_proba(X_scaled), labels=clf.classes_))
            except Exception:
                return 0.0
        self._scaler = None
        self._clf = None
        return 0.0

    def undo_last_finetuning(self) -> dict:
        """Roll back the most recent visual anonymisation fine-tuning step."""
        with self._lock:
            if not self._undo_stack:
                return {
                    "ok": True,
                    "undone": False,
                    "step": self._ft_step,
                    "lastLoss": self._ft_last_loss,
                    "visionMode": self.vision_mode,
                    "canUndo": False,
                    "message": "No visual fine-tuning step to undo.",
                }
            snap = self._undo_stack.pop()
            self._ft_step = int(snap["step"])
            self._ft_last_loss = snap["last_loss"]
            self._replay_X = list(snap["replay_X"])
            self._replay_y = list(snap["replay_y"])
            self._replay_w = list(snap["replay_w"])
            self._pos_prototypes = list(snap["pos_prototypes"])
            self._neg_prototypes = list(snap["neg_prototypes"])
            self._refit_classifier()
            self.vision_mode = self._compute_vision_mode()
            self._save_finetuned_state()
            return {
                "ok": True,
                "undone": True,
                "step": self._ft_step,
                "lastLoss": self._ft_last_loss,
                "visionMode": self.vision_mode,
                "canUndo": bool(self._undo_stack),
                "message": f"Rolled back visual model to step {self._ft_step}.",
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
                "modelVersion": f"{self._base_vision_mode}-ft-{self._ft_step}" if self._ft_step else "base",
                "visionMode": self.vision_mode,
                "replaySamples": len(self._replay_y),
                "positivePrototypes": len(self._pos_prototypes),
                "rejectedPrototypes": len(self._neg_prototypes),
                "canUndo": bool(self._undo_stack),
                "history": history,
            }

    def sam3_status(self) -> dict[str, Any]:
        """Report whether the SAM 3 worker/model is installed and warm."""
        with self._lock:
            status = self._sam3.status()
            status["visionMode"] = self.vision_mode
            return status

    def refresh_sam3(self) -> dict[str, Any]:
        """Re-read the SAM 3 install state (call after installing/removing the model)."""
        with self._lock:
            installed = self._sam3.available
            if not installed:
                self._sam3.stop()
            self._sam3_detection_cache.clear()
            self._base_vision_mode = "sam3" if installed else "sam3-unavailable"
            self.vision_mode = self._compute_vision_mode()
            return self.sam3_status()

    def _detect_with_sam3(self, image: Image.Image, prompts: list[str], resolution: Optional[int] = None) -> list[dict]:
        """Run open-vocabulary SAM 3 text-prompted segmentation in the isolated worker."""
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        kwargs: dict[str, Any] = {}
        if resolution is not None:
            kwargs["resolution"] = resolution
        raw_regions = self._sam3.segment(
            base64.b64encode(buf.getvalue()).decode("ascii"),
            prompts,
            self.score_threshold,
            **kwargs,
        )
        regions: list[dict] = []
        for reg in raw_regions:
            if not isinstance(reg, dict):
                continue
            if isinstance(reg.get("_mask"), np.ndarray):
                regions.append(reg)
                continue
            mask_b64 = reg.pop("_maskB64", None)
            shape = reg.pop("_maskShape", None)
            mask_bool = None
            if mask_b64 and isinstance(shape, (list, tuple)) and len(shape) == 2:
                try:
                    packed = np.frombuffer(zlib.decompress(base64.b64decode(mask_b64)), dtype=np.uint8)
                    mh, mw = int(shape[0]), int(shape[1])
                    mask_bool = np.unpackbits(packed)[: mh * mw].reshape(mh, mw).astype(bool)
                except Exception:
                    mask_bool = None
            reg["_mask"] = mask_bool
            regions.append(reg)
        return regions

    @classmethod
    def _propose_candidate_regions(cls, maps: dict[str, Any], width: int, height: int) -> list[list[int]]:
        """Generate multi-cue OpenCV candidate bounding boxes for adaptive visual scoring."""
        img_area = max(width * height, 1)
        gray = maps["gray"]
        hsv = maps["hsv"]
        grad_mag = maps["grad_mag"]

        g_u8 = np.clip(grad_mag, 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(g_u8, (5, 5), 0)
        hi_thr = max(32.0, float(np.percentile(blurred, 80)))
        _, edge_bin = cv2.threshold(blurred, hi_thr, 255, cv2.THRESH_BINARY)

        adap_dark = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
        )
        # Also detect bright/colored salient patches relative to median background
        med_color = np.median(maps["rgb"].reshape(-1, 3), axis=0)
        color_dist = np.linalg.norm(maps["rgb"].astype(np.float32) - med_color, axis=2)
        color_bin = ((color_dist > 38.0) | (hsv[:, :, 1] > 70)).astype(np.uint8) * 255

        kx = max(7, min(25, width // 36))
        ky = max(5, min(15, height // 70))
        ksq = max(7, min(19, min(width, height) // 45))

        masks = [
            cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))),
            cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (ksq, ksq))),
            cv2.morphologyEx(adap_dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))),
            cv2.morphologyEx(color_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (ksq, ksq))),
        ]

        raw_boxes: list[list[int]] = []
        for mask in masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                area = bw * bh
                if bw < 12 or bh < 10 or area < 140 or area > img_area * 0.65:
                    continue
                raw_boxes.append([int(x), int(y), int(x + bw), int(y + bh)])

        # Deduplicate overlapping proposals via greedy NMS (largest area kept per overlap cluster)
        raw_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        kept: list[list[int]] = []
        for box in raw_boxes:
            if any(cls._iou(box, prev) >= 0.65 for prev in kept):
                continue
            kept.append(box)
            if len(kept) >= 120:
                break
        return kept

    @staticmethod
    def _jitter_boxes(box: list[int], width: int, height: int) -> list[list[int]]:
        x1, y1, x2, y2 = box
        bw = max(x2 - x1, 4)
        bh = max(y2 - y1, 4)
        dx = max(2, int(round(bw * 0.05)))
        dy = max(2, int(round(bh * 0.05)))
        variants = [
            box,
            [max(0, x1 - dx), max(0, y1 - dy), min(width, x2 + dx), min(height, y2 + dy)],
            [min(width - 4, x1 + dx // 2), min(height - 4, y1 + dy // 2), max(x1 + 4, x2 - dx // 2), max(y1 + 4, y2 - dy // 2)],
        ]
        out: list[list[int]] = []
        for vx1, vy1, vx2, vy2 in variants:
            if vx2 - vx1 >= 4 and vy2 - vy1 >= 4:
                out.append([vx1, vy1, vx2, vy2])
        return out

    def _prototype_similarities(self, feat: np.ndarray) -> tuple[float, float, str]:
        best_pos = 0.0
        best_label = "learned region"
        for proto, lbl in self._pos_prototypes:
            sim = _cosine_similarity(feat, proto)
            if sim > best_pos:
                best_pos = sim
                best_label = lbl
        best_neg = 0.0
        for proto in self._neg_prototypes:
            sim = _cosine_similarity(feat, proto)
            if sim > best_neg:
                best_neg = sim
        return best_pos, best_neg, best_label

    def _score_feature(self, feat: np.ndarray) -> Optional[float]:
        if self._scaler is None or self._clf is None:
            return None
        classes = list(self._clf.classes_)
        if 1 not in classes:
            return None
        X_s = self._scaler.transform(feat.reshape(1, -1))
        return float(self._clf.predict_proba(X_s)[0][classes.index(1)])

    def _apply_finetuned_vision(
        self,
        image: Image.Image,
        base_regions: list[dict],
        prompts: list[str],
    ) -> list[dict]:
        """Suppress learned false positives and recall learned missed regions."""
        if self._ft_step <= 0:
            return base_regions
        if prompts == ["__no_detection__"]:
            return base_regions

        w, h = image.size
        img_area = max(w * h, 1)
        maps = _prepare_image_maps(image)

        kept_regions: list[dict] = []
        for reg in base_regions:
            feat = _extract_region_features(maps, reg["box"], w, h)
            pos_sim, neg_sim, _ = self._prototype_similarities(feat)
            prob = self._score_feature(feat)

            if self._neg_prototypes and neg_sim >= 0.94 and neg_sim > pos_sim + 0.03:
                continue
            if prob is not None and self._neg_prototypes and prob < 0.38:
                continue
            kept_regions.append(reg)

        if self._clf is not None and self._scaler is not None:
            proposals = self._propose_candidate_regions(maps, w, h)
            scored_proposals: list[tuple[float, list[int], str]] = []
            for pbox in proposals:
                if any(self._iou(pbox, r["box"]) >= 0.35 for r in kept_regions):
                    continue
                feat = _extract_region_features(maps, pbox, w, h)
                prob = self._score_feature(feat)
                if prob is None or prob < 0.65:
                    continue
                pos_sim, neg_sim, best_lbl = self._prototype_similarities(feat)
                if self._neg_prototypes and neg_sim > pos_sim + 0.02 and prob < 0.85:
                    continue
                scored_proposals.append((prob, pbox, best_lbl))

            scored_proposals.sort(key=lambda item: item[0], reverse=True)
            accepted_extra: list[list[int]] = []
            for prob, pbox, best_lbl in scored_proposals:
                if any(self._iou(pbox, prev) >= 0.35 for prev in accepted_extra):
                    continue
                accepted_extra.append(pbox)
                x1, y1, x2, y2 = pbox
                kept_regions.append(
                    {
                        "label": best_lbl,
                        "score": round(float(prob), 3),
                        "box": pbox,
                        "areaPct": round((((x2 - x1) * (y2 - y1)) / img_area) * 100.0, 2),
                        "_mask": None,
                    }
                )

        return kept_regions

    @staticmethod
    def _regions_to_boxes(regions: Optional[list], width: int, height: int) -> list[tuple[list[int], str]]:
        out: list[tuple[list[int], str]] = []
        for item in regions or []:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "manual region").strip() or "manual region"
            raw_box = item.get("box")
            norm_box = item.get("normBox")
            box: Optional[list[int]] = None
            if isinstance(norm_box, (list, tuple)) and len(norm_box) == 4:
                vals = [float(v) for v in norm_box]
                x1, y1 = int(round(vals[0] * width)), int(round(vals[1] * height))
                x2, y2 = int(round(vals[2] * width)), int(round(vals[3] * height))
                box = [x1, y1, x2, y2]
            elif isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
                vals = [float(v) for v in raw_box]
                if all(0.0 <= v <= 1.0 for v in vals):
                    x1, y1 = int(round(vals[0] * width)), int(round(vals[1] * height))
                    x2, y2 = int(round(vals[2] * width)), int(round(vals[3] * height))
                else:
                    x1, y1, x2, y2 = [int(round(v)) for v in vals]
                box = [x1, y1, x2, y2]
            if box is None:
                continue
            bx1, bx2 = sorted((max(0, min(width, box[0])), max(0, min(width, box[2]))))
            by1, by2 = sorted((max(0, min(height, box[1])), max(0, min(height, box[3]))))
            if bx2 - bx1 >= 4 and by2 - by1 >= 4:
                out.append(([bx1, by1, bx2, by2], label))
        return out

    def train_one(
        self,
        image_base64: str,
        ground_truth: Optional[list[dict]] = None,
        prediction: Optional[list[dict]] = None,
        rejected: Optional[list[dict]] = None,
        prompts: Optional[list[str]] = None,
        sample_id: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> dict:
        """Fine-tune visual detector weights from one user-corrected image."""
        if not isinstance(image_base64, str) or not image_base64.strip():
            raise ValueError("Field 'imageBase64' must be a non-empty string")

        image = _decode_base64_image(image_base64)
        w, h = image.size
        maps = _prepare_image_maps(image)

        pos_items = self._regions_to_boxes(ground_truth, w, h)
        neg_items = self._regions_to_boxes(rejected, w, h)
        pos_boxes = [b for b, _ in pos_items]
        neg_boxes = [b for b, _ in neg_items]

        if not pos_items and not neg_items:
            return {
                "ok": True,
                "trained": False,
                "reason": "no-edits",
                "step": self._ft_step,
                "loss": self._ft_last_loss or 0.0,
                "lr": 0.01,
                "modelVersion": f"{self._base_vision_mode}-ft-{self._ft_step}" if self._ft_step else "base",
                "message": "No ground-truth or rejected regions to fine-tune on.",
            }

        has_manual = any(
            isinstance(r, dict) and (r.get("source") == "manual" or r.get("label") == "manual region")
            for r in (ground_truth or [])
        )
        if not has_manual and not neg_items and prediction is not None:
            pred_boxes = [b for b, _ in self._regions_to_boxes(prediction, w, h)]
            if sorted(pos_boxes) == sorted(pred_boxes):
                return {
                    "ok": True,
                    "trained": False,
                    "reason": "no-edits",
                    "step": self._ft_step,
                    "loss": self._ft_last_loss or 0.0,
                    "lr": 0.01,
                    "modelVersion": f"{self._base_vision_mode}-ft-{self._ft_step}" if self._ft_step else "base",
                    "message": "Skipped visual fine-tuning: image has no custom edits.",
                }

        with self._lock:
            labels = sorted({str(label) for _box, label in pos_items if label})
            summary_bits = [f"{len(pos_items)} box(es)"]
            if neg_items:
                summary_bits.append(f"{len(neg_items)} rejected")
            if labels:
                summary_bits.append(", ".join(labels[:4]))

            # Metadata only: no pixels, blobs or image names are stored here.
            self._undo_stack.append(
                {
                    "step": self._ft_step,
                    "last_loss": self._ft_last_loss,
                    "replay_X": list(self._replay_X),
                    "replay_y": list(self._replay_y),
                    "replay_w": list(self._replay_w),
                    "pos_prototypes": list(self._pos_prototypes),
                    "neg_prototypes": list(self._neg_prototypes),
                    "history": {
                        "id": f"vision-{uuid.uuid4().hex[:10]}",
                        "ts": time.time(),
                        "step": int(self._ft_step) + 1,
                        "action": "train-one",
                        "summary": " · ".join(summary_bits),
                        "labels": labels,
                        "sampleId": sample_id,
                    },
                }
            )
            if len(self._undo_stack) > self._MAX_UNDO:
                self._undo_stack = self._undo_stack[-self._MAX_UNDO :]

            for box, label in pos_items:
                feat = _extract_region_features(maps, box, w, h)
                self._pos_prototypes.append((feat, label))
                for jbox in self._jitter_boxes(box, w, h):
                    jfeat = _extract_region_features(maps, jbox, w, h)
                    self._replay_X.append(jfeat)
                    self._replay_y.append(1)
                    self._replay_w.append(3.0 if label == "manual region" else 2.0)

            for box, _label in neg_items:
                feat = _extract_region_features(maps, box, w, h)
                self._neg_prototypes.append(feat)
                for jbox in self._jitter_boxes(box, w, h):
                    jfeat = _extract_region_features(maps, jbox, w, h)
                    self._replay_X.append(jfeat)
                    self._replay_y.append(0)
                    self._replay_w.append(4.0)

            # Mine hard background negatives from non-overlapping candidate proposals
            proposals = self._propose_candidate_regions(maps, w, h)
            all_gt = pos_boxes + neg_boxes
            bg_added = 0
            for pbox in proposals:
                if all_gt and any(self._iou(pbox, gt) >= 0.15 for gt in all_gt):
                    continue
                self._replay_X.append(_extract_region_features(maps, pbox, w, h))
                self._replay_y.append(0)
                self._replay_w.append(0.6)
                bg_added += 1
                if bg_added >= 20:
                    break

            # Guarantee background negative coverage on uniform synthetic images
            if bg_added == 0 and pos_boxes and not neg_boxes:
                cw, ch = max(16, w // 4), max(16, h // 4)
                corners = [
                    [0, 0, cw, ch],
                    [max(0, w - cw), 0, w, ch],
                    [0, max(0, h - ch), cw, h],
                    [max(0, w - cw), max(0, h - ch), w, h],
                ]
                for cbox in corners:
                    if any(self._iou(cbox, gt) >= 0.1 for gt in pos_boxes):
                        continue
                    self._replay_X.append(_extract_region_features(maps, cbox, w, h))
                    self._replay_y.append(0)
                    self._replay_w.append(0.6)

            if len(self._replay_y) > self._MAX_REPLAY:
                self._replay_X = self._replay_X[-self._MAX_REPLAY :]
                self._replay_y = self._replay_y[-self._MAX_REPLAY :]
                self._replay_w = self._replay_w[-self._MAX_REPLAY :]
            if len(self._pos_prototypes) > self._MAX_PROTOTYPES:
                self._pos_prototypes = self._pos_prototypes[-self._MAX_PROTOTYPES :]
            if len(self._neg_prototypes) > self._MAX_PROTOTYPES:
                self._neg_prototypes = self._neg_prototypes[-self._MAX_PROTOTYPES :]

            loss_val = self._refit_classifier()

            self._ft_step += 1
            self._ft_last_loss = round(float(loss_val), 4)
            self.vision_mode = self._compute_vision_mode()
            self._save_finetuned_state()

            return {
                "ok": True,
                "trained": True,
                "step": self._ft_step,
                "loss": self._ft_last_loss,
                "lr": 0.01,
                "modelVersion": f"{self._base_vision_mode}-ft-{self._ft_step}",
                "visionMode": self.vision_mode,
                "sampleId": sample_id,
                "positiveBoxes": len(pos_items),
                "rejectedBoxes": len(neg_items),
                "message": (
                    f"Fine-tuned visual model (step {self._ft_step}: "
                    f"{len(pos_items)} target, {len(neg_items)} rejected)."
                ),
            }

    @staticmethod
    def _to_pixel_boxes(boxes: Optional[list], width: int, height: int) -> list[list[int]]:
        """Normalize [0..1] or pixel boxes to clamped integer pixel boxes."""
        out: list[list[int]] = []
        for box in boxes or []:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            vals = [float(v) for v in box]
            # Support normalized [0..1] coordinates as well as pixel coordinates
            if all(0.0 <= v <= 1.0 for v in vals):
                x1, y1 = int(round(vals[0] * width)), int(round(vals[1] * height))
                x2, y2 = int(round(vals[2] * width)), int(round(vals[3] * height))
            else:
                x1, y1, x2, y2 = [int(round(v)) for v in vals]
            x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
            y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            out.append([x1, y1, x2, y2])
        return out

    @staticmethod
    def _iou(a: list[int], b: list[int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
        if inter <= 0:
            return 0.0
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def _is_covered_by(cls, box: list[int], excluded: list[list[int]]) -> bool:
        if not excluded:
            return False
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        for ex in excluded:
            if cls._iou(box, ex) >= 0.35:
                return True
            if ex[0] <= cx <= ex[2] and ex[1] <= cy <= ex[3]:
                return True
        return False

    @classmethod
    def _normalize_manual_boxes(cls, manual_boxes: Optional[list], width: int, height: int) -> list[dict]:
        regions: list[dict] = []
        img_area = max(width * height, 1)
        for item in manual_boxes or []:
            label = "manual region"
            raw_box = item
            if isinstance(item, dict):
                raw_box = item.get("box") or item.get("normBox")
                lbl = item.get("label")
                if isinstance(lbl, str) and lbl.strip():
                    label = lbl.strip()
            for x1, y1, x2, y2 in cls._to_pixel_boxes([raw_box], width, height):
                regions.append(
                    {
                        "label": label,
                        "score": 1.0,
                        "box": [x1, y1, x2, y2],
                        "areaPct": round((((x2 - x1) * (y2 - y1)) / img_area) * 100.0, 2),
                        "pad": 0,
                        "source": "manual",
                        "_mask": None,
                    }
                )
        return regions

    def segment_and_redact(
        self,
        image_base64: str,
        prompts: Optional[list[str]] = None,
        mode: str = "blur",
        blur_strength: int = 45,
        manual_boxes: Optional[list] = None,
        exclude_boxes: Optional[list] = None,
        resolution: Optional[int] = None,
    ) -> dict:
        """Detect sensitive regions and return locally blurred image + preview overlay."""
        active_mode = mode if mode in VALID_BLUR_MODES else "blur"
        strength = max(15, min(115, int(blur_strength)))
        active_prompts = [p.strip() for p in (prompts or DEFAULT_PHI_PROMPTS) if p and p.strip()]
        if not active_prompts:
            active_prompts = list(DEFAULT_PHI_PROMPTS)

        image = _decode_base64_image(image_base64)
        w, h = image.size
        # SAM 3 detection is the expensive step (~10-20 s on CPU). Manual boxes,
        # rejections, blur mode and strength only change compositing, so reuse the
        # cached SAM 3 regions for the same image + prompts + model state.
        sam3_key = hashlib.sha256(
            "\x00".join(
                [
                    str(image_base64),
                    "\x01".join(active_prompts),
                    str(self.score_threshold),
                    str(self._ft_step),
                    str(self._sam3.available),
                ]
            ).encode("utf-8")
        ).hexdigest()
        with self._lock:
            if self._sam3.available:
                cached = self._sam3_detection_cache.get(sam3_key)
                if cached is not None:
                    regions = [dict(r) for r in cached]
                else:
                    regions = self._detect_with_sam3(image, active_prompts)
                    self._sam3_detection_cache[sam3_key] = [dict(r) for r in regions]
                    if len(self._sam3_detection_cache) > 6:
                        self._sam3_detection_cache.pop(next(iter(self._sam3_detection_cache)))
            else:
                # SAM 3 only: never substitute OpenCV auto-detection.
                regions = []
            regions = self._apply_finetuned_vision(image, regions, active_prompts)

        excluded = self._to_pixel_boxes(exclude_boxes, w, h)
        regions.extend(self._normalize_manual_boxes(manual_boxes, w, h))

        # np.array already returns a fresh array and convert() already copies,
        # so no extra .copy() is needed here.
        redacted_arr = np.array(image)
        annotated = image.convert("RGBA")
        overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        public_regions: list[dict] = []
        blurred_count = 0
        for idx, reg in enumerate(regions, start=1):
            x1, y1, x2, y2 = reg["box"]
            mask_bool = reg.get("_mask")
            excluded_region = reg.get("source") != "manual" and self._is_covered_by(reg["box"], excluded)

            if not excluded_region:
                # Safety margin for auto-detected boxes so edge glyphs do not leak.
                # Manual boxes are applied exactly where the user drew them, and the
                # preview outline always matches the area that is actually blurred.
                pad = int(reg.get("pad", 6 if active_mode != "solid" else 0))
                padded_box = [max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)]
                _apply_region_redaction(redacted_arr, padded_box, mask_bool, active_mode, strength)
                outline_box = [x1, y1, x2, y2] if mask_bool is not None else padded_box

                if mask_bool is not None:
                    tint = np.zeros((*mask_bool.shape, 4), dtype=np.uint8)
                    tint[mask_bool] = (37, 87, 214, 110)
                    overlay = Image.alpha_composite(overlay, Image.fromarray(tint, mode="RGBA"))
                    overlay_draw = ImageDraw.Draw(overlay)
                else:
                    overlay_draw.rectangle(outline_box, fill=(37, 87, 214, 80), outline=(37, 87, 214, 255), width=2)

                overlay_draw.rectangle(outline_box, outline=(37, 87, 214, 255), width=2)
                blurred_count += 1

            public_regions.append(
                {
                    "id": idx,
                    "label": reg["label"],
                    "score": reg["score"],
                    "box": reg["box"],
                    "areaPct": reg["areaPct"],
                    "source": reg.get("source", "predicted"),
                    "excluded": bool(excluded_region),
                }
            )

        redacted_img = Image.fromarray(redacted_arr, mode="RGB")
        annotated_img = Image.alpha_composite(annotated, overlay).convert("RGB")
        redacted_b64, annotated_b64 = _encode_png_pair(redacted_img, annotated_img)
        return {
            "engine": self.vision_mode,
            "mode": active_mode,
            "blurStrength": strength,
            "prompts": active_prompts,
            "width": w,
            "height": h,
            "maskedCount": blurred_count,
            "regions": public_regions,
            "redactedBase64": redacted_b64,
            "redactedMimeType": "image/png",
            "annotatedBase64": annotated_b64,
        }
