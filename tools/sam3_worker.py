#!/usr/bin/env python3
"""JSON-lines SAM 3 segmentation worker (runs inside the isolated SAM 3 venv).

Keeps the 3.45 GB model loaded between requests so /segment stays responsive,
and keeps PyTorch out of the guard's main Python process.

Protocol (one JSON object per line on stdin/stdout):
  {"action": "ping"} -> {"ok": true, "loaded": true, "device": "cpu"}
  {"action": "segment", "imageBase64": "...", "prompts": [...],
   "scoreThreshold": 0.45, "checkpoint": "...", "bpe": "...",
   "resolution": 504}
  -> {"ok": true, "regions": [
        {"label": "...", "score": 0.91, "box": [x1, y1, x2, y2],
         "areaPct": 4.2, "_maskB64": "...", "_maskShape": [h, w]}]}
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import zlib
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageFilter

# SAM 3's default 1008x1008 ViT is ~3.6x slower on CPU (and its RoPE grid is
# precomputed for 1008). 504 keeps detection quality while cutting inference to
# ~10-15 s on a 6-core CPU. Override with SAM3_RESOLUTION (multiple of 14*24).
DEFAULT_RESOLUTION = int(os.getenv("SAM3_RESOLUTION", "504"))

_processor: Any = None
_loaded_key: Optional[str] = None


def _cpu_compat(torch: Any) -> None:
    """Redirect SAM 3's hardcoded CUDA scratch tensors to CPU on CPU-only torch."""
    if torch.cuda.is_available():
        return
    for name in ("zeros", "arange", "ones", "empty", "full", "tensor"):
        original = getattr(torch, name)

        def _wrapper(*args: Any, _orig: Any = original, **kwargs: Any) -> Any:
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _orig(*args, **kwargs)

        setattr(torch, name, _wrapper)
    # SAM 3 calls .pin_memory() as a CUDA host-transfer optimization; on CPU-only
    # torch that raises even though no transfer is needed.
    torch.Tensor.pin_memory = lambda self, device=None: self


def _set_resolution(model: Any, resolution: int) -> None:
    """Resize the 2D RoPE grid for global ViT attention when below 1008."""
    if resolution >= 1008 or not hasattr(model, "modules"):
        return
    grid = max(1, resolution // 14)
    for module in model.modules():
        if getattr(module, "input_size", None) == (72, 72) and hasattr(module, "_setup_rope_freqs"):
            module.input_size = (grid, grid)
            module._setup_rope_freqs()


def _load(checkpoint: str, bpe: str, threshold: float, resolution: int = DEFAULT_RESOLUTION) -> Any:
    global _processor, _loaded_key
    resolution = max(168, min(1008, int(resolution)))
    key = f"{checkpoint}|{bpe}|{threshold}|{resolution}"
    if _processor is not None and _loaded_key == key:
        return _processor
    # SAM 3 prints checkpoint warnings to stdout; keep stdout JSON-only.
    with contextlib.redirect_stdout(sys.stderr):
        import torch  # type: ignore
        _cpu_compat(torch)
        from sam3.model_builder import build_sam3_image_model  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_sam3_image_model(
            bpe_path=bpe,
            load_from_HF=False,
            device=device,
        )
        # Memory-map the 3.45 GB checkpoint instead of loading a second full
        # copy into RAM (the model already occupies ~3.6 GB).
        try:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]
        state = {k.replace("detector.", ""): v for k, v in ckpt.items() if "detector" in k}
        model.load_state_dict(state, strict=False)
        del ckpt, state
        _set_resolution(model, resolution)

        _processor = Sam3Processor(
            model,
            resolution=resolution,
            confidence_threshold=float(threshold),
            device=device,
        )
    _loaded_key = key
    return _processor


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def segment(payload: dict[str, Any]) -> dict[str, Any]:
    b64 = payload.get("imageBase64") or ""
    raw = base64.b64decode(b64)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = image.size
    img_area = max(w * h, 1)
    prompts = [str(p).strip() for p in (payload.get("prompts") or []) if str(p).strip()]
    threshold = float(payload.get("scoreThreshold") or 0.45)
    proc = _load(
        str(payload.get("checkpoint") or ""),
        str(payload.get("bpe") or ""),
        threshold,
        int(payload.get("resolution") or DEFAULT_RESOLUTION),
    )
    regions: list[dict[str, Any]] = []

    with contextlib.redirect_stdout(sys.stderr):
        state = proc.set_image(image)
        for prompt in prompts:
            out = proc.set_text_prompt(state=state, prompt=prompt)
            masks = out.get("masks")
            boxes = out.get("boxes")
            scores = out.get("scores")
            if scores is None or (boxes is None and masks is None):
                continue

            scores_np = _to_numpy(scores).reshape(-1)
            boxes_np = _to_numpy(boxes).reshape(-1, 4) if boxes is not None and _to_numpy(boxes).size else None
            masks_np = _to_numpy(masks) if masks is not None else None
            if masks_np is not None and masks_np.ndim == 2:
                masks_np = masks_np[None, ...]

            for idx, score in enumerate(scores_np):
                if float(score) < threshold:
                    continue

                mask_bool: Optional[np.ndarray] = None
                if masks_np is not None and idx < len(masks_np):
                    m = np.squeeze(masks_np[idx])
                    if m.ndim == 2:
                        if m.shape != (h, w):
                            m = np.asarray(
                                Image.fromarray(m.astype(np.float32)).resize((w, h), Image.NEAREST)
                            )
                        raw_mask = m.astype(bool) if m.dtype == np.bool_ else (m > 0.0 if float(np.min(m)) < 0.0 else m > 0.5)
                        # 9x9 dilation so mask edges cover antialiased glyph borders.
                        grown = Image.fromarray(raw_mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))
                        mask_bool = np.asarray(grown) > 0

                if boxes_np is not None and idx < len(boxes_np):
                    raw_box = [float(v) for v in boxes_np[idx][:4]]
                    if max(raw_box) <= 1.0:
                        raw_box = [raw_box[0] * w, raw_box[1] * h, raw_box[2] * w, raw_box[3] * h]
                    x1, y1, x2, y2 = [int(round(v)) for v in raw_box]
                elif mask_bool is not None and np.any(mask_bool):
                    ys, xs = np.where(mask_bool)
                    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                else:
                    continue

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                area_px = int(mask_bool.sum()) if mask_bool is not None else (x2 - x1) * (y2 - y1)
                region: dict[str, Any] = {
                    "label": prompt,
                    "score": round(float(score), 3),
                    "box": [x1, y1, x2, y2],
                    "areaPct": round((area_px / img_area) * 100.0, 2),
                }
                if mask_bool is not None:
                    packed = np.packbits(mask_bool.reshape(-1))
                    region["_maskB64"] = base64.b64encode(zlib.compress(packed.tobytes(), 6)).decode("ascii")
                    region["_maskShape"] = [h, w]
                regions.append(region)

    return {"ok": True, "regions": regions}


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            action = payload.get("action")
            if action == "ping":
                _load(str(payload.get("checkpoint") or ""), str(payload.get("bpe") or ""),
                      float(payload.get("scoreThreshold") or 0.45),
                      int(payload.get("resolution") or DEFAULT_RESOLUTION))
                result: dict[str, Any] = {"ok": True, "loaded": True}
            elif action == "segment":
                result = segment(payload)
            else:
                result = {"ok": False, "error": f"Unknown action: {action}"}
        except Exception as exc:  # noqa: BLE001 - report cleanly to guard
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
