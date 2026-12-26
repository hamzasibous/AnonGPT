"""Unit and HTTP integration tests for the Private Brief local Privacy Guard."""

from __future__ import annotations

import base64
import io
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw
from starlette.testclient import TestClient

from guard.pii import PIIGuard, luhn_valid
from guard.search import SemanticSearchEngine
from guard.server import app


def test_luhn_validation() -> None:
    assert luhn_valid("4532 0151 1283 0366")
    assert not luhn_valid("4532 0151 1283 0367")


def test_pii_redaction_and_token_reuse() -> None:
    import hashlib

    guard = PIIGuard(enable_hf=False, enable_spacy=False)
    sample = (
        "Email karim@example.com or karim@example.com again, "
        "wire to IBAN FR76 3000 6000 0112 3456 7890 189, "
        "and avoid SSN 123-45-6789."
    )
    res = guard.analyze(sample)
    email_token = f"email_{hashlib.sha256(b'karim@example.com').hexdigest()[:8]}"
    iban_val = "FR76 3000 6000 0112 3456 7890 189"
    iban_token = f"iban_{hashlib.sha256(iban_val.encode('utf-8')).hexdigest()[:8]}"
    ssn_token = f"ssn_{hashlib.sha256(b'123-45-6789').hexdigest()[:8]}"

    assert res["sensitive"] is True
    assert email_token in res["redacted"]
    assert res["redacted"].count(email_token) == 2
    assert iban_token in res["redacted"]
    assert ssn_token in res["redacted"]
    assert "karim@example.com" not in res["redacted"]
    assert res["tokenMap"][email_token] == "karim@example.com"
    assert res["entityMap"]["karim@example.com"] == email_token

    restored = PIIGuard.rehydrate(
        f"Contact {email_token} about {iban_token} and {ssn_token}.",
        res["tokenMap"],
    )
    assert restored == f"Contact karim@example.com about {iban_val} and 123-45-6789."


def test_semantic_search_ranks_relevant_note_first() -> None:
    engine = SemanticSearchEngine(enable_hf=False)
    notes = [
        {"id": 0, "text": "Grocery list: apples, oat milk, coffee beans"},
        {"id": 1, "text": "Contract renewal with IBAN wire transfer and SLA uptime terms"},
        {"id": 2, "text": "Doctor follow-up appointment notes on blood pressure"},
    ]
    res = engine.rank("wire transfer contract SLA", notes)
    assert res["ranking"][0] == 1


def test_tor_reply_parser() -> None:
    import asyncio

    from guard.server import _tor_read_reply

    async def read_sample() -> list[str]:
        reader = asyncio.StreamReader()
        reader.feed_data(
            b"250+circuit-status=\r\n"
            b"1 BUILT $AAAA~one,$BBBB~two PURPOSE=GENERAL\r\n"
            b".\r\n"
            b"250 OK\r\n"
        )
        reader.feed_eof()
        return await _tor_read_reply(reader)

    lines = asyncio.run(read_sample())
    assert lines[0] == "circuit-status="
    assert "1 BUILT $AAAA~one,$BBBB~two PURPOSE=GENERAL" in lines


def test_tor_circuit_parser_handles_pathless_entries() -> None:
    from guard.server import _parse_circuits

    circuits = _parse_circuits(
        [
            "7 BUILT $AAAA~one,$BBBB~two,$CCCC~three PURPOSE=GENERAL TIME_CREATED=2026-01-01T00:00:00",
            "8 EXTENDED BUILD_FLAGS=ONEHOP_TUNNEL,IS_INTERNAL,NEED_CAPACITY PURPOSE=GENERAL TIME_CREATED=2026-01-01T00:00:01",
            "9 BUILT $DDDD~four PURPOSE=GENERAL BUILD_FLAGS=NEED_CAPACITY TIME_CREATED=2026-01-01T00:00:02",
            "10 CLOSED $EEEE~five PURPOSE=GENERAL TIME_CREATED=2026-01-01T00:00:03",
        ]
    )
    assert [c["id"] for c in circuits] == ["7", "8", "9"]
    assert [r["name"] for r in circuits[0]["relays"]] == ["one", "two", "three"]
    assert circuits[0]["buildFlags"] == ""
    assert circuits[1]["relays"] == []
    assert "IS_INTERNAL" in circuits[1]["buildFlags"]
    assert [r["name"] for r in circuits[2]["relays"]] == ["four"]
    assert circuits[2]["purpose"] == "GENERAL"


def test_tor_endpoint_rejects_unsafe_requests() -> None:
    client = TestClient(app)

    bad_target = client.post("/tor", json={"url": "ftp://example.com/x", "body": {}})
    assert bad_target.status_code == 400

    bad_origin = client.post(
        "/tor",
        headers={"origin": "https://evil.example"},
        json={"url": "https://api.openai.com/v1/chat/completions", "body": {}},
    )
    assert bad_origin.status_code == 403

    bad_proxy = client.post(
        "/tor",
        json={
            "url": "https://api.openai.com/v1/chat/completions",
            "body": {},
            "proxy": "file:///tmp/x",
        },
    )
    assert bad_proxy.status_code == 400


def test_tor_bridge_lines_are_normalized() -> None:
    from guard.server import _bridge_tor_args, _clean_bridges

    bridges = _clean_bridges(
        "Bridge obfs4 192.0.2.10:443 AAAA cert=abc iat-mode=0\n"
        "\n"
        "  1.2.3.4:9001 BBBB  \n"
        + "x" * 600
    )
    assert bridges == [
        "obfs4 192.0.2.10:443 AAAA cert=abc iat-mode=0",
        "1.2.3.4:9001 BBBB",
    ]
    assert _clean_bridges(["", "  "]) == []
    # A "plain" prefix is stripped; nothing extra is needed.
    assert _clean_bridges(["plain 1.2.3.4:9001 BBBB"]) == ["1.2.3.4:9001 BBBB"]
    # "meek"/"meek-azure" map to Tor Browser's meek_lite transport.
    assert _clean_bridges(["meek 1.2.3.4:443 BBBB"]) == ["meek_lite 1.2.3.4:443 BBBB"]
    assert _clean_bridges(["meek-azure 1.2.3.4:443 BBBB"]) == ["meek_lite 1.2.3.4:443 BBBB"]

    # Plain bridges need no pluggable transport.
    args, error = _bridge_tor_args(["1.2.3.4:9001 BBBB"])
    assert error == ""
    assert args == ["--UseBridges", "1", "--Bridge", "1.2.3.4:9001 BBBB"]

    # Hostname:port lines are plain bridges too, not a transport type.
    args, error = _bridge_tor_args(["bridge.example.com:443 BBBB"])
    assert error == ""
    assert "--Bridge" in args

    # Multiple lines with the same transport must not be rejected.
    args, error = _bridge_tor_args([
        "obfs4 1.1.1.1:443 AAAA cert=x iat-mode=0",
        "obfs4 2.2.2.2:443 BBBB cert=y iat-mode=0",
    ])
    assert error == "" or "obfs4proxy" in error or "lyrebird" in error
    assert error == "" or "Unsupported" not in error

    # Meek maps to Tor Browser's meek_lite transport inside obfs4proxy/lyrebird.
    args, error = _bridge_tor_args(["meek_lite 1.2.3.4:443 BBBB"])
    assert not error or "obfs4proxy" in error
    assert "Unsupported" not in error

    # Unknown pluggable transports are rejected before Tor is started.
    args, error = _bridge_tor_args(["conjure 1.2.3.4:443 BBBB"])
    assert args == []
    assert "Unsupported bridge type" in error


def test_tor_start_rejects_remote_proxy_and_bad_origin() -> None:
    client = TestClient(app)

    bad_origin = client.post(
        "/tor/start",
        headers={"origin": "https://evil.example"},
        json={"proxy": "socks5h://127.0.0.1:9050"},
    )
    assert bad_origin.status_code == 403

    remote = client.post(
        "/tor/start",
        json={"proxy": "socks5h://10.0.0.5:9050", "bridges": "1.2.3.4:9001 BBBB"},
    )
    assert remote.status_code == 200
    assert remote.json()["running"] is False
    assert "local Tor" in remote.json()["error"]


def test_http_endpoints() -> None:
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    a = client.post("/analyze", json={"text": "Reach me at alice@acme.org or 192.168.1.42"})
    assert a.status_code == 200
    body = a.json()
    assert body["sensitive"] is True
    email_tok = body["entityMap"]["alice@acme.org"]
    ip_tok = body["entityMap"]["192.168.1.42"]
    assert email_tok.startswith("email_") and len(email_tok) == len("email_") + 8
    assert ip_tok.startswith("ipv4_") and len(ip_tok) == len("ipv4_") + 8
    assert email_tok in body["redacted"]
    assert ip_tok in body["redacted"]

    r = client.post(
        "/rehydrate",
        json={"text": f"Ping {email_tok} on {ip_tok}.", "tokenMap": body["tokenMap"]},
    )
    assert r.status_code == 200
    assert r.json()["text"] == "Ping alice@acme.org on 192.168.1.42."

    s = client.post(
        "/search",
        json={
            "query": "latency postmortem",
            "notes": [
                {"id": 0, "text": "Weekend hiking trail notes"},
                {"id": 1, "text": "Auth latency postmortem and token verification spike"},
            ],
        },
    )
    assert s.status_code == 200
    assert s.json()["ranking"][0] == 1

    # Stop-word-only query must not fail with 500
    sw = client.post("/search", json={"query": "the", "notes": [{"id": 0, "text": "and"}]})
    assert sw.status_code == 200
    assert sw.json()["ranking"] == [0]


def test_hipaa_phi_redaction() -> None:
    guard = PIIGuard(enable_hf=False, enable_spacy=False)
    sample = (
        "Patient: Karim Benali | MRN: MRN-482910 | DOB: 1984-07-19 | "
        "Policy ID: POL-7731902 | LDL: 148 mg/dL."
    )
    res = guard.analyze(sample)
    assert res["sensitive"] is True
    assert any(k.startswith("patient_") and len(k) == len("patient_") + 8 for k in res["tokenMap"])
    assert any(k.startswith("mrn_") and len(k) == len("mrn_") + 8 for k in res["tokenMap"])
    assert any(k.startswith("dob_") and len(k) == len("dob_") + 8 for k in res["tokenMap"])
    assert any(k.startswith("health_id_") and len(k) == len("health_id_") + 8 for k in res["tokenMap"])
    assert "Karim Benali" not in res["redacted"]
    assert "MRN-482910" not in res["redacted"]
    assert "1984-07-19" not in res["redacted"]
    assert "148 mg/dL" in res["redacted"]


class _FakeEntity:
    def __init__(self, start: int, end: int, label: str) -> None:
        self.start_char = start
        self.end_char = end
        self.label_ = label


class _FakeDoc:
    def __init__(self, ents: list[_FakeEntity]) -> None:
        self.ents = ents


class _FakeSpacy:
    """Mimics just enough of a spaCy pipeline for unit tests."""

    def __call__(self, text: str) -> _FakeDoc:
        ents: list[_FakeEntity] = []
        for value, label in (
            ("User", "PERSON"),
            ("AnonGPT", "ORG"),
            ("Karim Benali", "PERSON"),
            ("Berlin", "GPE"),
            ("Acme Clinic", "ORG"),
            ("Monday", "DATE"),
        ):
            index = text.find(value)
            if index >= 0:
                ents.append(_FakeEntity(index, index + len(value), label))
        return _FakeDoc(ents)


def test_spacy_ner_tokenizes_prompt_entities() -> None:
    import hashlib

    guard = PIIGuard(enable_hf=False, enable_spacy=False, spacy_nlp=_FakeSpacy())
    assert guard.ner_mode == "spacy:injected"

    res = guard.analyze("User: Karim Benali is flying to Berlin on Monday to visit Acme Clinic.")
    name_token = f"name_{hashlib.sha256(b'Karim Benali').hexdigest()[:8]}"
    loc_token = f"location_{hashlib.sha256(b'Berlin').hexdigest()[:8]}"
    org_token = f"org_{hashlib.sha256(b'Acme Clinic').hexdigest()[:8]}"

    assert res["sensitive"] is True
    assert res["redacted"].startswith("User: ")
    assert name_token in res["redacted"]
    assert loc_token in res["redacted"]
    assert org_token in res["redacted"]
    assert "Monday" in res["redacted"]  # dates stay readable on purpose
    assert res["tokenMap"][name_token] == "Karim Benali"
    assert res["tokenMap"][loc_token] == "Berlin"
    assert res["tokenMap"][org_token] == "Acme Clinic"
    assert res["entityMap"]["Karim Benali"] == name_token

    # Case-insensitive boundary restore handles sentence-initial capitalization by LLMs
    capitalized_token = name_token[0].upper() + name_token[1:]
    llm_reply = f"{capitalized_token} can visit {org_token} in {loc_token} on Monday."
    assert (
        PIIGuard.rehydrate(llm_reply, res["tokenMap"])
        == "Karim Benali can visit Acme Clinic in Berlin on Monday."
    )


def test_spacy_ner_is_optional() -> None:
    guard = PIIGuard(enable_hf=False, enable_spacy=False)
    assert guard.ner_mode == "deterministic-rules"
    res = guard.analyze("Email alice@acme.org")
    assert any(k.startswith("email_") and len(k) == len("email_") + 8 for k in res["tokenMap"])


def test_visual_phi_segment_endpoint() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert "vision" in h.json()["engine"]

    # Build a synthetic medical document image containing a high-contrast barcode block
    img = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x in range(40, 220, 6):
        draw.rectangle([x, 30, x + 2, 85], fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    res = client.post(
        "/segment",
        json={
            "imageBase64": b64,
            "prompts": ["barcode", "human face"],
            "mode": "blur",
            "blurStrength": 35,
            "manualBoxes": [[0.1, 0.12, 0.7, 0.52]],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "blur"
    # SAM 3 only: without an installed model there is no OpenCV auto-detection,
    # so only the manual box is redacted.
    if "sam3-unavailable" in body["engine"]:
        assert body["maskedCount"] == 1
        assert [r["label"] for r in body["regions"]] == ["manual region"]
    else:
        assert body["maskedCount"] >= 2
        assert any(r["label"] == "manual region" for r in body["regions"])
    assert body["redactedBase64"] != b64
    assert body["annotatedBase64"]

    pix = client.post(
        "/segment",
        json={
            "imageBase64": b64,
            "prompts": ["barcode"],
            "mode": "pixelate",
            "blurStrength": 55,
        },
    )
    assert pix.status_code == 200
    assert pix.json()["mode"] == "pixelate"

    bad = client.post("/segment", json={"imageBase64": ""})
    assert bad.status_code == 400


def test_sam3_mask_segmentation_blurs_only_segmented_region() -> None:
    import numpy as np
    from guard.vision import VisualPHIGuard

    # Synthetic image: striped pattern inside [20:100, 30:130] and bright corner outside at (260, 150)
    img = Image.new("RGB", (300, 180), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for x in range(30, 130, 6):
        draw.rectangle([x, 20, x + 2, 100], fill=(10, 20, 30))
    draw.rectangle([250, 140, 280, 170], fill=(0, 200, 80))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    mask = np.zeros((1, 1, 180, 300), dtype=np.float32)
    mask[0, 0, 20:100, 30:130] = 1.0

    class FakeSam3Worker:
        available = True

        def segment(self, image_base64, prompts, score_threshold):
            if "patient label" in prompts:
                return [{
                    "label": "patient label",
                    "score": 0.92,
                    "box": [30, 20, 130, 100],
                    "areaPct": 10.0,
                    "_mask": mask[0, 0] > 0.5,
                }]
            return []

    guard = VisualPHIGuard(enable_sam3="0")
    guard._sam3 = FakeSam3Worker()
    guard.vision_mode = "sam3"

    out = guard.segment_and_redact(b64, prompts=["patient label"], mode="blur", blur_strength=45)
    assert out["engine"] == "sam3"
    assert out["maskedCount"] == 1
    assert out["regions"][0]["label"] == "patient label"

    redacted_img = Image.open(io.BytesIO(base64.b64decode(out["redactedBase64"]))).convert("RGB")
    orig_arr = np.array(img)
    red_arr = np.array(redacted_img)

    # Inside SAM 3 segmented region: sharp high-contrast stripes are heavily blurred (variance drops sharply)
    assert red_arr[20:100, 30:130].std() < orig_arr[20:100, 30:130].std() * 0.45
    # Outside SAM 3 segmented region: unmasked green patch stays untouched
    assert np.array_equal(red_arr[140:170, 250:280], orig_arr[140:170, 250:280])


def test_sam3_worker_subprocess_protocol(tmp_path: pathlib.Path, monkeypatch) -> None:
    """The SAM 3 worker runs in a subprocess and its masks round-trip over JSON."""
    import json
    import sys
    import numpy as np
    from guard.vision import VisualPHIGuard

    stub = tmp_path / "stub"
    (stub / "sam3" / "model").mkdir(parents=True)
    (stub / "torch").mkdir()
    (stub / "sam3" / "__init__.py").write_text("")
    (stub / "sam3" / "model" / "__init__.py").write_text("")
    (stub / "sam3" / "model_builder.py").write_text(
        "class _Model:\n"
        "    def load_state_dict(self, state, strict=False):\n"
        "        return [], []\n"
        "def build_sam3_image_model(**kwargs):\n"
        "    return _Model()\n"
    )
    (stub / "sam3" / "model" / "sam3_image_processor.py").write_text(
        "import numpy as np\n"
        "class Sam3Processor:\n"
        "    def __init__(self, model, resolution=1008, device='cuda', confidence_threshold=0.5):\n"
        "        self.confidence_threshold = confidence_threshold\n"
        "    def set_image(self, image, state=None):\n"
        "        state = state or {}\n"
        "        state['size'] = image.size\n"
        "        return state\n"
        "    def set_text_prompt(self, prompt, state):\n"
        "        w, h = state['size']\n"
        "        if prompt != 'patient label':\n"
        "            return {'masks': np.zeros((0, 1, h, w), dtype=np.float32), 'boxes': np.zeros((0, 4)), 'scores': np.zeros((0,))}\n"
        "        mask = np.zeros((1, 1, h, w), dtype=np.float32)\n"
        "        mask[0, 0, h // 4 : h // 2, w // 4 : w // 2] = 1.0\n"
        "        return {'masks': mask, 'boxes': np.array([[w // 4, h // 4, w // 2, h // 2]], dtype=np.float32), 'scores': np.array([0.93], dtype=np.float32)}\n"
    )
    (stub / "torch" / "__init__.py").write_text(
        "def load(*args, **kwargs):\n    return {}\n"
        "def zeros(*args, **kwargs):\n    return None\n"
        "def arange(*args, **kwargs):\n    return None\n"
        "def ones(*args, **kwargs):\n    return None\n"
        "def empty(*args, **kwargs):\n    return None\n"
        "def full(*args, **kwargs):\n    return None\n"
        "def tensor(*args, **kwargs):\n    return None\n"
        "class Tensor:\n    def pin_memory(self, device=None):\n        return self\n"
        "class cuda:\n    @staticmethod\n    def is_available():\n        return False\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(stub))

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "sam3.pt").write_bytes(b"stub")
    (model_dir / "bpe.txt.gz").write_bytes(b"stub")
    (model_dir / "sam3.json").write_text(json.dumps({
        "installed": True,
        "python": sys.executable,
        "checkpoint": str(model_dir / "sam3.pt"),
        "bpe": str(model_dir / "bpe.txt.gz"),
    }))

    img = Image.new("RGB", (300, 180), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for x in range(30, 130, 6):
        draw.rectangle([x, 20, x + 2, 100], fill=(10, 20, 30))
    draw.rectangle([250, 140, 280, 170], fill=(0, 200, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    guard = VisualPHIGuard(model_dir=model_dir)
    try:
        assert guard.vision_mode == "sam3"
        out = guard.segment_and_redact(b64, prompts=["patient label", "barcode"], mode="blur", blur_strength=45)
        assert out["maskedCount"] == 1
        assert out["regions"][0]["label"] == "patient label"
        red = np.array(Image.open(io.BytesIO(base64.b64decode(out["redactedBase64"]))).convert("RGB"))
        orig = np.array(img)
        assert red[45:90, 75:150].std() < orig[45:90, 75:150].std() * 0.6
        assert np.array_equal(red[140:170, 250:280], orig[140:170, 250:280])
    finally:
        guard._sam3.stop()


def test_manual_blur_box_is_exact_and_rejections_are_honored(monkeypatch) -> None:
    import numpy as np
    import guard.server as guard_server

    class FakeBarcodeWorker:
        available = True

        def segment(self, image_base64, prompts, score_threshold):
            if "barcode" not in prompts:
                return []
            return [{"label": "barcode", "score": 0.9, "box": [40, 30, 220, 85], "areaPct": 20.0, "_mask": None}]

    monkeypatch.setattr(guard_server.vision_guard, "_sam3", FakeBarcodeWorker())

    # Colour ramp so any misplaced blur is visible.
    img = Image.new("RGB", (240, 720))
    img.putdata([((x * 17) % 256, (y * 13) % 256, ((x + y) * 7) % 256) for y in range(720) for x in range(240)])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    client = TestClient(app)
    res = client.post(
        "/segment",
        json={
            "imageBase64": b64,
            "prompts": ["__no_detection__"],
            "mode": "blur",
            "blurStrength": 45,
            "manualBoxes": [[0.25, 0.30, 0.60, 0.55]],
        },
    )
    assert res.status_code == 200
    body = res.json()
    manual = [r for r in body["regions"] if r["label"] == "manual region"]
    assert len(manual) == 1
    assert manual[0]["box"] == [60, 216, 144, 396]
    assert body["maskedCount"] == 1

    redacted = np.array(
        Image.open(io.BytesIO(base64.b64decode(body["redactedBase64"]))).convert("RGB"),
        dtype=np.int16,
    )
    original = np.array(img, dtype=np.int16)
    diff = np.abs(original - redacted).mean(axis=2)
    assert diff[216:396, 60:144].mean() > 20
    outside = diff.copy()
    outside[216:396, 60:144] = 0
    assert outside.max() == 0

    # A rejected detection must keep its stable id but not be blurred.
    stripes = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(stripes)
    for x in range(40, 220, 6):
        draw.rectangle([x, 30, x + 2, 85], fill=(0, 0, 0))
    sbuf = io.BytesIO()
    stripes.save(sbuf, format="PNG")
    sb64 = base64.b64encode(sbuf.getvalue()).decode("ascii")

    detected = client.post(
        "/segment",
        json={"imageBase64": sb64, "prompts": ["barcode"], "mode": "blur", "blurStrength": 45},
    ).json()
    assert detected["maskedCount"] >= 1
    boxes = [r["box"] for r in detected["regions"]]

    rejected = client.post(
        "/segment",
        json={
            "imageBase64": sb64,
            "prompts": ["barcode"],
            "mode": "blur",
            "blurStrength": 45,
            "excludeBoxes": boxes,
        },
    ).json()
    assert rejected["maskedCount"] == 0
    assert all(r["excluded"] for r in rejected["regions"])
    assert [r["id"] for r in rejected["regions"]] == [r["id"] for r in detected["regions"]]
    assert np.array_equal(
        np.array(Image.open(io.BytesIO(base64.b64decode(rejected["redactedBase64"]))).convert("RGB")),
        np.array(stripes),
    )


def test_exif_rotation_is_applied_before_segmentation() -> None:
    img = Image.new("RGB", (320, 180), (240, 240, 240))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    body = TestClient(app).post(
        "/segment",
        json={"imageBase64": b64, "prompts": ["__no_detection__"], "mode": "blur"},
    ).json()
    assert (body["width"], body["height"]) == (180, 320)


def test_text_finetuning_learns_missed_entities_and_persists(tmp_path: pathlib.Path) -> None:
    guard = PIIGuard(enable_hf=False, enable_spacy=False, model_dir=tmp_path)
    sample = "We met Dr. Zephyr at Project Orion yesterday."
    before = guard.analyze(sample)
    assert before["sensitive"] is False

    dr_start = sample.index("Dr. Zephyr")
    proj_start = sample.index("Project Orion")
    res = guard.train_from_correction(
        text=sample,
        corrected=[
            {"start": dr_start, "end": dr_start + len("Dr. Zephyr"), "label": "NAME"},
            {"start": proj_start, "end": proj_start + len("Project Orion"), "label": "ORG"},
        ],
        action="add",
    )
    assert res["ok"] is True
    assert res["trained"] is True
    assert res["step"] == 1
    assert "fine-tuned(step=1)" in guard.ner_mode

    after = guard.analyze(sample)
    assert after["sensitive"] is True
    values = {f["value"] for f in after["findings"]}
    assert "Dr. Zephyr" in values
    assert "Project Orion" in values
    assert "Dr. Zephyr" not in after["redacted"]
    assert "Project Orion" not in after["redacted"]

    # Contextual generalization on unseen entities in a similar frame
    unseen = "We met Dr. Halley at Project Atlas today."
    unseen_res = guard.analyze(unseen)
    assert unseen_res["sensitive"] is True
    unseen_values = " ".join(f["value"] for f in unseen_res["findings"])
    assert "Halley" in unseen_values or "Dr. Halley" in unseen_values

    # Persistence across reload from disk
    reloaded = PIIGuard(enable_hf=False, enable_spacy=False, model_dir=tmp_path)
    assert reloaded.training_status()["step"] == 1
    reloaded_res = reloaded.analyze(sample)
    assert {"Dr. Zephyr", "Project Orion"}.issubset({f["value"] for f in reloaded_res["findings"]})


def test_text_finetuning_suppresses_false_positives_and_refines_boundaries(tmp_path: pathlib.Path) -> None:
    guard = PIIGuard(enable_hf=False, enable_spacy=False, model_dir=tmp_path)
    sample = "Patient: Karim Benali on server 10.2.3.4"
    before = guard.analyze(sample)
    before_vals = {f["value"] for f in before["findings"]}
    assert "Patient: Karim Benali" in before_vals
    assert "10.2.3.4" in before_vals

    kb_start = sample.index("Karim Benali")
    res = guard.train_from_correction(
        text=sample,
        predicted=before["findings"],
        corrected=[{"start": kb_start, "end": kb_start + len("Karim Benali"), "label": "NAME"}],
        action="truncate-left",
    )
    assert res["ok"] is True
    assert res["rejectedSpans"] >= 2

    after = guard.analyze(sample)
    after_vals = {f["value"] for f in after["findings"]}
    assert "Karim Benali" in after_vals
    assert "Patient: Karim Benali" not in after_vals
    assert "10.2.3.4" not in after_vals
    assert after["redacted"].startswith("Patient: name_")
    assert "10.2.3.4" in after["redacted"]


def _make_badge_image_b64(box: tuple[int, int, int, int]) -> str:
    img = Image.new("RGB", (320, 200), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], fill=(20, 60, 170))
    # Add inner high-contrast square glyphs (aspect=1.0 so Sobel strip detector ignores it)
    draw.rectangle([x1 + 10, y1 + 10, x2 - 10, y2 - 10], fill=(240, 240, 240))
    draw.rectangle([x1 + 18, y1 + 18, x2 - 18, y2 - 18], fill=(15, 25, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_vision_finetuning_learns_manual_regions_and_suppresses_false_positives(tmp_path: pathlib.Path) -> None:
    from guard.vision import VisualPHIGuard

    guard = VisualPHIGuard(enable_sam3="0", model_dir=tmp_path)
    badge_b64 = _make_badge_image_b64((35, 40, 105, 110))

    # Base detector (no SAM 3 model in tmp_path) misses a square blue badge
    before = guard.segment_and_redact(badge_b64, prompts=["patient badge"])
    assert before["maskedCount"] == 0

    train_res = guard.train_one(
        image_base64=badge_b64,
        ground_truth=[{"label": "patient badge", "box": [35, 40, 105, 110], "source": "manual"}],
        rejected=[],
        prompts=["patient badge"],
        sample_id="sample-badge-1",
    )
    assert train_res["ok"] is True
    assert train_res["trained"] is True
    assert train_res["step"] == 1
    assert "fine-tuned(step=1)" in guard.vision_mode

    # After fine-tuning, it detects the region automatically without manual_boxes
    after = guard.segment_and_redact(badge_b64, prompts=["patient badge"])
    assert after["maskedCount"] >= 1
    assert after["redactedBase64"] != badge_b64

    # Generalizes to an unseen image with the badge in a shifted position
    shifted_b64 = _make_badge_image_b64((170, 65, 240, 135))
    shifted = guard.segment_and_redact(shifted_b64, prompts=["patient badge"])
    assert shifted["maskedCount"] >= 1

    # Reloaded instance preserves learned weights
    reloaded = VisualPHIGuard(enable_sam3="0", model_dir=tmp_path)
    assert reloaded.training_status()["step"] == 1
    assert reloaded.segment_and_redact(badge_b64, prompts=["patient badge"])["maskedCount"] >= 1

    # Now test false-positive suppression on a barcode strip
    fp_guard = VisualPHIGuard(enable_sam3="0", model_dir=tmp_path / "fp")

    class FakeBarcodeWorker:
        available = True

        def segment(self, image_base64, prompts, score_threshold):
            if "barcode" not in prompts:
                return []
            return [{"label": "barcode", "score": 0.9, "box": [40, 30, 220, 85], "areaPct": 20.0, "_mask": None}]

    fp_guard._sam3 = FakeBarcodeWorker()
    stripes = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(stripes)
    for x in range(40, 220, 6):
        draw.rectangle([x, 30, x + 2, 85], fill=(0, 0, 0))
    sbuf = io.BytesIO()
    stripes.save(sbuf, format="PNG")
    sb64 = base64.b64encode(sbuf.getvalue()).decode("ascii")

    det = fp_guard.segment_and_redact(sb64, prompts=["barcode"])
    assert det["maskedCount"] >= 1
    fp_guard.train_one(image_base64=sb64, ground_truth=[], rejected=det["regions"], prompts=["barcode"])
    after_fp = fp_guard.segment_and_redact(sb64, prompts=["barcode"])
    assert after_fp["maskedCount"] == 0


def test_http_training_endpoints_and_health_capabilities(tmp_path: pathlib.Path, monkeypatch) -> None:
    import guard.server as srv
    from guard.vision import VisualPHIGuard

    temp_pii = PIIGuard(enable_hf=False, enable_spacy=False, model_dir=tmp_path / "srv")
    temp_vision = VisualPHIGuard(enable_sam3="0", model_dir=tmp_path / "srv")
    monkeypatch.setattr(srv, "pii_guard", temp_pii)
    monkeypatch.setattr(srv, "vision_guard", temp_vision)

    client = TestClient(srv.app)

    h = client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["capabilities"]["training"] is True
    assert h_json["capabilities"]["textTraining"] is True
    assert h_json["capabilities"]["visionTraining"] is True

    # Text training endpoint
    txt = "Notes for Project Nimbus with Dr. Vega."
    tt = client.post(
        "/train-text",
        json={
            "text": txt,
            "corrected": [
                {"start": txt.index("Project Nimbus"), "end": txt.index("Project Nimbus") + len("Project Nimbus"), "label": "ORG"},
                {"start": txt.index("Dr. Vega"), "end": txt.index("Dr. Vega") + len("Dr. Vega"), "label": "NAME"},
            ],
            "action": "add",
        },
    )
    assert tt.status_code == 200
    assert tt.json()["trained"] is True
    assert tt.json()["step"] == 1

    an = client.post("/analyze", json={"text": txt})
    assert an.status_code == 200
    assert {"Project Nimbus", "Dr. Vega"}.issubset({f["value"] for f in an.json()["findings"]})

    # Image training endpoint
    badge_b64 = _make_badge_image_b64((35, 40, 105, 110))
    ti = client.post(
        "/train-one",
        json={
            "sampleId": "http-1",
            "imageBase64": badge_b64,
            "groundTruth": [{"label": "manual region", "box": [35, 40, 105, 110], "source": "manual"}],
            "rejected": [],
            "prompts": ["barcode"],
        },
    )
    assert ti.status_code == 200
    assert ti.json()["trained"] is True
    assert ti.json()["step"] == 1

    seg = client.post("/segment", json={"imageBase64": badge_b64, "prompts": ["barcode"]})
    assert seg.status_code == 200
    assert seg.json()["maskedCount"] >= 1

    # Manual region labels survive /segment so the user's concept name is kept.
    labelled = client.post(
        "/segment",
        json={
            "imageBase64": badge_b64,
            "prompts": ["barcode"],
            "manualBoxes": [{"normBox": [0.2, 0.2, 0.4, 0.4], "label": "patient name label"}],
        },
    )
    assert labelled.status_code == 200
    assert "patient name label" in {r["label"] for r in labelled.json()["regions"]}

    # Status and reset endpoints
    st = client.get("/train/status")
    assert st.status_code == 200
    st_json = st.json()
    assert st_json["text"]["step"] == 1
    assert st_json["vision"]["step"] == 1
    assert st_json["text"]["canUndo"] is True
    assert st_json["vision"]["canUndo"] is True
    assert st_json["text"]["history"][0]["action"] == "add"
    assert st_json["text"]["history"][0]["id"].startswith("text-")
    assert set(st_json["text"]["history"][0]["labels"]) == {"NAME", "ORG"}
    assert "span" in st_json["text"]["history"][0]["summary"]
    assert st_json["vision"]["history"][0]["id"].startswith("vision-")
    assert "manual region" in st_json["vision"]["history"][0]["labels"]

    hist = client.get("/train/history")
    assert hist.status_code == 200
    assert len(hist.json()["text"]) == 1
    assert len(hist.json()["vision"]) == 1

    # Undo removes only the most recent text step, keeping earlier training.
    undo_text = client.post("/train/undo", json={"target": "text"})
    assert undo_text.status_code == 200
    assert undo_text.json()["text"]["undone"] is True
    after_text_undo = client.get("/train/status").json()
    assert after_text_undo["text"]["step"] == 0
    assert after_text_undo["text"]["canUndo"] is False
    assert after_text_undo["vision"]["step"] == 1
    assert after_text_undo["vision"]["canUndo"] is True

    undo_vision = client.post("/train/undo", json={"target": "vision"})
    assert undo_vision.status_code == 200
    assert undo_vision.json()["vision"]["undone"] is True
    assert client.get("/train/status").json()["vision"]["step"] == 0
    assert client.post("/train/undo", json={"target": "all"}).json()["text"]["undone"] is False

    bad_txt = client.post("/train-text", json={"text": ""})
    assert bad_txt.status_code == 400
    bad_img = client.post("/train-one", json={"imageBase64": ""})
    assert bad_img.status_code == 400

    rst = client.post("/train/reset", json={"target": "all"})
    assert rst.status_code == 200
    assert client.get("/train/status").json()["text"]["step"] == 0
    assert client.get("/train/status").json()["vision"]["step"] == 0


def test_unedited_text_and_images_are_not_finetuned(tmp_path: pathlib.Path, monkeypatch) -> None:
    import guard.server as srv
    from guard.vision import VisualPHIGuard

    temp_pii = PIIGuard(enable_hf=False, enable_spacy=False, model_dir=tmp_path / "noop")
    temp_vision = VisualPHIGuard(enable_sam3="0", model_dir=tmp_path / "noop")
    monkeypatch.setattr(srv, "pii_guard", temp_pii)
    monkeypatch.setattr(srv, "vision_guard", temp_vision)

    client = TestClient(srv.app)

    # Unedited text (corrected matches predicted) must be skipped
    sample_text = "Email alice@acme.org today."
    analyzed = client.post("/analyze", json={"text": sample_text}).json()
    tt = client.post(
        "/train-text",
        json={
            "text": sample_text,
            "predicted": analyzed["findings"],
            "corrected": analyzed["findings"],
        },
    )
    assert tt.status_code == 200
    assert tt.json()["trained"] is False
    assert tt.json()["reason"] == "no-edits"
    assert tt.json()["step"] == 0

    # Unedited image (groundTruth matches prediction, no manual boxes, no rejections) must be skipped
    stripes = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(stripes)
    for x in range(40, 220, 6):
        draw.rectangle([x, 30, x + 2, 85], fill=(0, 0, 0))
    buf = io.BytesIO()
    stripes.save(buf, format="PNG")
    sb64 = base64.b64encode(buf.getvalue()).decode("ascii")

    seg = client.post("/segment", json={"imageBase64": sb64, "prompts": ["barcode"]}).json()
    ti = client.post(
        "/train-one",
        json={
            "sampleId": "unedited-1",
            "imageBase64": sb64,
            "prediction": seg["regions"],
            "groundTruth": seg["regions"],
            "rejected": [],
        },
    )
    assert ti.status_code == 200
    assert ti.json()["trained"] is False
    assert ti.json()["reason"] == "no-edits"
    assert ti.json()["step"] == 0


if __name__ == "__main__":
    test_luhn_validation()
    test_pii_redaction_and_token_reuse()
    test_semantic_search_ranks_relevant_note_first()
    test_http_endpoints()
    test_hipaa_phi_redaction()
    test_visual_phi_segment_endpoint()
    test_sam3_mask_segmentation_blurs_only_segmented_region()
    test_manual_blur_box_is_exact_and_rejections_are_honored()
    test_exif_rotation_is_applied_before_segmentation()
    print("All guard tests passed.")
