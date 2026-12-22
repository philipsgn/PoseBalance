"""Source quality, PII isolation and missing-Cobb regression tests."""

import base64
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from scripts.benchmark_e2e_web import benchmark_tab2_http
from src.core_vision.quality_gate import QualityGate
from src.tab2_xray.runtime import analyze_upload
from tests.test_web_api import _build_test_registry, _make_xray_png_with_pii_bytes
from web.app import create_app


def test_upload_measures_source_but_only_predicts_and_displays_redacted(tmp_path):
    registry = _build_test_registry(tmp_path)
    model = registry.get_xray_model()
    predict = model.predict
    seen = []

    def capture(image):
        seen.append(image.copy())
        return predict(image)

    model.predict = capture
    payload = _make_xray_png_with_pii_bytes()
    raw = cv2.imdecode(np.frombuffer(payload, np.uint8), 0)
    with TestClient(create_app(registry)) as client:
        client.headers["X-Session-Token"] = client.post("/api/auth/guest").json()["session_token"]
        res = client.post(
            "/api/tab2/xray",
            files={"file": ("cv.png", payload, "image/png")},
            data={
                "manual_boxes": json.dumps([[0, 0, 8, 512], [248, 0, 8, 512]]),
                "apply_clahe": "false",
            },
        )
    assert res.status_code == 200
    data = res.json()
    preview = cv2.imdecode(
        np.frombuffer(
            base64.b64decode(data["redacted_preview_data_url"].split(",")[1]), np.uint8
        ),
        0,
    )
    assert (
        data["quality_gate"]
        == QualityGate().evaluate(raw, domain="xray_scan").to_dict()
    )
    assert (
        "BORDER_CLIPPED"
        in QualityGate().evaluate(preview, domain="xray_scan").rejection_reasons
    )
    assert len(seen) == 1 and np.array_equal(seen[0], preview)
    assert data["pii_redaction_applied"] and not preview[:, :8].any()
    assert data["cobb_angles_deg"]["cobb_max"] is not None


def test_real_border_clip_rejected_and_logged(tmp_path):
    raw = cv2.imdecode(np.frombuffer(_make_xray_png_with_pii_bytes(), np.uint8), 0)
    raw[[0, -1], :] = raw[:, [0, -1]] = 0
    payload = cv2.imencode(".png", raw)[1].tobytes()
    registry = _build_test_registry(tmp_path)

    def fail(image):
        raise AssertionError("rejected input reached inference")

    registry.get_xray_model().predict = fail
    report = benchmark_tab2_http(
        registry,
        xray_items=[("clip.png", payload, "image/png")],
        warmup=0,
        runs=1,
        synthetic_input=True,
    )
    assert report["cobb_runs"] == 0
    assert report["no_cobb"][0]["reason"] == "QUALITY_GATE_REJECTED"
    assert report["no_cobb"][0]["quality_reasons"] == ["BORDER_CLIPPED"]


def test_incomplete_scope_stays_blocked():
    class Missing:
        def predict(self, image):
            return np.zeros((68, 2)), np.zeros(68)

    raw = cv2.imdecode(np.frombuffer(_make_xray_png_with_pii_bytes(), np.uint8), 0)
    result, _ = analyze_upload(raw, model=Missing())
    assert result["warning_code"] == "CHEST_INCOMPLETE"
    assert not result["forward_to_tab3"]
    assert result["cobb_angles_deg"]["cobb_max"] is None


def test_blank_after_redaction_stays_blocked():
    raw = cv2.imdecode(np.frombuffer(_make_xray_png_with_pii_bytes(), np.uint8), 0)
    result, preview = analyze_upload(
        raw, model=object(), manual_boxes=[(0, 0, 256, 512)]
    )
    assert not preview.any()
    assert result["film_scope_status"] == "QUALITY_REJECTED"
