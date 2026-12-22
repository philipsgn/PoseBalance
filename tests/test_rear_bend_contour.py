"""Unit and API tests for rule-based 2D rear forward bend contour analysis."""
from __future__ import annotations

import math

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.tab1_gait.rear_bend_contour import analyze_rear_bend_contour
from web.app import create_app
from web.model_registry import ModelRegistry


def _make_back_contour_image(tilt_deg: float, high_side: str = "BALANCED") -> np.ndarray:
    img = np.full((480, 640, 3), (238, 240, 242), dtype=np.uint8)
    x_l_peak = 250.0
    x_r_peak = 390.0
    span_x = x_r_peak - x_l_peak
    delta_y = span_x * math.tan(math.radians(abs(tilt_deg)))

    y_base = 185.0
    l_lift = delta_y if high_side == "LEFT" else 0.0
    r_lift = delta_y if high_side == "RIGHT" else 0.0

    xs = np.arange(160, 481)
    pts: list[list[int]] = []
    for x in xs:
        d = float(x)
        # Double Gaussian paraspinal profile over a gentle torso arch.
        arch = 16.0 * ((d - 320.0) / 160.0) ** 2
        l_hump = (18.0 + l_lift) * math.exp(-0.5 * ((d - x_l_peak) / 28.0) ** 2)
        r_hump = (18.0 + r_lift) * math.exp(-0.5 * ((d - x_r_peak) / 28.0) ** 2)
        y_top = int(round(y_base + arch - l_hump - r_hump))
        pts.append([int(x), max(50, y_top)])
    pts.extend([[480, 445], [160, 445]])
    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [poly], (96, 118, 146))
    return img


@pytest.mark.parametrize(
    ("tilt_deg", "high_side", "expected_side"),
    [
        (0.0, "BALANCED", "BALANCED"),
        (5.0, "LEFT", "LEFT"),
        (10.0, "RIGHT", "RIGHT"),
        (15.0, "LEFT", "LEFT"),
    ],
)
def test_rear_bend_contour_synthetic_angles(tilt_deg: float, high_side: str, expected_side: str) -> None:
    bgr = _make_back_contour_image(tilt_deg=tilt_deg, high_side=high_side)
    out = analyze_rear_bend_contour(bgr, level_roll_deg=0.0)
    assert out["schema"] == "RearBendContour2DOutput"
    assert out["accepted"] is True
    assert out["unit_policy"] == "normalized_ratio_and_degrees_only"
    assert out["higher_side"] == expected_side
    assert abs(float(out["back_contour_tilt_deg"]) - tilt_deg) <= 1.5
    assert isinstance(out["back_height_asym_ratio"], float)
    assert str(out["annotated_preview_data_url"]).startswith("data:image/jpeg;base64,")


def test_rear_bend_contour_rejects_blank_frame() -> None:
    blank = np.full((320, 320, 3), 210, dtype=np.uint8)
    out = analyze_rear_bend_contour(blank, level_roll_deg=0.0)
    assert out["accepted"] is False
    assert out["back_contour_tilt_deg"] is None
    assert "UNVERIFIED" not in str(out.get("user_prompt_vi", ""))


@pytest.mark.parametrize("nuisance", ["door", "hair_off_center", "hair_center", "shirt", "empty_rectangle", "roll", "missing_level"])
def test_rear_bend_adversarial_images_abstain(nuisance):
    bgr = _make_back_contour_image(0, "BALANCED")
    level = 0.0
    if nuisance == "door":
        cv2.rectangle(bgr, (25, 50), (190, 450), (50, 61, 70), -1)
    elif nuisance in ("hair_off_center", "hair_center"):
        center = (305, 165) if nuisance == "hair_off_center" else (325, 158)
        cv2.ellipse(bgr, center, (25, 48), 0, 0, 360, (31, 27, 24), -1)
    elif nuisance == "shirt":
        bgr[(bgr[:, :, 0] < 190) & (np.indices(bgr.shape[:2])[1] < 320)] = (224, 226, 228)
    elif nuisance == "empty_rectangle":
        bgr[:] = (238, 240, 242)
        cv2.rectangle(bgr, (160, 150), (470, 425), (70, 90, 110), -1)
    elif nuisance == "roll":
        level = -5.0
        matrix = cv2.getRotationMatrix2D((320, 240), -level, 1)
        bgr = cv2.warpAffine(bgr, matrix, (640, 480), borderValue=(238, 240, 242))
    else:
        level = None
    out = analyze_rear_bend_contour(bgr, level_roll_deg=level)
    assert out["accepted"] is False
    assert out["back_contour_tilt_deg"] is None


def test_rear_bend_api_endpoint_and_ui_copy(tmp_path, monkeypatch) -> None:
    from starlette import formparsers

    def fail_on_spool(*args, **kwargs):
        pytest.fail("Rear-bend body must not use multipart spooling")

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", fail_on_spool)
    app = create_app(ModelRegistry(db_path=tmp_path / "pb_rear_test.db"))
    with TestClient(app) as client:
        guest = client.post("/api/auth/guest").json()
        headers = {"X-Session-Token": guest["session_token"]}
        before = client.get("/api/profile", headers=headers).json()
        bgr = _make_back_contour_image(tilt_deg=10.0, high_side="LEFT")
        ok, buf = cv2.imencode(".jpg", bgr)
        assert ok
        res = client.post(
            "/api/tab1/rear-bend?level_roll_deg=0",
            content=buf.tobytes(),
            headers={**headers, "Content-Type": "image/jpeg"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["accepted"] is True
        assert payload["higher_side"] == "LEFT"
        assert abs(float(payload["back_contour_tilt_deg"]) - 10.0) <= 1.5
        assert client.get("/api/profile", headers=headers).json() == before
        assert payload["higher_side_label_vi"] == "Điểm phía trái ảnh cao hơn"

        html_res = client.get("/")
        assert html_res.status_code == 200
        assert "t1RearBendResult" in html_res.text
        assert "Chưa kiểm chứng độ chính xác trên ảnh người thật" in html_res.text
        assert "UNVERIFIED" not in html_res.text


@pytest.mark.parametrize(("media_type", "body", "status"), [
    ("image/jpeg", b"", 400),
    ("image/jpeg", b"not an image", 400),
    ("multipart/form-data; boundary=unused", b"", 415),
    ("image/jpeg", b"x" * (8 * 1024 * 1024 + 1), 413),
])
def test_rear_bend_rejects_unsupported_or_oversized_body(tmp_path, media_type, body, status):
    app = create_app(ModelRegistry(db_path=tmp_path / "pb_invalid_rear.db"))
    with TestClient(app) as client:
        unauth = client.post("/api/tab1/rear-bend", headers={"Content-Type": media_type}, content=body)
        assert unauth.status_code == 401
        guest = client.post("/api/auth/guest").json()
        res = client.post(
            "/api/tab1/rear-bend",
            headers={"Content-Type": media_type, "X-Session-Token": guest["session_token"]},
            content=body,
        )
    assert res.status_code == status
