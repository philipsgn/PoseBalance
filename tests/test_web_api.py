"""End-to-end API, WebSocket, PII, Safety, and Baseline v1 tests for PoseBalance Web App."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.core_vision.mediapipe_coco17 import COCO17_NAMES
from src.tab2_xray import XRayLandmarkOnnx
from src.tab3_coach import AngleCalibratorOnnx
from web.app import create_app
from web.model_registry import ModelRegistry, REPO_ROOT


def _make_pose_frame(frame_index: int = 0, timestamp_ms: float = 0.0) -> dict[str, Any]:
    coords = {
        "nose": (0.50, 0.14, 0.98),
        "left_eye": (0.48, 0.12, 0.98),
        "right_eye": (0.52, 0.12, 0.98),
        "left_ear": (0.46, 0.13, 0.95),
        "right_ear": (0.54, 0.13, 0.95),
        "left_shoulder": (0.40, 0.28, 0.98),
        "right_shoulder": (0.60, 0.28, 0.98),
        "left_elbow": (0.34, 0.36, 0.96),
        "right_elbow": (0.66, 0.36, 0.96),
        "left_wrist": (0.30, 0.44, 0.95),
        "right_wrist": (0.70, 0.44, 0.95),
        "left_hip": (0.44, 0.54, 0.98),
        "right_hip": (0.56, 0.54, 0.98),
        "left_knee": (0.44, 0.72, 0.96),
        "right_knee": (0.56, 0.72, 0.96),
        "left_ankle": (0.44, 0.89, 0.95),
        "right_ankle": (0.56, 0.89, 0.95),
    }
    keypoints = [
        {
            "id": idx,
            "name": name,
            "x_norm": coords[name][0],
            "y_norm": coords[name][1],
            "confidence": coords[name][2],
        }
        for idx, name in enumerate(COCO17_NAMES)
    ]
    return {
        "schema": "PoseFrameCOCO17",
        "extractor_backend": "mock_pose",
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "latency_ms": 2.5,
        "keypoints": keypoints,
        "filter_mode": "raw",
    }


class _FakePoseExtractor:
    def process_frame(
        self,
        image: np.ndarray,
        frame_index: int = 0,
        timestamp_ms: float | None = None,
    ) -> dict[str, Any]:
        return _make_pose_frame(
            frame_index=frame_index,
            timestamp_ms=float(timestamp_ms or 0.0),
        )

    def close(self) -> None:
        return None


def _make_webcam_jpeg_bytes() -> bytes:
    yy, xx = np.indices((480, 640))
    pattern = np.where(((yy // 8 + xx // 8) % 2) == 0, 175, 85).astype(np.uint8)
    bgr = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    return buf.tobytes()


def _make_xray_png_with_pii_bytes() -> bytes:
    img = np.full((512, 256), 60, dtype=np.uint8)
    yy, xx = np.indices((428, 220))
    img[42:470, 18:238] = ((yy * 5 + xx * 3) % 180 + 30).astype(np.uint8)
    cv2.putText(img, "PATIENT 123", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _curved_68_landmarks_norm() -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((68, 2), dtype=np.float32)
    for i in range(17):
        y = 0.05 + i * 0.053
        dx = float(0.06 * np.sin(np.pi * i / 16.0))
        slope = float(0.025 * np.cos(np.pi * i / 16.0))
        cx = 0.50 + dx
        xy[i * 4 : (i + 1) * 4] = [
            [cx - 0.06, y - slope],
            [cx + 0.06, y + slope],
            [cx - 0.06, y + 0.015 - slope],
            [cx + 0.06, y + 0.015 + slope],
        ]
    conf = np.full((68,), 0.95, dtype=np.float32)
    return xy, conf


def _build_test_registry(tmp_path: Path) -> ModelRegistry:
    xy, conf = _curved_68_landmarks_norm()
    return ModelRegistry(
        db_path=tmp_path / "test_posebalance.db",
        xray_model=XRayLandmarkOnnx(infer_callable=lambda _img: (xy, conf)),
        calibrator_model=AngleCalibratorOnnx(
            infer_callable=lambda seq: np.full((seq.shape[0], 9), 5.0, dtype=np.float32)
        ),
        static_pose_extractor=_FakePoseExtractor(),
        video_pose_factory=_FakePoseExtractor,
    )


def test_static_ui_health_and_assets(tmp_path: Path) -> None:
    app = create_app(_build_test_registry(tmp_path))
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "PoseBalance" in root_resp.text
        assert "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng." in root_resp.text
        assert 'id="portalView"' in root_resp.text
        assert 'id="workspaceView"' in root_resp.text

        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["baseline_version"] == "v1"
        assert len(health["exercises"]) == 6
        assert health["models"]["tab3_calibrator"]["gate_status"] == "BASELINE_FROZEN_CROSS_VIEW_OPEN"

        chart_resp = client.get("/vendor/chart.umd.min.js")
        assert chart_resp.status_code == 200
        assert len(chart_resp.content) > 50_000

        loop_resp = client.get("/assets/anatomy_loops/arm_v_w.webm")
        assert loop_resp.status_code == 200
        assert loop_resp.content[:4] == b"\x1a\x45\xdf\xa3"

        logo_resp = client.get("/assets/posebalance-mark.svg")
        assert logo_resp.status_code == 200
        assert "<svg" in logo_resp.text

        logo_png_resp = client.get("/assets/posebalance-logo.png")
        assert logo_png_resp.status_code == 200
        assert logo_png_resp.content[:4] == b"\x89PNG"

        hero_webp_resp = client.get("/assets/visual_hero.webp")
        assert hero_webp_resp.status_code == 200
        assert hero_webp_resp.content[:4] == b"RIFF" and hero_webp_resp.content[8:12] == b"WEBP"


def test_auth_profile_and_pdf_report_lifecycle(tmp_path: Path) -> None:
    reg = _build_test_registry(tmp_path)
    app = create_app(reg)
    generated_pdf: Path | None = None
    try:
        with TestClient(app) as client:
            guest_resp = client.post("/api/auth/guest")
            assert guest_resp.status_code == 200
            guest = guest_resp.json()
            assert guest["is_guest"] is True
            assert guest["email"] is None
            guest_pid = guest["profile_id"]

            reg_resp = client.post(
                "/api/auth/register",
                headers={"X-Session-Token": guest["session_token"]},
                json={
                    "email": "user@posebalance.vn",
                    "password": "SafePassword123",
                    "guest_profile_id": guest_pid,
                },
            )
            assert reg_resp.status_code == 200
            registered = reg_resp.json()
            assert registered["is_guest"] is False
            assert registered["profile_id"] == guest_pid
            assert reg.store.resolve_session(guest["session_token"]) is None

            login_resp = client.post(
                "/api/auth/login",
                json={"email": "user@posebalance.vn", "password": "SafePassword123"},
            )
            assert login_resp.status_code == 200
            logged = login_resp.json()
            assert logged["profile_id"] == guest_pid
            token = logged["session_token"]
            assert reg.store.resolve_session(registered["session_token"]) is None

            prof_resp = client.get("/api/profile", headers={"X-Session-Token": token})
            assert prof_resp.status_code == 200
            bundle = prof_resp.json()
            assert bundle["profile"]["schema"] == "SpineProfilePayload"
            assert bundle["profile"]["profile_id"] == guest_pid

            pdf_resp = client.get(
                "/api/profile/report.pdf",
                params={"profile_id": guest_pid},
                headers={"X-Session-Token": token},
            )
            assert pdf_resp.status_code == 200
            assert pdf_resp.headers["content-type"].startswith("application/pdf")
            assert pdf_resp.content.startswith(b"%PDF-")
            assert "no-store" in pdf_resp.headers["cache-control"]
            generated_pdf = REPO_ROOT / "exports" / "reports" / f"spine_profile_{guest_pid}.pdf"
            assert not generated_pdf.exists()
    finally:
        if generated_pdf is not None and generated_pdf.exists():
            generated_pdf.unlink(missing_ok=True)


def test_profile_ownership_required_for_reads_writes_and_guest_transfer(tmp_path: Path) -> None:
    reg = _build_test_registry(tmp_path)
    with TestClient(create_app(reg)) as client:
        a, b = [client.post("/api/auth/guest").json() for _ in range(2)]
        pid = a["profile_id"]
        before = reg.store.get_profile_bundle(pid)
        registration = {"email": "owner@example.org", "password": "Test-only-123", "guest_profile_id": pid}
        for token, status in [(None, 401), ("invalid", 401), (b["session_token"], 403)]:
            headers = {"X-Session-Token": token} if token else {}
            for url in ("/api/profile", "/api/profile/report.pdf"):
                assert client.get(url, params={"profile_id": pid}, headers=headers).status_code == status
            for url in ("/api/tab1/photo", "/api/tab1/clip", "/api/tab2/xray"):
                assert client.post(url, data={"profile_id": pid}, headers=headers,
                                   files={"file": ("fixture.png", b"fixture")}).status_code == status
            assert client.post("/api/tab3/set-summary", headers=headers,
                               json={"profile_id": pid, "set_summary": {}}).status_code == status
            assert client.post("/api/auth/register", json=registration, headers=headers).status_code == status
        assert reg.store.get_profile_bundle(pid) == before
        owner = client.post("/api/auth/register", json=registration,
                            headers={"X-Session-Token": a["session_token"]}).json()
        headers = {"X-Session-Token": owner["session_token"]}
        assert client.post("/api/auth/register", headers=headers,
                           json={**registration, "email": "second@example.org"}).status_code == 400
        assert client.get("/api/profile", headers=headers).json()["profile"]["profile_id"] == pid


def test_tab1_photo_tab2_xray_and_pii_storage_isolation(tmp_path: Path) -> None:
    reg = _build_test_registry(tmp_path)
    app = create_app(reg)
    with TestClient(app) as client:
        guest = client.post("/api/auth/guest").json()
        pid = guest["profile_id"]
        client.headers["X-Session-Token"] = guest["session_token"]

        photo_resp = client.post(
            "/api/tab1/photo",
            data={"view_mode": "static_photo_rear", "profile_id": pid},
            files={"file": ("standing.jpg", _make_webcam_jpeg_bytes(), "image/jpeg")},
        )
        assert photo_resp.status_code == 200
        photo = photo_resp.json()
        assert photo["accepted"] is True
        assert photo["quality_gate"]["accepted"] is True
        assert photo["posture_output"]["schema"] == "StaticPostureOutput"
        assert photo["posture_output"]["input_mode"] == "static_photo_rear"
        assert photo["posture_output"]["shd_norm"]["unit"] == "normalized_ratio"
        assert photo["posture_output"]["trunk_tilt"]["unit"] == "degrees"

        xray_resp = client.post(
            "/api/tab2/xray",
            data={
                "apply_clahe": "true",
                "apply_pii_redaction": "true",
                "manual_boxes": "[]",
                "profile_id": pid,
            },
            files={"file": ("spine_ap.png", _make_xray_png_with_pii_bytes(), "image/png")},
        )
        assert xray_resp.status_code == 200
        xray = xray_resp.json()
        assert xray["schema"] == "XRayCobbOutput"
        assert xray["pii_redaction_applied"] is True
        assert xray["redacted_regions_count"] >= 1
        assert np.isfinite(xray["cobb_angles_deg"]["cobb_max"])
        assert len(xray["landmarks_norm"]) == 68
        assert str(xray["redacted_preview_data_url"]).startswith("data:image/png;base64,")

        bundle = reg.store.get_profile_bundle(pid)
        xray_runs = [r for r in bundle["screening_runs"] if r["tab"] == "tab2_xray"]
        assert len(xray_runs) == 1
        stored_payload = xray_runs[0]["payload"]
        assert "redacted_preview_data_url" not in stored_payload
        assert "landmarks_norm" not in stored_payload
        assert stored_payload["pii_redaction_applied"] is True

        # A failed retry is auditable but must not clear the previous result.
        blank = cv2.imencode(".png", np.zeros((512, 256), np.uint8))[1].tobytes()
        for scope in ("FULL_SPINE_OK", "CHEST_INCOMPLETE"):
            if scope == "CHEST_INCOMPLETE":
                reg.store.save_screening_run(pid, "tab2_xray", {"film_scope_status": scope})
            before = reg.store.get_profile_bundle(pid)["profile"]["tab2_xray"]
            assert before["film_scope_status"] == scope
            retry = client.post("/api/tab2/xray", data={"profile_id": pid},
                                files={"file": ("blank.png", blank, "image/png")})
            assert retry.json()["film_scope_status"] == "QUALITY_REJECTED"
            after = reg.store.get_profile_bundle(pid)
            assert after["profile"]["tab2_xray"] == before
            assert any(r["payload"].get("warning_code") == "QUALITY_GATE_REJECTED"
                       for r in after["screening_runs"])


def test_tab3_set_summary_and_safety_qa(tmp_path: Path) -> None:
    app = create_app(_build_test_registry(tmp_path))
    with TestClient(app) as client:
        guest = client.post("/api/auth/guest").json()
        pid = guest["profile_id"]
        client.headers["X-Session-Token"] = guest["session_token"]

        set_resp = client.post(
            "/api/tab3/set-summary",
            json={
                "profile_id": pid,
                "cobb_max_deg": 28.0,
                "set_summary": {
                    "schema": "SetSummaryPayload",
                    "exercise": "Arm V-W",
                    "total_reps": 8,
                    "max_left_deg": 142.0,
                    "max_right_deg": 135.0,
                    "asymmetry_pct": 4.9,
                    "avg_sec_per_rep": 3.2,
                    "common_mistakes": [],
                    "waveform": [],
                },
            },
        )
        assert set_resp.status_code == 200
        saved = set_resp.json()
        assert saved["saved"]["exercise"] == "Arm V-W"
        assert saved["advisor"]["schema"] == "AdvisorPayload"

        qa_resp = client.post(
            "/api/advisor/qa",
            json={"question": "Có nên tập Yoga vặn xoắn sâu không?", "cobb_max_deg": 28.0},
        )
        assert qa_resp.status_code == 200
        qa = qa_resp.json()
        assert qa["query_safety"]["blocked"] is True
        assert "Chấn thương Chỉnh hình" in qa["advisor"]["advisor_summary_vi"]

        sum_resp = client.post(
            "/api/advisor/summarize",
            json={"source_tab": "tab1_gait", "payload": {"shd_norm": 0.08, "phd_norm": 0.03}},
        )
        assert sum_resp.status_code == 200
        assert sum_resp.json()["schema"] == "AdvisorPayload"


def test_websocket_tab3_coach_and_tab1_posture(tmp_path: Path) -> None:
    reg = _build_test_registry(tmp_path)
    app = create_app(reg)
    jpeg_bytes = _make_webcam_jpeg_bytes()

    with TestClient(app) as client:
        guest = client.post("/api/auth/guest").json()
        tok, pid = guest["session_token"], guest["profile_id"]
        with client.websocket_connect("/ws/tab3/coach") as ws:
            reg.store.save_screening_run(
                pid,
                "tab2_xray",
                {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 42.0},
            )
            ws.send_json(
                {
                    "type": "config",
                    "session_token": tok,
                    "exercise_id": 2,
                    "target_reps": 8,
                    "use_calibrator": True,
                }
            )
            ack_advisory = ws.receive_json()
            assert ack_advisory["type"] == "config_ack"
            assert ack_advisory["safety"]["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
            assert ack_advisory["safety"]["acknowledgement_required"] is True
            assert ack_advisory["safety"]["exercise_locked"] is False
            assert ack_advisory["baseline_badge"] == "Baseline v1 · Cross-View đang tối ưu"

            # Fresh guest without X-ray receives open non-advisory state
            open_guest = client.post("/api/auth/guest").json()
            ws.send_json(
                {
                    "type": "config",
                    "session_token": open_guest["session_token"],
                    "exercise_id": 2,
                    "target_reps": 8,
                    "use_calibrator": False,
                }
            )
            ack_open = ws.receive_json()
            assert ack_open["type"] == "config_ack"
            assert ack_open["safety"]["exercise_locked"] is False
            assert ack_open["use_calibrator"] is False

            ws.send_bytes(jpeg_bytes)
            frame = ws.receive_json()
            assert frame["type"] == "tab3_frame"
            assert frame["use_calibrator"] is False
            assert frame["quality_gate"]["accepted"] is True
            assert "left_elbow_deg" in frame["angles_deg"]
            assert isinstance(frame["checkpoints"], list) and len(frame["checkpoints"]) >= 1

            ws.send_json({"type": "finish_set"})
            summary_msg = ws.receive_json()
            assert summary_msg["type"] == "set_summary"
            assert summary_msg["set_summary"]["schema"] == "SetSummaryPayload"
            assert summary_msg["baseline_badge"] == "Baseline v1 · Cross-View đang tối ưu"

        with client.websocket_connect("/ws/tab1/posture") as ws1:
            ws1.send_json({"type": "config", "session_token": tok, "step": 2})
            ack1 = ws1.receive_json()
            assert ack1["type"] == "config_ack"
            assert ack1["step"] == 1
            assert ack1["fsm_state"] == "IDLE"
            ws1.send_json({"type": "score_gait"})
            assert ws1.receive_json()["gait_result"] is None

            ws1.send_bytes(jpeg_bytes)
            frame1 = ws1.receive_json()
            assert frame1["type"] == "tab1_frame"
            assert frame1["step"] == 1
            assert frame1["pose_frame"]["schema"] == "PoseFrameCOCO17"
            assert frame1["fsm"]["state"] == "STEP1_FRONTAL_HOLD"
            assert frame1["quality_gate"] == frame1["fsm"]["gate"]
            assert frame1["gait_buffer_frames"] == 0


def test_p0_privacy_hashing_ttl_logout_delete_ws_auth_and_upload_caps(tmp_path: Path) -> None:
    import sqlite3
    from datetime import datetime, timedelta, timezone

    reg = _build_test_registry(tmp_path)
    app = create_app(reg)
    with TestClient(app) as client:
        # 1. Guest/register/login store SHA-256 hash only + Cache-Control: private, no-store
        g_resp = client.post("/api/auth/guest")
        assert g_resp.status_code == 200
        assert "no-store" in g_resp.headers.get("cache-control", "")
        guest = g_resp.json()
        raw_tok = guest["session_token"]
        with sqlite3.connect(reg.store.db_path) as conn:
            stored = conn.execute("SELECT session_token, session_expires_at FROM users WHERE user_id = ?", (guest["user_id"],)).fetchone()
        assert stored is not None
        assert stored[0].startswith("sha256:")
        assert raw_tok not in stored[0]
        assert stored[1] is not None

        # 2. Register, logout revokes token, password login still works
        reg_resp = client.post(
            "/api/auth/register",
            headers={"X-Session-Token": raw_tok},
            json={"email": "p0@example.org", "password": "SafePassword123", "guest_profile_id": guest["profile_id"]},
        )
        assert reg_resp.status_code == 200
        assert "no-store" in reg_resp.headers.get("cache-control", "")
        user_tok = reg_resp.json()["session_token"]
        user_pid = reg_resp.json()["profile_id"]
        assert client.post("/api/auth/logout").status_code == 401
        out_resp = client.post("/api/auth/logout", headers={"X-Session-Token": user_tok})
        assert out_resp.status_code == 200 and out_resp.json()["logged_out"] is True
        assert "no-store" in out_resp.headers.get("cache-control", "")
        assert client.get("/api/profile", headers={"X-Session-Token": user_tok}).status_code == 401

        login_resp = client.post("/api/auth/login", json={"email": "p0@example.org", "password": "SafePassword123"})
        assert login_resp.status_code == 200
        assert "no-store" in login_resp.headers.get("cache-control", "")
        tok_a = login_resp.json()["session_token"]

        # 3. TTL expiry rejects session
        b = client.post("/api/auth/guest").json()
        tok_b, pid_b = b["session_token"], b["profile_id"]
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with sqlite3.connect(reg.store.db_path) as conn:
            conn.execute("UPDATE users SET session_expires_at = ? WHERE user_id = ?", (past, b["user_id"]))
        assert client.get("/api/profile", headers={"X-Session-Token": tok_b}).status_code == 401

        # 4. Locked endpoints reject missing/invalid token with 401
        assert client.post("/api/tab1/rear-bend", headers={"Content-Type": "image/jpeg"}, content=b"x").status_code == 401
        assert client.post("/api/advisor/summarize", json={"source_tab": "tab1_gait", "payload": {}}).status_code == 401
        assert client.post("/api/advisor/qa", json={"question": "test"}).status_code == 401

        # 5. Cross-account DELETE isolation: deleting A leaves C untouched
        c = client.post("/api/auth/guest").json()
        tok_c, pid_c = c["session_token"], c["profile_id"]
        reg.store.save_screening_run(user_pid, "tab2_xray", {"film_scope_status": "CHEST_INCOMPLETE", "cobb_max_deg": None})
        reg.store.save_workout_set(user_pid, {"exercise": "Arm V-W", "total_reps": 5})

        # 6. Server-authoritative /ws/tab3/coach refuses client tamper of CHEST_INCOMPLETE & requires auth
        with client.websocket_connect("/ws/tab3/coach") as ws:
            ws.send_json({"type": "config", "exercise_id": 2})
            err = ws.receive_json()
            assert err["type"] == "error" and err["code"] == "AUTH_REQUIRED"
            ws.send_json({"type": "config", "session_token": "bad-token", "exercise_id": 2})
            err2 = ws.receive_json()
            assert err2["type"] == "error" and err2["code"] == "AUTH_REQUIRED"
            # Client attempts to spoof FULL_SPINE_OK + cobb_deg=None over CHEST_INCOMPLETE in DB
            ws.send_json({
                "type": "config",
                "session_token": tok_a,
                "exercise_id": 2,
                "film_scope_status": "FULL_SPINE_OK",
                "cobb_deg": None,
                "advisory_acknowledged": True,
            })
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["safety"]["forward_blocked"] is True

        # 7. Server-authoritative /ws/tab1/posture rejects missing/invalid/revoked token
        with client.websocket_connect("/ws/tab1/posture") as ws1:
            ws1.send_json({"type": "config"})
            e1 = ws1.receive_json()
            assert e1["type"] == "error" and e1["code"] == "AUTH_REQUIRED"
            ws1.send_json({"type": "config", "session_token": user_tok})
            e2 = ws1.receive_json()
            assert e2["type"] == "error" and e2["code"] == "AUTH_REQUIRED"

        # 8. DELETE /api/profile erases A completely and leaves C untouched
        assert client.delete("/api/profile").status_code == 401
        del_resp = client.delete("/api/profile", headers={"X-Session-Token": tok_a})
        assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
        assert "no-store" in del_resp.headers.get("cache-control", "")
        assert client.get("/api/profile", headers={"X-Session-Token": tok_a}).status_code == 401
        with sqlite3.connect(reg.store.db_path) as conn:
            for tbl, col, val in (
                ("users", "user_id", reg_resp.json()["user_id"]),
                ("spine_profiles", "profile_id", user_pid),
                ("screening_runs", "profile_id", user_pid),
                ("workout_sets", "profile_id", user_pid),
            ):
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE {col} = ?", (val,)).fetchone()[0]
                assert cnt == 0
        assert client.get("/api/profile", headers={"X-Session-Token": tok_c}).json()["profile"]["profile_id"] == pid_c

        # 9. Upload size limits return 413
        c_headers = {"X-Session-Token": tok_c}
        assert client.post("/api/tab1/photo", headers=c_headers, data={"view_mode": "static_photo_rear"},
                           files={"file": ("big.jpg", b"a" * (10 * 1024 * 1024 + 1), "image/jpeg")}).status_code == 413
        assert client.post("/api/tab2/xray", headers=c_headers,
                           files={"file": ("big.png", b"a" * (15 * 1024 * 1024 + 1), "image/png")}).status_code == 413
        assert client.post("/api/tab1/clip", headers=c_headers,
                           files={"file": ("big.mp4", b"a" * (25 * 1024 * 1024 + 1), "video/mp4")}).status_code == 413


def test_academy_offline_content() -> None:
    from web.content_hub import get_portal_content

    academy = get_portal_content(force_offline=True)["academy"]
    assert [p["seconds"] for p in academy["breathing"]["phases"]] == [4, 2, 6]
    assert [(x["id"], x["name"]) for x in academy["exercises"]] == list(enumerate([
        "Arm Abduction", "Arm V-W", "Elevated Push-ups", "Leg Abduction", "Leg Lunge", "Squats"
    ], 1))
    for move in academy["exercises"]:
        assert move["focus"] and all(s in move["breath"].lower() for s in ("hít vào", "thở ra"))
    text = json.dumps(academy, ensure_ascii=False).lower()
    assert all(s in text for s in ("iap", "360°", "20°", "40°", "unverified", "xác nhận đã đọc"))
    assert "cảnh báo đỏ" not in text and "khóa tập luyện" not in text
    assert not re.search(r"(?<![^\W\d_])(?:cm|mm)\b|phác đồ điều trị|chẩn đoán ngang bằng|"
                         r"đầu tiên tại việt nam|chữa khỏi|thay thế bác sĩ", text)
    assert "chẩn đoán" not in text.replace("không thay thế chẩn đoán của bác sĩ", "")


def test_academy_media_pages(tmp_path: Path) -> None:
    from scripts.build_gh_pages import build_site
    from web.content_hub import get_portal_content

    site = tmp_path / "_site"
    build_site(site)
    academy = get_portal_content(force_offline=True)["academy"]
    bundled = json.loads((site / "api/content/portal.json").read_text(encoding="utf-8"))
    assert bundled["academy"] == json.loads(json.dumps(academy).replace('"/assets/', '"./assets/'))
    slots = [academy["observation"], academy["breathing"], *academy["screening"], *academy["exercises"]]
    assert [Path(s["media_url"]).stem for s in slots] == [
        "posture_levels", "breath_360", "tab1_step1_frontal", "tab1_step2_sagittal",
        "tab1_step3_bend90", "tab1_step4_gait", "arm_abduction", "arm_v_w",
        "elevated_push_ups", "leg_abduction", "leg_lunge", "squats",
    ]
    for slot in slots:
        assert slot["media_status"] == "BUILT_IN_VERIFIED" and slot["alt_vi"].strip()
        assert slot["media_type"] == "webm_loop"
        for key, suffix in [("media_url", ".webm"), ("poster_url", ".webp")]:
            url = slot[key]
            assert url.startswith("/assets/") and url.endswith(suffix) and ".." not in url
            asset = REPO_ROOT / "web/static" / url[1:]
            assert asset.stat().st_size and asset.read_bytes() == (site / url[1:]).read_bytes()
            if key == "poster_url":
                assert cv2.imread(str(asset)) is not None
            elif asset.parent.name == "academy_loops":
                assert asset.stat().st_size < 300_000
                video = cv2.VideoCapture(str(asset))
                try:
                    assert video.read()[0]
                    duration = video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)
                    assert duration == (12 if asset.stem == "breath_360" else 6)
                finally:
                    video.release()


def test_portal_content_and_news_offline_fallback(tmp_path: Path) -> None:
    app = create_app(_build_test_registry(tmp_path))
    with TestClient(app) as client:
        portal_resp = client.get("/api/content/portal")
        assert portal_resp.status_code == 200
        portal = portal_resp.json()
        assert portal["schema"] == "PortalContentPayload"
        assert len(portal["academy"]["exercises"]) == 6
        assert len(portal["articles"]) >= 5
        assert len(portal["research"]) == 6
        assert all("doi.org" in item["doi"] for item in portal["research"])
        assert len(portal["faqs"]) >= 4

        news_resp = client.get("/api/content/news", params={"offline": "true"})
        assert news_resp.status_code == 200
        news = news_resp.json()
        assert news["schema"] == "ScoliosisNewsPayload"
        assert news["source_type"] == "curated_offline_fallback"
        assert len(news["items"]) >= 3


def test_studio_plates_and_exercise_dispatch(tmp_path: Path) -> None:
    """Both builds render six view-only exercise scenes with the matching plates."""
    from scripts.build_gh_pages import build_site
    from web.content_hub import get_portal_content

    source = REPO_ROOT / "web/static"
    site = tmp_path / "pages"
    build_site(site)
    assert {p.name for p in (site / "assets/atlas").iterdir()} == {"credits.txt"}
    for study in ("assets/atlas_m8", "assets/monograph", "atlas-worker.js", "figure.js"):
        assert not (site / study).exists()
    moves = get_portal_content(force_offline=True)["academy"]["exercises"]
    exercises = ["ex1_arm_abduction", "ex2_arm_vw", "ex3_elevated_pushup",
                 "ex4_leg_abduction", "ex5_leg_lunge", "ex6_squat"]
    poses = ["pose_front", "pose_side", "pose_bend", "pose_gait"]
    plates = [*exercises, *poses, "breath_360", "spine_symmetry"]
    assert [m["id"] for m in moves] == list(range(1, 7))
    for root in (source, site):
        folder = root / "assets/mannequin_3d"
        assert {p.name for p in folder.glob("*.webp")} == {f"{n}_3d.webp" for n in plates}
        html = (root / "index.html").read_text(encoding="utf8")
        js = (root / "app.js").read_text(encoding="utf8")
        for name in plates:
            path = folder / f"{name}_3d.webp"
            assert path.read_bytes() == (source / "assets/mannequin_3d" / path.name).read_bytes()
            assert cv2.imread(str(path)).shape[:2] == (960, 720)
            assert f"{name}:" in js
        assert 'href="#exercises"' in html and 'href="#postures"' in html
        assert 'href="#training">Tập luyện' in html
        hero = html.split('class="daylight"', 1)[1].split("</section>", 1)[0]
        assert 'id="heroSpineTrigger"' in hero and 'class="day-actions"' not in hero
        assert 'class="axial-cta"' not in hero
        training = html.split('<dialog id="training"', 1)[1].split("</dialog>", 1)[0]
        for key in ("breath", "gym", "core", "balance"):
            assert training.count(f'data-style="{key}"') == 1
        for element in ("enterRoom", "trainingVideo", "trainingCoach", "academyBreath"):
            assert training.count(f'id="{element}"') == html.count(f'id="{element}"') == 1
        assert 'video.src = current.media_url' in js
        for index in (0, 1, 2, 5):
            poster = root / "assets/training" / f"{exercises[index]}.webp"
            assert poster.is_file()
            assert cv2.imread(str(poster), cv2.IMREAD_UNCHANGED).shape == (960, 720, 4)
        dialog = html.split('<dialog id="studio"', 1)[1].split("</dialog>", 1)[0]
        assert 'id="academyMoves"' in dialog and 'id="academySteps"' in dialog
        assert f"const art = {json.dumps(exercises)};" in js
        assert f"const poses = {json.dumps(poses)};" in js
        gallery = js.split("for (const move of data.exercises) {", 1)[1].split('$("#academySafety")', 1)[0]
        assert "const i = move.id - 1;" in gallery
        assert "scene.append(plate(art[i], move.title), caption)" in gallery
        assert "stage.append(scene)" in gallery and "move.focus" in gallery and "move.breath" in gallery
        assert "Tập bài này ngay" not in js and "dataset.exerciseId" not in gallery
        assert "openWorkspace(" not in gallery and "t3ExerciseSelect" not in gallery
        assert 'el("button"' not in gallery.split('const caption =', 1)[1]
        for name in plates:
            image = cv2.imread(str(folder / f"{name}_3d.webp"))
            assert abs(image[::959, ::719].astype(int) - [26, 14, 9]).max() <= 4
        prefix = "./assets/" if root == site else "/assets/"
        assert prefix + "mannequin_3d/" in js


def test_breath_360_video_loop_and_pages_bundle(tmp_path: Path) -> None:
    """Breathing 4-2-6 video matches 12.0s cycle, 3:4 framing, and Pages build cleanly."""
    from scripts.build_gh_pages import build_site

    source = REPO_ROOT / "web/static"
    site = tmp_path / "pages"
    build_site(site)

    src_webm = source / "assets/mannequin_3d/breath_360_3d.webm"
    site_webm = site / "assets/mannequin_3d/breath_360_3d.webm"
    assert src_webm.is_file() and site_webm.is_file()
    assert src_webm.read_bytes() == site_webm.read_bytes()
    assert 0 < src_webm.stat().st_size < 450_000
    core = Path("assets/training/core60v4")
    clips = {"01-dead-bug", "02-bird-dog", "03a-side-plank", "03b-side-plank",
             "04-bridge", "05-plank", "plank-level", "06-cat-cow",
             "07-pelvic-tilt", "08-childs-pose", "PoseBalance-Core-v4"}
    rehab = Path("assets/training/rehab60v1")
    rehab_clips = {
        "01-arm-abduction", "02-arm-vw", "03-elevated-pushup",
        "04-leg-abduction", "05-leg-lunge", "06-squat", "10-wall-slide",
    }
    gym = Path("assets/training/gym60v1")
    gym_clips = {
        "01-pushup", "02-goblet-squat", "03-dumbbell-row", "04-overhead-press",
        "05-dumbbell-rdl", "06-lateral-raise", "07a-dumbbell-lunge", "07b-dumbbell-lunge",
    }
    breath = Path("assets/training/breath60v1")
    breath_clips = {"01-breath-front", "02-breath-side"}
    assert set(site.rglob("*.mp4")) == (
        {site / core / f"{name}.mp4" for name in clips}
        | {site / rehab / f"{name}.mp4" for name in rehab_clips}
        | {site / gym / f"{name}.mp4" for name in gym_clips}
        | {site / breath / f"{name}.mp4" for name in breath_clips}
        | {site / "assets/atlas_m9/selfcheck-4step.mp4"}
    )
    for name in clips:
        rel = core / f"{name}.mp4"
        assert (site / rel).read_bytes() == (source / rel).read_bytes()
        if name != "PoseBalance-Core-v4":
            assert (site / rel.with_suffix(".webp")).is_file()
        cap = cv2.VideoCapture(str(site / rel))
        try:
            assert cap.isOpened()
            assert cap.get(cv2.CAP_PROP_FPS) == 60
            expected = {"01-dead-bug": 960, "02-bird-dog": 960, "03a-side-plank": 540,
                        "03b-side-plank": 540, "PoseBalance-Core-v4": 3960}
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == expected.get(name, 480)
        finally:
            cap.release()
    for name in rehab_clips:
        rel = rehab / f"{name}.mp4"
        assert (site / rel).read_bytes() == (source / rel).read_bytes()
        assert (site / rel.with_suffix(".webp")).is_file()
        cap = cv2.VideoCapture(str(site / rel))
        try:
            assert cap.isOpened()
            assert cap.get(cv2.CAP_PROP_FPS) == 60
            expected_frames = 480 if name in {"04-leg-abduction", "05-leg-lunge"} else 360
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == expected_frames
        finally:
            cap.release()
    for name in gym_clips:
        rel = gym / f"{name}.mp4"
        assert (site / rel).read_bytes() == (source / rel).read_bytes()
        assert (site / rel.with_suffix(".webp")).is_file()
        cap = cv2.VideoCapture(str(site / rel))
        try:
            assert cap.isOpened()
            assert cap.get(cv2.CAP_PROP_FPS) == 60
            expected_frames = 540 if name in {"07a-dumbbell-lunge", "07b-dumbbell-lunge"} else 480
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == expected_frames
        finally:
            cap.release()
    for name in breath_clips:
        rel = breath / f"{name}.mp4"
        assert (site / rel).read_bytes() == (source / rel).read_bytes()
        assert (site / rel.with_suffix(".webp")).is_file()
        cap = cv2.VideoCapture(str(site / rel))
        try:
            assert cap.isOpened()
            assert cap.get(cv2.CAP_PROP_FPS) == 60
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 720
            assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280
            assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 720
        finally:
            cap.release()

    cap = cv2.VideoCapture(str(src_webm))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 540
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 720
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert fps == pytest.approx(24.0)
        assert frame_count == 288
        assert frame_count / fps == pytest.approx(12.0)
        assert cap.read()[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        assert cap.read()[0]
    finally:
        cap.release()

    for root, prefix in [(source, "/assets/"), (site, "./assets/")]:
        js = (root / "app.js").read_text(encoding="utf-8")
        # The archived 12 s loop still ships, but the live guide and room
        # interpolate the same M9 plates from their phase clocks.
        mirror = (root / "coach-mirror.js").read_text(encoding="utf-8")
        room = (root / "breath-room.js").read_text(encoding="utf-8")
        assert "mannequin_3d/breath_360_3d.webm" not in js + mirror + room
        assert prefix + "atlas_m9/" in js
        assert "./assets/atlas_m9/breath-" in mirror
        assert "drawThorax" not in mirror and "bronchialPaths" not in mirror
        assert "breathVideo" in js and "avatar.preview" in room
        for view in ("front", "side"):
            frames = []
            for level in ("", "-1", "-2", "-3", "-4"):
                name = f"assets/atlas_m9/breath-{view}{level}.webp"
                data = (root / name).read_bytes()
                assert data == (source / name).read_bytes()
                image = cv2.imread(str(root / name), cv2.IMREAD_UNCHANGED)
                assert image.shape == (1152, 1536, 4)
                assert image[0, 0, 3] == 0
                frames.append(data)
            assert len(set(frames)) == 5
        assert "breathExpansionAt" in js
        assert "syncVideoToTime" in js
        assert "video.pause()" in js


def test_spine_3d_atlas_and_pages_bundle(tmp_path: Path) -> None:
    """Hero spine opens 3D detail studio covering C1-S5 and 68 T1-L5 landmarks."""
    from scripts.build_gh_pages import build_site

    source = REPO_ROOT / "web/static"
    site = tmp_path / "pages"
    build_site(site)

    src_js = source / "spine3d.js"
    site_js = site / "spine3d.js"
    assert src_js.is_file() and site_js.is_file()
    assert src_js.read_bytes() == site_js.read_bytes()
    assert 0 < src_js.stat().st_size < 50_000
    spine_src = src_js.read_text(encoding="utf-8")
    assert "http://" not in spine_src and "https://" not in spine_src
    for marker in ('"C1"', '"C7"', '"T1"', '"T12"', '"L1"', '"L5"', '"S1-S5"', "landmarks68"):
        assert marker in spine_src

    for root in (source, site):
        html = (root / "index.html").read_text(encoding="utf-8")
        js = (root / "app.js").read_text(encoding="utf-8")
        assert 'id="heroSpineTrigger"' in html and 'role="button"' in html
        hero_fig = html.split('id="heroSpineTrigger"', 1)[1].split("</figure>", 1)[0]
        assert "Vùng cổ" in hero_fig and "Vùng ngực" in hero_fig and "Vùng thắt lưng" in hero_fig
        dialog = html.split('<dialog id="studio"', 1)[1].split("</dialog>", 1)[0]
        assert 'id="spineGallery"' in dialog
        assert './spine3d.js' in js and "routeStudioHash" in js and "initHeroSpineTrigger" in js

def test_room_shoulder_quality_and_persistence():
    from web.breathing import ShoulderObserver
    from src.tab1_gait.gait_preprocessor import pose_frames_to_array

    model = ShoulderObserver()
    img = np.full((288, 384, 3), 120, np.uint8)
    xy = pose_frames_to_array([_make_pose_frame()])[0]
    assert model.update(img, None, 0) == "frame"
    assert model.update(img*0, xy, .2) == "light"
    assert [model.update(img, xy, i/5) for i in range(2,14)] == ["settle"]*11 + ["visible"]
    raised = xy.copy()
    raised[[5,6],1] -= .04
    assert [model.update(img, raised, i/5) for i in range(14,18)] == ["visible"]*3 + ["raised"]
    assert model.update(img, xy, 3.6) == "visible"
    assert model.update(img, xy, 7) == "settle"
    xy[5,2] = np.nan
    assert model.update(img, xy, 7.2) == "frame"


def test_room_motion_rejects_large_flow():
    from web.breathing import ShoulderObserver
    from src.tab1_gait.gait_preprocessor import pose_frames_to_array

    observer = ShoulderObserver()
    xy = pose_frames_to_array([_make_pose_frame()])[0]
    frame = np.random.default_rng(42).integers(60,210,(288,384,3),dtype=np.uint8)
    observer.update(frame, xy, 0)
    assert observer.update(np.roll(frame, 5, axis=1), xy, .2) == "moving"


def test_room_local_only_and_no_image_response(tmp_path):
    from starlette.websockets import WebSocketDisconnect
    app = create_app(_build_test_registry(tmp_path))
    path = "ws://127.0.0.1/ws/academy/shoulders"
    with TestClient(app, client=("127.0.0.1", 12345)) as client:
        with pytest.raises(WebSocketDisconnect) as denied:
            with client.websocket_connect(path, headers={"origin":"http://example.org"}):
                pass
        assert denied.value.code == 1008
        with client.websocket_connect(path, headers={"origin":"http://127.0.0.1"}) as ws:
            ws.send_bytes(bytes([128]) * (384*288*4))
            result = ws.receive_json()
            assert set(result) == {"cue", "rig"} and result["cue"] == "settle"
            assert result["rig"] == [[.5,.14],[.6,.28],[.4,.28],[.66,.36],[.34,.36],[.7,.44],[.3,.44]]
            ws.send_bytes(b"invalid")
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1003
