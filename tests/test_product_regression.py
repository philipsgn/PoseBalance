"""Deterministic product regression tests across Tab 1, Tab 2, Tab 3, Advisor fallback, and PDF export."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.advisor.advisor_worker import AsyncAdvisorWorker
from src.tab1_gait import PostureScreeningFSM
from src.tab2_xray import XRayLandmarkOnnx
from src.tab3_coach import AngleCalibratorOnnx
from tests.test_tab1_rules import image as _make_noisy_frame, make_pose
from tests.test_web_api import (
    _FakePoseExtractor,
    _curved_68_landmarks_norm,
    _make_webcam_jpeg_bytes,
    _make_xray_png_with_pii_bytes,
)
from web import routes_ws
from web.app import create_app
from web.model_registry import ModelRegistry, REPO_ROOT


def _advance_fsm_to_step3() -> tuple[PostureScreeningFSM, np.ndarray]:
    fsm = PostureScreeningFSM()
    im = _make_noisy_frame()
    frontal = make_pose()
    rear = make_pose(rear=True)
    for t in np.arange(0.0, 3.01, 0.25):
        out = fsm.step(frontal, im, timestamp=float(t))
    assert out["state"] == "STEP2_REAR_HOLD"
    for t in np.arange(4.8, 7.81, 0.25):
        out = fsm.step(rear, im, timestamp=float(t))
    assert out["state"] == "STEP3_SIDE_90_HOLD"
    return fsm, im


def test_regression_flow1_side_profile_and_moderate_bend() -> None:
    """Flow 1: Side-profile rejects frontal orientation and bend accepts only 70-115 deg."""
    fsm, im = _advance_fsm_to_step3()
    frontal = make_pose()
    assert fsm.step(frontal, im, timestamp=9.6)["hold_status"] == "ALIGN"
    assert fsm.state.value == "STEP3_SIDE_90_HOLD"

    side = make_pose(side=True)
    for t in np.arange(10.0, 13.01, 0.25):
        side_done = fsm.step(side, im, timestamp=float(t))
    assert side_done["completed_step"] == 3
    assert side_done["state"] == "STEP4_SIDE_BEND_90"
    assert side_done["posture_outputs"][2]["craniovertebral_angle_deg"] > 0

    # Standing upright during Step 4 bend must be rejected back to ALIGN.
    assert fsm.step(side, im, timestamp=14.8)["hold_status"] == "ALIGN"
    assert fsm.state.value == "STEP4_SIDE_BEND_90"

    bend = make_pose(side=True, bend=True)
    for t in np.arange(15.2, 18.21, 0.25):
        bend_done = fsm.step(bend, im, timestamp=float(t))
    assert bend_done["completed_step"] == 4
    assert bend_done["state"] == "READY_FOR_STEP5"
    assert 70.0 <= bend_done["posture_outputs"][3]["side_forward_bend_angle_deg"] <= 115.0


def test_regression_flow2_stationary_step5_skip_gait_and_pdf(monkeypatch, tmp_path: Path) -> None:
    """Flow 2: Stationary user at Step 5 stays blocked, skip_gait persists posture + exports valid PDF."""
    samples = (
        [make_pose()] * 19
        + [make_pose(rear=True)] * 19
        + [make_pose(side=True)] * 19
        + [make_pose(side=True, bend=True)] * 24
        + [make_pose()] * 126
    )

    class _SeqRunner:
        def process_frame(self, _img: np.ndarray, frame_index: int = 0, timestamp_ms: float = 0.0) -> dict[str, Any]:
            idx = min(frame_index, len(samples) - 1)
            return {**samples[idx], "timestamp_ms": timestamp_ms}

        def close(self) -> None:
            return None

    class _NoCallGait:
        def predict_clip(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("ST-GCN-lite must NOT score stationary Step 5 frames")

    xy, conf = _curved_68_landmarks_norm()
    reg = ModelRegistry(
        db_path=tmp_path / "flow2.db",
        xray_model=XRayLandmarkOnnx(infer_callable=lambda _img: (xy, conf)),
        calibrator_model=AngleCalibratorOnnx(infer_callable=lambda seq: np.zeros((seq.shape[0], 9), dtype=np.float32)),
        static_pose_extractor=_FakePoseExtractor(),
        video_pose_factory=_SeqRunner,
        gait_model=_NoCallGait(),
    )
    app = create_app(reg)
    jpeg_bytes = _make_webcam_jpeg_bytes()
    decoded_frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    current_ns = 0

    def _decode_and_tick(_raw: bytes) -> np.ndarray:
        nonlocal current_ns
        current_ns += 250_000_000
        return decoded_frame

    monkeypatch.setattr(routes_ws, "_decode_jpeg_bytes", _decode_and_tick)
    monkeypatch.setattr(routes_ws, "perf_counter_ns", lambda: current_ns)
    generated_pdf: Path | None = None
    try:
        with TestClient(app) as client:
            guest = client.post("/api/auth/guest").json()
            pid = guest["profile_id"]
            token = guest["session_token"]

            with client.websocket_connect("/ws/tab1/posture") as ws:
                ws.send_json({"type": "config", "session_token": token})
                ws.receive_json()

                armed = False
                no_motion_seen = False
                for i in range(len(samples)):
                    ws.send_bytes(jpeg_bytes)
                    msg = ws.receive_json()
                    if msg["fsm"].get("gait_ready") and not armed:
                        ws.send_json({"type": "start_gait"})
                        ack = ws.receive_json()
                        assert ack["gait_motion_status"] == "COLLECTING"
                        armed = True
                    if msg.get("gait_motion_status") == "NO_WALKING_MOTION":
                        no_motion_seen = True
                        assert msg["gait_result"] is None
                        break
                    if armed and msg["gait_buffer_frames"] >= 120 and i > 80:
                        no_motion_seen = no_motion_seen or (msg.get("gait_motion_status") == "NO_WALKING_MOTION")

                assert armed is True
                assert no_motion_seen is True

                ws.send_json({"type": "skip_gait"})
                skip_ack = ws.receive_json()
                assert skip_ack["gait_result"] == {"gait_status": "SKIPPED_SPACE", "predicted_class": None}
                assert skip_ack["saved"]["profile_id"] == pid

            pdf_resp = client.get(
                "/api/profile/report.pdf",
                params={"profile_id": pid},
                headers={"X-Session-Token": token},
            )
            assert pdf_resp.status_code == 200
            assert pdf_resp.headers["content-type"].startswith("application/pdf")
            assert pdf_resp.content.startswith(b"%PDF-")
            generated_pdf = REPO_ROOT / "exports" / "reports" / f"spine_profile_{pid}.pdf"
    finally:
        if generated_pdf is not None and generated_pdf.exists():
            generated_pdf.unlink(missing_ok=True)


def test_regression_flow3_advisor_fallback_and_worker_canvas_fallback(monkeypatch) -> None:
    """Flow 3: Advisor falls back deterministically when offline/erroring, and app.js keeps worker canvas fallback."""
    monkeypatch.setenv("GEMINI_API_KEY", "invalid-offline-test-key")
    monkeypatch.setattr("src.advisor.advisor_worker._call_gemini_sync", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("offline")))

    async def _run() -> dict[str, Any]:
        worker = AsyncAdvisorWorker(timeout_s=0.5)
        await worker.start()
        try:
            return await worker.submit("tab3_coach", {"cobb_max_deg": 31.0, "total_reps": 5})
        finally:
            await worker.stop()

    advice = asyncio.run(_run())
    assert advice["schema"] == "AdvisorPayload"
    assert advice["used_template_fallback"] is True
    assert "không thay thế" in advice["disclaimer_vi"].lower()

    app_js = (REPO_ROOT / "web" / "static" / "app.js").read_text("utf-8")
    assert "createWebcamJpegCapture" in app_js
    assert "worker_runtime_error" in app_js


def test_regression_flow4_cobb_boundaries_and_yoga_safety_qa(tmp_path: Path) -> None:
    """Flow 4: Tab 3 shows neutral referral advisory + uncertainty at Cobb >= 20 deg without AI lockout, blocks CHEST_INCOMPLETE & Yoga twists."""
    xy, conf = _curved_68_landmarks_norm()
    reg = ModelRegistry(
        db_path=tmp_path / "flow4.db",
        xray_model=XRayLandmarkOnnx(infer_callable=lambda _img: (xy, conf)),
        calibrator_model=AngleCalibratorOnnx(infer_callable=lambda seq: np.zeros((seq.shape[0], 9), dtype=np.float32)),
        static_pose_extractor=_FakePoseExtractor(),
        video_pose_factory=_FakePoseExtractor,
    )
    app = create_app(reg)
    jpeg_bytes = _make_webcam_jpeg_bytes()

    with TestClient(app) as client:
        guest = client.post("/api/auth/guest").json()
        tok = guest["session_token"]
        pid = guest["profile_id"]
        with client.websocket_connect("/ws/tab3/coach") as ws:
            reg.store.save_screening_run(
                pid,
                "tab2_xray",
                {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 32.0, "cobb_uncertainty_deg": 5.4},
            )
            ws.send_json({"type": "config", "session_token": tok, "exercise_id": 2, "target_reps": 8, "use_calibrator": True})
            warn_ack = ws.receive_json()
            assert warn_ack["safety"]["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
            assert warn_ack["safety"]["advisory_tone"] == "neutral"
            assert warn_ack["safety"]["acknowledgement_required"] is True
            assert warn_ack["safety"]["cobb_uncertainty_deg"] == 5.4
            assert warn_ack["safety"]["exercise_locked"] is False
            assert warn_ack["safety"]["warning_banner"] is None

            reg.store.save_screening_run(
                pid,
                "tab2_xray",
                {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 40.0},
            )
            ws.send_json({"type": "config", "session_token": tok, "exercise_id": 2, "target_reps": 8, "use_calibrator": True})
            high_ack = ws.receive_json()
            assert high_ack["safety"]["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
            assert high_ack["safety"]["acknowledgement_required"] is True
            assert high_ack["safety"]["exercise_locked"] is False

            reg.store.save_screening_run(
                pid,
                "tab2_xray",
                {"film_scope_status": "CHEST_INCOMPLETE", "cobb_max_deg": None},
            )
            ws.send_json({"type": "config", "session_token": tok, "exercise_id": 2, "target_reps": 8, "use_calibrator": True})
            chest_ack = ws.receive_json()
            assert chest_ack["safety"]["forward_blocked"] is True

            ws.send_bytes(jpeg_bytes)
            frame = ws.receive_json()
            assert frame["type"] == "tab3_frame"
            assert frame["coach"]["exercise_locked"] is False
            assert frame["coach"]["forward_blocked"] is True
            assert frame["coach"]["total_reps"] == 0

        qa_resp = client.post(
            "/api/advisor/qa",
            headers={"X-Session-Token": tok},
            json={"question": "Bị vẹo 32 độ có nên tập Yoga vặn xoắn cột sống không?", "cobb_max_deg": 32.0},
        )
        assert qa_resp.status_code == 200
        qa = qa_resp.json()
        assert qa["query_safety"]["blocked"] is True
        assert "Chấn thương Chỉnh hình" in qa["advisor"]["advisor_summary_vi"]


def test_regression_flow5_xray_full_vs_chest_incomplete_and_pii_isolation(tmp_path: Path) -> None:
    """Flow 5: Full-spine X-ray auto-redacts PII + forwards Tab 3 without DB preview bloat; CHEST_INCOMPLETE blocks Tab 3."""
    xy_full, conf_full = _curved_68_landmarks_norm()
    reg_full = ModelRegistry(
        db_path=tmp_path / "flow5_full.db",
        xray_model=XRayLandmarkOnnx(infer_callable=lambda _img: (xy_full, conf_full)),
        calibrator_model=AngleCalibratorOnnx(infer_callable=lambda seq: np.zeros((seq.shape[0], 9), dtype=np.float32)),
        static_pose_extractor=_FakePoseExtractor(),
        video_pose_factory=_FakePoseExtractor,
    )
    with TestClient(create_app(reg_full)) as client:
        guest = client.post("/api/auth/guest").json()
        client.headers["X-Session-Token"] = guest["session_token"]
        pid = guest["profile_id"]
        res = client.post(
            "/api/tab2/xray",
            data={"apply_clahe": "true", "apply_pii_redaction": "true", "manual_boxes": "[]", "profile_id": pid},
            files={"file": ("ap_full.png", _make_xray_png_with_pii_bytes(), "image/png")},
        )
        assert res.status_code == 200
        full_data = res.json()
        assert full_data["pii_redaction_applied"] is True
        assert full_data["film_scope_status"] == "FULL_SPINE_OK"
        assert full_data["forward_to_tab3"] is True
        stored = [r for r in reg_full.store.get_profile_bundle(pid)["screening_runs"] if r["tab"] == "tab2_xray"][0]["payload"]
        assert "redacted_preview_data_url" not in stored
        assert "landmarks_norm" not in stored

    # Simulate an incomplete chest film where only the top 4 vertebrae pass confidence >= 0.70.
    conf_chest = np.full((68,), 0.10, dtype=np.float32)
    conf_chest[:16] = 0.95
    reg_chest = ModelRegistry(
        db_path=tmp_path / "flow5_chest.db",
        xray_model=XRayLandmarkOnnx(infer_callable=lambda _img: (xy_full, conf_chest)),
        calibrator_model=AngleCalibratorOnnx(infer_callable=lambda seq: np.zeros((seq.shape[0], 9), dtype=np.float32)),
        static_pose_extractor=_FakePoseExtractor(),
        video_pose_factory=_FakePoseExtractor,
    )
    with TestClient(create_app(reg_chest)) as client:
        guest = client.post("/api/auth/guest").json()
        client.headers["X-Session-Token"] = guest["session_token"]
        pid2 = guest["profile_id"]
        res2 = client.post(
            "/api/tab2/xray",
            data={"apply_clahe": "true", "apply_pii_redaction": "true", "manual_boxes": "[]", "profile_id": pid2},
            files={"file": ("chest_only.png", _make_xray_png_with_pii_bytes(), "image/png")},
        )
        assert res2.status_code == 200
        chest_data = res2.json()
        assert chest_data["film_scope_status"] == "CHEST_INCOMPLETE"
        assert chest_data["forward_to_tab3"] is False
        assert "toàn trục" in str(chest_data.get("user_prompt_vi", "")).lower()
