"""Tests for Phase 8 A2 Tab 1 versioned model, hash/T/threshold binding, and fallback safety."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from src.tab1_gait.gait_inference import GaitClassifierOnnx
from web.model_registry import ModelRegistry, resolve_baseline_v1_paths

A2_PATH = Path("models/tab1_gait_a2_p8_v1.onnx")
FALLBACK_PATH = Path("models/tab1_gait.onnx")
CALIB_PATH = Path("splits/tab1_calibration_config.json")
A2_EXPECTED_SHA = "253f04be3256ca0da93e3d768236f34230056a1c79267ef3db55a8f83b14c92f"
A2_EXPECTED_THR = 0.7740661849134934


def test_versioned_a2_and_fallback_models_both_exist_and_differ():
    assert A2_PATH.is_file()
    assert FALLBACK_PATH.is_file()
    a2_sha = sha256(A2_PATH.read_bytes()).hexdigest().lower()
    fb_sha = sha256(FALLBACK_PATH.read_bytes()).hexdigest().lower()
    assert a2_sha == A2_EXPECTED_SHA
    assert fb_sha != a2_sha


def test_calibration_config_binds_a2_sha_t1_and_val_refit_threshold():
    cfg = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    assert cfg["promotion_passed"] is True
    assert cfg["model_sha256"].lower() == A2_EXPECTED_SHA
    assert cfg["temperature"] == 1.0
    assert cfg["offset"] == 0.0
    assert cfg["positive_vs_rest_threshold"] == pytest.approx(A2_EXPECTED_THR, abs=1e-12)
    assert cfg["threshold_rejected_oof"] == pytest.approx(0.3972, abs=1e-6)
    assert "T=3.5" in cfg["disclosure"]


def test_gait_classifier_rejects_mismatched_sha256():
    class DummySession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return []

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        GaitClassifierOnnx(
            model_path=FALLBACK_PATH,
            inference_session_cls=DummySession,
            positive_vs_rest_threshold=A2_EXPECTED_THR,
            expected_model_sha256=A2_EXPECTED_SHA,
        )


def test_model_registry_resolves_a2_binding_and_falls_back_on_hash_mismatch(monkeypatch, tmp_path):
    monkeypatch.delenv("POSEBALANCE_TAB1_ONNX", raising=False)
    monkeypatch.delenv("POSEBALANCE_TAB1_CALIB_JSON", raising=False)
    paths = resolve_baseline_v1_paths()
    assert paths["tab1_gait"].name == "tab1_gait_a2_p8_v1.onnx"

    reg = ModelRegistry(db_path=tmp_path / "pb.db")
    temp, thr, expected_sha = reg._resolve_tab1_binding()
    assert temp == 1.0
    assert thr == pytest.approx(A2_EXPECTED_THR, abs=1e-12)
    assert expected_sha == A2_EXPECTED_SHA

    # Force known legacy fallback model path with A2 calibration config -> uses legacy fallback threshold + legacy SHA!
    monkeypatch.setenv("POSEBALANCE_TAB1_ONNX", str(FALLBACK_PATH.resolve()))
    reg_fb = ModelRegistry(db_path=tmp_path / "pb_fb.db")
    fb_temp, fb_thr, fb_sha = reg_fb._resolve_tab1_binding()
    assert fb_temp == 1.0
    assert fb_thr == pytest.approx(GaitClassifierOnnx.LEGACY_FALLBACK_VAL_SPEC90_THRESHOLD, abs=1e-12)
    assert fb_sha == "43abec0afc61a0a16a87d57b43dd1aba3da54a973f1992762d0b0834e0c7a500"

    # Unregistered ONNX SHA must fail closed (raise ValueError) instead of silent fallback.
    unknown = tmp_path / "unknown.onnx"
    unknown.write_bytes(b"unregistered-tab1-weights")
    monkeypatch.setenv("POSEBALANCE_TAB1_ONNX", str(unknown))
    reg_unk = ModelRegistry(db_path=tmp_path / "pb_unk.db")
    with pytest.raises(ValueError, match="Unregistered Tab 1 ONNX SHA-256"):
        reg_unk._resolve_tab1_binding()


def test_tab1_abstention_is_fail_closed_across_inference_reconciliation_and_pdf(tmp_path):
    from src.advisor.pdf_report import generate_vietnamese_pdf
    from src.advisor.reconciliation import build_spine_profile_payload

    class LowConfidenceSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            class Inp:
                name = "skeleton"

            return [Inp()]

        def run(self, _out, _feed):
            # Nearly uniform logits -> accepted=False, raw Positive prob ~ 0.34
            return [np.array([[0.0, 0.0, 0.05]], dtype=np.float32)]

    clf = GaitClassifierOnnx(
        model_path=A2_PATH,
        inference_session_cls=LowConfidenceSession,
        positive_vs_rest_threshold=A2_EXPECTED_THR,
        expected_model_sha256=A2_EXPECTED_SHA,
    )
    out = clf.predict(np.zeros((1, 3, 120, 17), dtype=np.float32))
    assert out["selective_prediction"]["accepted"] is False
    assert out["predicted_class"] is None
    assert out["positive_probability"] is None
    assert out["screening_signal"] is None
    assert out["screening_signal_vi"] is None
    assert "quay lại" in out["user_prompt_vi"]

    # Simulate stale payload carrying positive_probability alongside accepted=False.
    raw_stale = {
        **out,
        "positive_probability": 0.34,
        "gait_status": "ABSTAINED",
        "mean_shd_norm": 0.02,
        "mean_phd_norm": 0.01,
        "mean_trunk_tilt_deg": 1.5,
    }
    profile = build_spine_profile_payload("abstain-check", tab1_screening=raw_stale)
    t1 = profile["tab1_screening"]
    assert t1["gait_status"] == "ABSTAINED"
    assert t1["gait_class"] is None
    assert "positive_probability" not in t1
    assert "screening_signal" not in t1

    pdf_path = generate_vietnamese_pdf({"profile_id": "abstain-check", "tab1_screening": t1}, output_path=tmp_path / "abstain.pdf")
    assert pdf_path.read_bytes().startswith(b"%PDF")


def test_ws_tab3_pauses_rep_counting_until_advisory_acknowledged(tmp_path):
    from fastapi.testclient import TestClient
    from tests.test_web_api import _build_test_registry, _make_webcam_jpeg_bytes
    from web.app import create_app

    reg = _build_test_registry(tmp_path)
    jpeg_bytes = _make_webcam_jpeg_bytes()
    with TestClient(create_app(reg)) as client, client.websocket_connect("/ws/tab3/coach") as ws:
        guest = client.post("/api/auth/guest").json()
        tok, pid = guest["session_token"], guest["profile_id"]
        reg.store.save_screening_run(pid, "tab2_xray", {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 32.0})
        ws.send_json({"type": "config", "session_token": tok, "exercise_id": 2, "target_reps": 8, "use_calibrator": False})
        ack = ws.receive_json()
        assert ack["safety"]["acknowledgement_required"] is True
        assert ack["safety"]["exercise_locked"] is False
        assert ack["safety"]["advisory_acknowledged"] is False
        assert ack["safety"]["coaching_paused_for_ack"] is True

        ws.send_bytes(jpeg_bytes)
        paused_frame = ws.receive_json()
        assert paused_frame["type"] == "tab3_frame"
        assert paused_frame["coaching_paused_for_ack"] is True
        assert paused_frame["coach"]["fsm_state"] == "AWAITING_ACK"
        assert paused_frame["coach"]["total_reps"] == 0

        ws.send_json({"type": "acknowledge_advisory", "acknowledged": True})
        ack_done = ws.receive_json()
        assert ack_done["type"] == "advisory_ack"
        assert ack_done["safety"]["advisory_acknowledged"] is True
        assert ack_done["safety"]["coaching_paused_for_ack"] is False

        ws.send_bytes(jpeg_bytes)
        live_frame = ws.receive_json()
        assert live_frame["type"] == "tab3_frame"
        assert live_frame["coach"]["fsm_state"] != "AWAITING_ACK"
        assert "left_elbow_deg" in live_frame["angles_deg"]


def test_gait_classifier_uses_bound_threshold_for_binary_signal():
    class FixedLogitsSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            class Inp:
                name = "skeleton"

            return [Inp()]

        def run(self, _out, _feed):
            # Softmax gives Positive ~ 0.65 (above old 0.3656, below A2 0.7741)
            return [np.array([[0.0, 0.0, 1.31]], dtype=np.float32)]

    clf = GaitClassifierOnnx(
        model_path=A2_PATH,
        inference_session_cls=FixedLogitsSession,
        positive_vs_rest_threshold=A2_EXPECTED_THR,
        expected_model_sha256=A2_EXPECTED_SHA,
    )
    out = clf.predict(np.zeros((1, 3, 120, 17), dtype=np.float32))
    assert out["positive_vs_rest_threshold"] == pytest.approx(A2_EXPECTED_THR, abs=1e-12)
    assert out["screening_signal"] == "NO_SIGNAL"
    assert "0.52" in out["disclaimer"]


def test_ws_tab3_strict_boolean_advisory_ack_rejects_strings_and_missing_fields(tmp_path):
    from fastapi.testclient import TestClient
    from tests.test_web_api import _build_test_registry, _make_webcam_jpeg_bytes
    from web.app import create_app

    reg = _build_test_registry(tmp_path)
    jpeg_bytes = _make_webcam_jpeg_bytes()
    with TestClient(create_app(reg)) as client, client.websocket_connect("/ws/tab3/coach") as ws:
        guest = client.post("/api/auth/guest").json()
        tok, pid = guest["session_token"], guest["profile_id"]
        reg.store.save_screening_run(pid, "tab2_xray", {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 42.0})
        # String "false" must NOT be coerced with bool("false") == True.
        ws.send_json(
            {
                "type": "config",
                "session_token": tok,
                "exercise_id": 2,
                "target_reps": 8,
                "use_calibrator": False,
                "advisory_acknowledged": "false",
            }
        )
        ack = ws.receive_json()
        assert ack["safety"]["advisory_acknowledged"] is False
        assert ack["safety"]["coaching_paused_for_ack"] is True

        ws.send_bytes(jpeg_bytes)
        paused_frame = ws.receive_json()
        assert paused_frame["coaching_paused_for_ack"] is True
        assert paused_frame["coach"]["fsm_state"] == "AWAITING_ACK"
        assert paused_frame["coach"]["total_reps"] == 0

        # Missing "acknowledged" field must stay paused.
        ws.send_json({"type": "acknowledge_advisory"})
        missing_ack = ws.receive_json()
        assert missing_ack["type"] == "advisory_ack"
        assert missing_ack["safety"]["advisory_acknowledged"] is False
        assert missing_ack["safety"]["coaching_paused_for_ack"] is True

        # Non-boolean string "true" must stay paused.
        ws.send_json({"type": "acknowledge_advisory", "acknowledged": "true"})
        str_ack = ws.receive_json()
        assert str_ack["safety"]["advisory_acknowledged"] is False
        assert str_ack["safety"]["coaching_paused_for_ack"] is True

        # Explicit boolean True unpauses coaching.
        ws.send_json({"type": "acknowledge_advisory", "acknowledged": True})
        valid_ack = ws.receive_json()
        assert valid_ack["safety"]["advisory_acknowledged"] is True
        assert valid_ack["safety"]["coaching_paused_for_ack"] is False

        ws.send_bytes(jpeg_bytes)
        live_frame = ws.receive_json()
        assert live_frame["type"] == "tab3_frame"
        assert live_frame.get("coaching_paused_for_ack", False) is False
        assert live_frame["coach"]["fsm_state"] != "AWAITING_ACK"
        assert "left_elbow_deg" in live_frame["angles_deg"]


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"promotion_passed": False, "model_sha256": A2_EXPECTED_SHA, "temperature": 1.0, "positive_vs_rest_threshold": A2_EXPECTED_THR},
        {"promotion_passed": True, "model_sha256": A2_EXPECTED_SHA, "temperature": 1.0, "positive_vs_rest_threshold": "NaN"},
        {"promotion_passed": True, "model_sha256": A2_EXPECTED_SHA, "temperature": 1.0, "positive_vs_rest_threshold": float("nan")},
        {"promotion_passed": True, "model_sha256": A2_EXPECTED_SHA, "temperature": 1.0},
        {"promotion_passed": True, "model_sha256": A2_EXPECTED_SHA, "temperature": True, "positive_vs_rest_threshold": A2_EXPECTED_THR},
    ],
)
def test_model_registry_fails_closed_for_a2_with_invalid_config(monkeypatch, tmp_path, bad_cfg):
    cfg_path = tmp_path / "bad_calib.json"
    cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    monkeypatch.setenv("POSEBALANCE_TAB1_ONNX", str(A2_PATH.resolve()))
    monkeypatch.setenv("POSEBALANCE_TAB1_CALIB_JSON", str(cfg_path))
    reg = ModelRegistry(db_path=tmp_path / "pb_bad.db")
    with pytest.raises(ValueError, match="Invalid Tab 1 calibration config for non-legacy ONNX SHA-256"):
        reg._resolve_tab1_binding()
