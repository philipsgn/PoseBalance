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

    # Force fallback model path with A2 calibration config -> must NOT apply 0.7741 to wrong model hash!
    monkeypatch.setenv("POSEBALANCE_TAB1_ONNX", str(FALLBACK_PATH.resolve()))
    reg_fb = ModelRegistry(db_path=tmp_path / "pb_fb.db")
    fb_temp, fb_thr, fb_sha = reg_fb._resolve_tab1_binding()
    assert fb_temp == 1.0
    assert fb_thr == pytest.approx(GaitClassifierOnnx.LEGACY_FALLBACK_VAL_SPEC90_THRESHOLD, abs=1e-12)
    assert fb_sha is None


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
