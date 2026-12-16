"""Tests for Direction 1 AI Reliability, Calibration, and Explainability upgrades."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scripts.evaluate_tab2_risk_coverage import _spearman_corr, _tie_aurc
from src.tab1_gait.gait_inference import GaitClassifierOnnx
from src.tab2_xray.cobb_solver import VERTEBRA_NAMES, compute_cobb_output
from src.tab2_xray.landmark_inference import analyze_xray
from src.tab3_coach import (
    AngleCalibratorOnnx,
    ExerciseCoach,
    Ft1CheckpointOnnx,
    Ft1WebCoachAdapter,
    build_calibrator_window,
)
from web.app import create_app
from web.model_registry import ModelRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
TAB1_CFG = REPO_ROOT / "splits/tab1_calibration_config.json"
TAB1_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab1_calibration_report.json"
TAB2_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json"
TAB3_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab3_ft1_coldstart_audit.json"


def test_calibrator_window_edge_vs_zero_padding() -> None:
    angles = np.array([[170.0, 170.0, 20.0, 20.0, 172.0, 172.0, 171.0, 171.0, 5.0]], dtype=np.float32)
    confs = np.ones_like(angles)

    w_zero = build_calibrator_window(angles, confs, exercise_id=6, window_size=21, pad_mode="zero")
    w_edge = build_calibrator_window(angles, confs, exercise_id=6, window_size=21, pad_mode="edge")

    assert w_zero.shape == (1, 21, 24)
    assert np.allclose(w_zero[0, :20, :18], 0.0)
    assert np.allclose(w_zero[0, :20, 18 + 5], 1.0)
    assert np.allclose(w_edge[0, :20, :9], w_edge[0, 20, :9])
    assert np.allclose(w_edge[0, :20, 9:18], 1.0)
    assert np.allclose(w_zero[0, 20], w_edge[0, 20])

    # Full history produces identical tensors under both pad modes
    full_a = np.tile(angles, (21, 1))
    full_c = np.ones_like(full_a)
    assert np.allclose(
        build_calibrator_window(full_a, full_c, 6, pad_mode="zero"),
        build_calibrator_window(full_a, full_c, 6, pad_mode="edge"),
    )
    with pytest.raises(ValueError, match="pad_mode"):
        build_calibrator_window(angles, confs, 6, pad_mode="reflect")


def test_ft1_web_coach_adapter_pixel_checkpoint_and_edge_padding() -> None:
    class _GeomSession:
        def __init__(self, angle_stream: list[np.ndarray]) -> None:
            self._stream = list(angle_stream)
            self._idx = 0

        def run(self, _outputs, feed):
            pose = np.asarray(feed["pose"], dtype=np.float32)
            out = np.tile(self._stream[min(self._idx, len(self._stream) - 1)], (len(pose), 1))
            self._idx += 1
            return [out]

    class _ResidSession:
        def __init__(self) -> None:
            self.windows: list[np.ndarray] = []

        def run(self, _outputs, feed):
            w = np.asarray(feed["input"], dtype=np.float32)
            self.windows.append(w.copy())
            # Residual intentionally creates huge asymmetric knee error (-40, +40) at peak if integrated used alone
            res = np.zeros((len(w), 9), dtype=np.float32)
            res[:, 6] = -36.0
            res[:, 7] = 36.0
            return [res]

    # Symmetric clean squat in pixel space: knees go 176 -> 82 -> 176 uniformly
    seq = [np.array([170, 170, 20, 20, 170, 170, float(k), float(k), 10.0], dtype=np.float32) for k in (176, 130, 82, 82, 130, 176)]
    geom = _GeomSession(seq)
    resid = _ResidSession()
    adapter = Ft1WebCoachAdapter(geom, resid, exercise_id=6, dimensions=(640, 480), pad_mode="edge")

    dummy_pose = np.ones((17, 3), dtype=np.float32) * 0.5
    out = {}
    for _ in seq:
        _, _, out = adapter.update(dummy_pose, use_calibrator=True, dimensions=(640, 480))

    # First tick had edge-padded angles (non-zero left padding)
    assert np.any(resid.windows[0][0, :20, :9] > 0.0)
    # Integrated knees at bottom were (82 - 18=64, 82 + 18=100 -> diff 36 >= 22 FAIL),
    # whereas FT-1 Checkpoint 2 enforces pixel-only symmetry (diff=0 < 22 PASS)!
    assert adapter.coach.total_reps == 1
    assert out["checkpoints"][1]["status"] == "GREEN"


def test_tab1_temperature_scaling_contract_and_argmax_invariance() -> None:
    class _FixedLogitsSession:
        def get_inputs(self):
            class _In:
                def __init__(self, name):
                    self.name = name

            return [_In("skeleton"), _In("pav")]

        def run(self, _out, _feed):
            return [np.array([[1.2, -0.4, 0.2]], dtype=np.float32)]

    raw_runner = GaitClassifierOnnx(inference_session_cls=lambda _p, **_k: _FixedLogitsSession(), temperature=1.0)
    cal_runner = GaitClassifierOnnx(inference_session_cls=lambda _p, **_k: _FixedLogitsSession(), temperature=0.5)

    x = np.zeros((1, 3, 120, 17), dtype=np.float32)
    pav = {"shd_norm": 0.01, "phd_norm": 0.01, "trunk_tilt_deg": 2.0}
    out_raw = raw_runner.predict(x, pav)
    out_cal = cal_runner.predict(x, pav)

    assert out_raw["predicted_class"] == out_cal["predicted_class"] == "Negative"
    assert out_cal["selective_prediction"]["confidence"] > out_raw["selective_prediction"]["confidence"]
    assert out_raw["calibration"] == {"method": "none", "temperature": 1.0, "calibrated": False}
    assert out_cal["calibration"] == {"method": "temperature_scaling", "temperature": 0.5, "calibrated": True}

    with pytest.raises(ValueError, match="temperature"):
        GaitClassifierOnnx(inference_session_cls=lambda _p, **_k: _FixedLogitsSession(), temperature=0.0)


def test_tab2_explainable_geometry_and_per_vertebra_uncertainty() -> None:
    # Build 17 tilted synthetic vertebrae (TL, TR, BL, BR) in 256x512 normalized space
    pts = np.zeros((17, 4, 2), dtype=np.float32)
    confs = np.full((17, 4), 0.92, dtype=np.float32)
    confs[4] = np.array([0.85, 0.72, 0.88, 0.90], dtype=np.float32)
    for i in range(17):
        y = 0.08 + i * 0.05
        curve = 0.09 * np.sin(np.pi * i / 16.0)
        slope = 0.25 * (np.pi / 16.0) * 0.09 * np.cos(np.pi * i / 16.0)
        cx = 0.50 + curve
        pts[i, 0] = [cx - 0.04, y - slope]
        pts[i, 1] = [cx + 0.04, y + slope]
        pts[i, 2] = [cx - 0.04, y + 0.02 - slope]
        pts[i, 3] = [cx + 0.04, y + 0.02 + slope]

    cobb = compute_cobb_output(pts.reshape(68, 2), width=256, height=512)
    assert cobb["utv_label"] in VERTEBRA_NAMES
    assert cobb["ltv_label"] in VERTEBRA_NAMES
    assert cobb["apex_label"] in VERTEBRA_NAMES
    assert 0.0 <= cobb["csvl_x_norm"] <= 1.0
    assert len(cobb["endplate_lines_norm"]["utv"]) == 4
    assert len(cobb["endplate_lines_norm"]["ltv"]) == 4

    class _MockXrayModel:
        def predict(self, img):
            h, w = img.shape[:2]
            px = pts.reshape(68, 2).copy()
            px[:, 0] *= w
            px[:, 1] *= h
            return px, confs.reshape(68)

    # Sharp patterned synthetic spine image passes X-ray QualityGate (Laplacian variance + contrast)
    rng = np.random.default_rng(7)
    img = np.full((512, 256), 30, dtype=np.uint8)
    for row_idx in range(17):
        y0 = 40 + row_idx * 25
        img[y0 : y0 + 14, 96:160] = 200
    img = np.clip(img.astype(np.int16) + rng.integers(-8, 9, size=img.shape), 0, 255).astype(np.uint8)
    res = analyze_xray(img, apply_clahe=False, apply_pii_redaction=False, model=_MockXrayModel())
    assert res["film_scope_status"] == "FULL_SPINE_OK"
    assert len(res["vertebra_uncertainty"]) == 17
    t5 = res["vertebra_uncertainty"][4]
    assert t5["name"] == "T5"
    assert abs(t5["min_conf"] - 0.72) < 1e-3
    assert abs(t5["uncertainty"] - 0.28) < 1e-3
    assert t5["low_confidence"] is False
    assert abs(res["min_landmark_confidence"] - 0.72) < 1e-3
    assert res["utv_label"] in VERTEBRA_NAMES
    assert res["endplate_lines_norm"] is not None


@pytest.mark.skipif(not TAB1_CFG.is_file() or not TAB1_REP.is_file(), reason="Tab 1 calibration artifacts not generated")
def test_tab1_calibration_artifacts_and_registry(tmp_path: Path) -> None:
    cfg = json.loads(TAB1_CFG.read_text(encoding="utf-8"))
    assert cfg["gate_status"] == "HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT"
    assert cfg["promotion_passed"] is False
    assert cfg["temperature"] == 1.0
    assert 0.1 < cfg["fitted_val_temperature"] < 1.0
    assert cfg["val_n"] == 149
    assert cfg["test_n"] == 749
    assert cfg["val_nll_after"] < cfg["val_nll_before"]
    assert cfg["test_nll_after"] > cfg["test_nll_before"]

    reg = ModelRegistry(db_path=tmp_path / "test.db")
    summary = reg.health_summary()
    assert summary["tab1_gait"]["temperature"] == 1.0
    assert summary["tab1_gait"]["temperature_calibrated"] is False


@pytest.mark.skipif(not TAB3_REP.is_file(), reason="Tab 3 FT-1 coldstart audit JSON not generated")
def test_tab3_ft1_coldstart_audit_eliminates_spurious_rep() -> None:
    rep = json.loads(TAB3_REP.read_text(encoding="utf-8"))
    for key in ("period_None_phase_0", "period_34_phase_0", "period_55_phase_0", "period_55_phase_27"):
        arm = rep["cadence_comparison"][key]
        assert arm["nb4_edge_pad"]["spurious_pre_105_rep"] is False
        assert arm["nb4_edge_pad"]["total_reps"] == 28
        assert arm["ft1_edge_pad"]["spurious_pre_105_rep"] is False
        assert arm["ft1_edge_pad"]["total_reps"] == 28


@pytest.mark.skipif(not TAB2_REP.is_file(), reason="Tab 2 97-holdout Risk-Coverage report not generated")
def test_tab2_risk_coverage_report_integrity() -> None:
    rep = json.loads(TAB2_REP.read_text(encoding="utf-8"))
    assert rep["holdout_count"] == 97
    assert len(rep["risk_coverage_curve"]) == 7
    assert rep["risk_coverage_curve"][-1]["n_scans"] == 97
    assert rep["tied_scans_count"] >= 2 * rep["tied_confidence_group_count"] > 0
    assert 0 < rep["unique_confidence_count"] < 97
    for key, expected_key in (
        ("aurc_main_cobb_mae_tie_bounds_deg", "aurc_main_cobb_mae_50_to_100_deg"),
        ("aurc_nme_tie_bounds", "aurc_nme_50_to_100"),
    ):
        bounds = rep[key]
        assert bounds["best_tie_order"] <= bounds["expected"] <= bounds["worst_tie_order"]
        assert bounds["expected"] == rep[expected_key]


@pytest.mark.parametrize("cobb, locked", [(45.0, True), (30.0, False)])
def test_ft1_reset_keeps_safety_context(cobb, locked):
    adapter = Ft1WebCoachAdapter(None, None, 6, cobb_deg=cobb, film_scope_status="CHEST_INCOMPLETE")
    before = adapter.coach.safety.copy()
    adapter.reset()
    assert adapter.coach.safety == before
    assert adapter.coach.safety["exercise_locked"] is locked
    assert adapter.coach.safety["forward_blocked"] is True


def test_two_fallback_websockets_have_independent_history(tmp_path, monkeypatch):
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="window")]

        def run(self, _outputs, feed):
            return [np.zeros((1, 9), dtype=np.float32)]

    registry = ModelRegistry(db_path=tmp_path / "sockets.db", video_pose_factory=lambda: SimpleNamespace(close=lambda: None))
    registry.paths["tab3_ft1_residual"] = tmp_path / "missing.onnx"
    engine = Session()
    registry._calibrator_model = AngleCalibratorOnnx(session=engine, pad_mode="edge")
    windows = []
    create_stream = registry.create_calibrator_for_connection

    def track_stream():
        stream = create_stream()
        windows.append(stream)
        return stream

    monkeypatch.setattr(registry, "create_calibrator_for_connection", track_stream)
    with TestClient(create_app(registry)) as client, client.websocket_connect("/ws/tab3/coach") as first:
        first.send_json({"type": "config", "exercise_id": 6})
        assert first.receive_json()["exercise_id"] == 6
        windows[0].predict_step(np.full(9, 45.0), exercise_id=6)
        with client.websocket_connect("/ws/tab3/coach") as second:
            second.send_json({"type": "config", "exercise_id": 2})
            assert second.receive_json()["exercise_id"] == 2
            assert windows[0] is not windows[1]
            assert windows[0]._session is windows[1]._session is engine
            assert len(windows[0]._buffer) == 1
            assert len(windows[1]._buffer) == 0
            assert windows[0].pad_mode == windows[1].pad_mode == "edge"


def test_corrupt_ft1_falls_back_and_caches_failure(tmp_path, monkeypatch):
    import onnxruntime as ort

    registry = ModelRegistry(db_path=tmp_path / "models.db")
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"not an ONNX graph")
    registry.paths.update(tab3_ft1_geometry=corrupt, tab3_ft1_residual=corrupt,
                          tab3_calibrator=tmp_path / "missing-nb4.onnx")
    calls = []
    load = ort.InferenceSession

    def track_load(*args, **kwargs):
        calls.append(args[0])
        return load(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", track_load)
    assert registry.get_ft1_sessions() is None
    summary = registry.health_summary()["tab3_calibrator"]
    assert summary["ft1_available"] is False
    assert summary["gate_status"] != "FT1_CLOSED_PASS"
    assert registry.get_ft1_sessions() is None
    assert calls == [str(corrupt)]
    assert registry.create_calibrator_for_connection().pad_mode == "edge"


@pytest.mark.parametrize("promoted, temperature, hash_case, expected", [
    (False, .4, "match", 1.0), (1, .4, "match", 1.0),
    (True, .4, "mismatch", 1.0), (True, .4, "missing", 1.0),
    (True, .4, "no_model", 1.0),
    (True, 0, "match", 1.0), (True, -1, "match", 1.0),
    (True, "NaN", "match", 1.0), (True, "inf", "match", 1.0),
    (True, .4, "match", .4),
])
def test_temperature_requires_promotion_and_exact_model(tmp_path, promoted, temperature, hash_case, expected):
    registry = ModelRegistry(db_path=tmp_path / "temperature.db")
    model, config = tmp_path / "model.onnx", tmp_path / "temp.json"
    payload = b"model bytes"
    if hash_case != "no_model":
        model.write_bytes(payload)
    registry.paths.update(tab1_calibration=config, tab1_gait=model)
    cfg = {"promotion_passed": promoted, "temperature": temperature}
    if hash_case != "missing":
        digest = sha256(payload).hexdigest() if hash_case != "mismatch" else "0" * 64
        cfg["model_sha256"] = f" {digest.upper()} "
    config.write_text(json.dumps(cfg), encoding="utf-8")
    assert registry._resolve_tab1_temperature() == expected
    config.write_text("{", encoding="utf-8")
    assert registry._resolve_tab1_temperature() == 1.0


@pytest.mark.parametrize("as_normalized", [True, False])
def test_overlay_midlines_use_the_exact_cobb_vectors(as_normalized):
    width, height = 100, 220
    points = np.array([[[20, 20+i*10], [50, 20+i*10], [20, 26+i*10], [50, 26+i*10]]
                       for i in range(17)], dtype=float)
    points[0, 1, 1] += 12  # Nonparallel endplates expose the previous mismatch.
    points[16, 3, 1] -= 4
    values = points / [width, height] if as_normalized else points.reshape(68, 2)
    result = compute_cobb_output(values, width, height)
    ends = [np.asarray(result["endplate_lines_norm"][key]).reshape(2, 2) * [width, height]
            for key in ("utv", "ltv")]
    for idx, segment in zip(result["main_curve_positions"], ends):
        np.testing.assert_allclose(segment, (points[idx, :2] + points[idx, 2:]) / 2)
    a, b = [end[1] - end[0] for end in ends]
    angle = np.degrees(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1)))
    assert angle == pytest.approx(result["cobb_angles_deg"]["main_thoracic"], abs=1e-4)


def test_spearman_and_aurc_are_tie_aware():
    x = np.array([0, 0, 1, 2])
    y = np.array([1, 4, 2, 3])
    expected = np.corrcoef([1.5, 1.5, 3, 4], y)[0, 1]
    assert _spearman_corr(x, y) == pytest.approx(expected)
    assert _spearman_corr(x, y[[1, 0, 2, 3]]) == pytest.approx(expected)
    assert _spearman_corr(np.ones(4), y) is None
    group = [{"error": value} for value in (1, 3, 7, 9)]
    bounds = _tie_aurc([group], "error", 5)
    assert bounds == _tie_aurc([group[::-1]], "error", 5)
    assert bounds["best_tie_order"] < bounds["expected"] == 5 < bounds["worst_tie_order"]
