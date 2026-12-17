"""Regression tests for PM_008 c18 Squats 28->29 rep cold-start cadence artifact."""
from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from src.tab3_coach import (
    ExerciseCoach,
    coco17_joint_confidences_to_angles9,
    compute_angles_coco17,
)
from src.tab3_coach.calibrator import AngleCalibratorOnnx

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ZIP = REPO_ROOT / "results/2026-12-12/nb1/rehab24_gate_b_cache.zip"
ONNX_PATH = REPO_ROOT / "results/2026-12-12/nb4/PoseBalance/models/tab3_angle_calib.onnx"
AUDIT_JSON = REPO_ROOT / "results/2026-12-16/tab1_v2_live/squats_c18_rep29_audit.json"
CACHE_AND_ONNX_READY = CACHE_ZIP.is_file() and ONNX_PATH.is_file()


def _sample_indices(start_frame: int, end_frame: int, period_ms: int | None, phase_ms: int = 0) -> list[int]:
    if period_ms is None:
        return list(range(start_frame, end_frame))
    picked: list[int] = []
    prev = None
    elapsed_ms = phase_ms
    while True:
        idx = start_frame + int(np.floor(elapsed_ms * 30.0 / 1000.0))
        if idx >= end_frame:
            break
        if idx != prev:
            picked.append(idx)
            prev = idx
        elapsed_ms += period_ms
    return picked


def test_cold_start_calibrator_window_spurious_squats_rep_at_55ms() -> None:
    """Reproduce the cold-start 21-tick transient crossing ECCENTRIC (<140 deg) at 55 ms while standing."""
    # Build 95 synthetic 30 fps frames:
    # - frames 0..32: upright standing pre-rep (raw knee gently relaxing 172.9 -> 168.0 deg)
    # - frames 33..94: one real deep squat rep (bottom mean knee 82 deg) returning to 170 deg
    n_frames = 95
    raw_seq = np.tile(np.array([170.0, 170.0, 20.0, 20.0, 172.0, 172.0, 172.8, 173.2, 8.0], dtype=np.float32), (n_frames, 1))
    # Subtle standing sway during frames 0..32 (always upright >= 168 deg)
    t_stand = np.linspace(0.0, 1.0, 33, dtype=np.float32)
    stand_knee = 172.9 - 4.9 * (t_stand ** 2)
    raw_seq[:33, 6] = stand_knee
    raw_seq[:33, 7] = stand_knee + 0.6

    # Real squat rep on frames 33..94 (descent <140 deg, bottom ~82 deg, ascent >160 deg)
    t_squat = np.linspace(0.0, np.pi, 62, dtype=np.float32)
    squat_knee = 168.0 - 86.0 * np.sin(t_squat)
    raw_seq[33:, 6] = squat_knee
    raw_seq[33:, 7] = squat_knee + 1.0

    def cold_start_sensitive_model(window: np.ndarray) -> np.ndarray:
        """Left-padded cold-start transient depends on sample fill count and inter-tick step size."""
        conf_col = window[0, :, 9]
        active = int(np.count_nonzero(conf_col > 0.0))
        knee_series = window[0, 21 - active :, 6] * 180.0
        residual = np.zeros(9, dtype=np.float32)
        if active < 21 and float(knee_series.min()) > 165.0:
            # Measure mean inter-tick knee change inside partial window: coarser 55 ms sampling
            # advances further per tick during upright relaxation, shifting transient ~1.1 deg lower.
            mean_step = float(np.abs(np.diff(knee_series)).mean()) if len(knee_series) > 1 else 0.0
            coarse_penalty = min(1.5, mean_step * 5.0)
            bell = float(np.exp(-0.5 * ((active - 9.0) / 4.2) ** 2))
            knee_shift = -32.2 * bell - coarse_penalty * bell
            residual[6] = knee_shift
            residual[7] = knee_shift + 4.0
        return residual[None, :]

    def run_cadence(period_ms: int | None) -> tuple[int, int, int, list[list[str]]]:
        cal = AngleCalibratorOnnx(infer_callable=cold_start_sensitive_model, window_size=21)
        coach = ExerciseCoach(6)
        checkpoints: list[list[str]] = []
        for idx in _sample_indices(0, n_frames, period_ms, 0):
            pred, _ = cal.predict_step(raw_seq[idx], np.ones(9, dtype=np.float32), exercise_id=6)
            prev_total = coach.total_reps
            out = coach.update(pred)
            if out["total_reps"] > prev_total:
                checkpoints.append([str(c["status"]) for c in out["checkpoints"]])
        return coach.total_reps, coach.correct_reps, coach.wrong_reps, checkpoints

    tot_34, ok_34, bad_34, ck_34 = run_cadence(34)
    tot_55, ok_55, bad_55, ck_55 = run_cadence(55)

    assert (tot_34, ok_34, bad_34) == (1, 1, 0)
    assert ck_34 == [["GREEN", "GREEN", "GREEN"]]

    assert (tot_55, ok_55, bad_55) == (2, 1, 1)
    assert ck_55[0] == ["RED", "GREEN", "GREEN"]
    assert ck_55[1] == ["GREEN", "GREEN", "GREEN"]


@pytest.mark.skipif(not CACHE_AND_ONNX_READY, reason="REHAB24-6 cache zip or tab3_angle_calib.onnx not present")
def test_pm008_c18_cached_cadence_28_vs_29_reproduction() -> None:
    """Verify exact early frame (70..210) divergence on PM_008 c18 between 34 ms and 55 ms."""
    with ZipFile(CACHE_ZIP) as archive:
        npz = np.load(io.BytesIO(archive.read("PM_008-c18.npz")))
        valid = npz["valid_mask"]
        kpts = npz["coco17"].astype(np.float32)
    a2 = compute_angles_coco17(kpts)
    cal = AngleCalibratorOnnx(ONNX_PATH, allow_passthrough=False)

    def run_early(period_ms: int | None, phase_ms: int) -> dict:
        cal.reset()
        coach = ExerciseCoach(6)
        pre_105_min = 999.0
        first_eccentric: tuple[int, float, float] | None = None
        reps: list[tuple[int, list[str]]] = []
        for f in _sample_indices(70, 210, period_ms, phase_ms):
            if not valid[f]:
                continue
            conf = coco17_joint_confidences_to_angles9(kpts[f])
            pred, _ = cal.predict_step(a2[f], conf, exercise_id=6)
            pred_min = float(min(pred[6], pred[7]))
            raw_min = float(min(a2[f][6], a2[f][7]))
            if f <= 105:
                pre_105_min = min(pre_105_min, pred_min)
            prev_total = coach.total_reps
            out = coach.update(pred)
            if first_eccentric is None and out["fsm_state"] == "ECCENTRIC":
                first_eccentric = (int(f), raw_min, pred_min)
            if out["total_reps"] > prev_total:
                reps.append((int(f), [str(c["status"]) for c in out["checkpoints"]]))
        return {
            "pre_105_min_pred_knee": pre_105_min,
            "first_eccentric": first_eccentric,
            "reps": reps,
        }

    res_full = run_early(None, 0)
    res_34 = run_early(34, 0)
    res_55_p0 = run_early(55, 0)
    res_55_p27 = run_early(55, 27)

    # Full 30 fps & 34 ms remain IDLE across upright frames 70..105 (nadir ~140.51 deg)
    assert res_full["pre_105_min_pred_knee"] >= 140.0
    assert res_34["pre_105_min_pred_knee"] >= 140.0
    assert res_full["reps"] == [(192, ["GREEN", "GREEN", "GREEN"])]
    assert res_34["reps"] == [(192, ["GREEN", "GREEN", "GREEN"])]

    # Both 55 ms phases dip <140 deg while upright (raw min knee > 171 deg) and close a spurious wrong rep
    for res, expected_spurious_end, expected_real_end in (
        (res_55_p0, 101, 190),
        (res_55_p27, 102, 191),
    ):
        assert res["pre_105_min_pred_knee"] < 140.0
        assert res["first_eccentric"] is not None
        assert res["first_eccentric"][1] > 171.0
        assert res["first_eccentric"][2] < 140.0
        assert res["reps"] == [
            (expected_spurious_end, ["RED", "GREEN", "GREEN"]),
            (expected_real_end, ["GREEN", "GREEN", "GREEN"]),
        ]


@pytest.mark.skipif(not AUDIT_JSON.is_file(), reason="squats_c18_rep29_audit.json not present")
def test_squats_c18_rep29_audit_json_integrity() -> None:
    payload = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    assert payload["onnx_matches_branch5c_json"] is True
    for arm_key, checks in payload["branch5c_reproduction"].items():
        assert checks["sampled_valid_matches"] is True, arm_key
        assert checks["totals_match"] is True, arm_key
        assert checks["exact_rep_sequence_matches"] is True, arm_key
    assert payload["root_cause"]["spurious_cold_start_rep_55_phase0"]["end_frame"] == 101
    assert payload["root_cause"]["spurious_cold_start_rep_55_phase27"]["end_frame"] == 102
