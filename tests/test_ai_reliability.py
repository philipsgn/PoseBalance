"""Tests for Direction 1 AI Reliability, Calibration, and Explainability upgrades."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scripts.analyze_tab1_prior_shift import saerens_em_adapt
from scripts.evaluate_tab2_risk_coverage import _spearman_corr, _tie_aurc
from src.tab1_gait.gait_inference import GaitClassifierOnnx
from src.tab2_xray.cobb_solver import VERTEBRA_NAMES, compute_cobb_output, propagate_cobb_uncertainty
from src.tab2_xray.landmark_inference import (
    XRayLandmarkOnnx,
    analyze_xray,
    estimate_xray_tta_uncertainty,
    unflip_xray_landmarks,
)
from src.tab3_coach import (
    AngleCalibratorOnnx,
    ExerciseCoach,
    Ft1CheckpointOnnx,
    Ft1WebCoachAdapter,
    WebExerciseCoach,
    build_calibrator_window,
)
from src.tab3_coach.calibrator import build_calibrator_window as build_frozen_window
from web.app import create_app
from web.model_registry import ModelRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
TAB1_CFG = REPO_ROOT / "splits/tab1_calibration_config.json"
LEGACY_NB2_SHA = "685860d0db7ee424bf149f650ebebca15860edf4372bd592244090af972ae9e2"
ACTIVE_A2_SHA = "253f04be3256ca0da93e3d768236f34230056a1c79267ef3db55a8f83b14c92f"
PHASE8_OOF_LOCK = REPO_ROOT / "results/phase8/oof_calibration_b/oof_lock.json"
TAB1_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab1_calibration_report.json"
TAB2_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json"
TAB1_SHIFT_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab1_prior_shift_analysis.json"
TAB3_REP = REPO_ROOT / "results/2026-12-16/ai_reliability/tab3_ft1_coldstart_audit.json"
SPRINT = REPO_ROOT / "results/2026-12-17/phase7_sprint0"
GT_REPORT = SPRINT / "tab3_rep_gt_130views.json"
CAL_REPORT = SPRINT / "tab1_calibration_v2_diagnostic.json"
CAUSE_REPORT = SPRINT / "tab3_rep_root_cause_p0.json"
FSM_ABLATION = SPRINT.parent / "phase7c/fsm_ablation_130views.json"
W_ABLATION = SPRINT.parent / "phase7c/ex2_decoupled_w_ablation.json"


@pytest.mark.skipif(not W_ABLATION.is_file(), reason="Local decoupled W replay absent")
def test_phase7c2_report():
    from scripts.evaluate_tab3_phase7c2_ex2_decoupled_w import B0, DWELL, WIN, gate, p0

    report = json.loads(W_ABLATION.read_text(encoding="utf8"))
    assert report["event_parity"] and report["checkpoint_2_3_parity"]
    assert len(report["views"]) == 1170 and report["mask_per_camera"] == 15
    for mode in (DWELL, WIN):
        assert gate(report["results"][p0.FT], mode) == report["gates"][mode]
        for stream in p0.STREAMS:
            for cadence in p0.PERIODS:
                summary = report["results"][stream][cadence]
                assert summary["overall"][mode]["GT"] == 2114
                assert len(summary["Ex2"]["person"]) == 9
                for i in range(1, 7):
                    ex = summary[f"Ex{i}"]
                    s = ex["overall"][mode]
                    assert sum(s[k] for k in ("TP", "FP", "TN", "FN")) == s["matched"]
                    assert sum(t[mode]["matched"] for t in ex["recording"].values()) == s["matched"]
                    assert all(s[k] == ex["overall"][B0][k] for k in ("predicted", "missed", "extra", "MAE"))
                    if i != 2:
                        assert not any(s["delta"].values())


@pytest.mark.parametrize("period,limit", [(None, 30), (34, 29), (55, 18)])
def test_phase7c2_W_boundaries_and_pixel_c3(period, limit):
    from scripts.evaluate_tab3_phase7c2_ex2_decoupled_w import B0, DWELL, WIN, p0, replay

    def run(seq, pixel_tilt=5, active_tilt=5):
        pixel = np.stack([_trial_frame(e, pixel_tilt) for e in seq])
        integrated = np.stack([_trial_frame(e, active_tilt) for e in seq])
        return replay(2, integrated, pixel, np.arange(len(seq)), p0.FT, period)

    assert not any(run([85, 99, 100, 125, 145, 99] * 20).values())
    for events in run([85]*120+[155, 85]).values():
        assert len(events) == 1 and events[0]["correctness"] == 1
    variants = run([85, 99, 155, 99], active_tilt=30)
    for mode in (DWELL, WIN):
        event = variants[mode][0]
        assert (event["lo"], event["hi"]) == (1, 4)
        assert event["checks"] == [True, True, True]
        assert variants[B0][0]["checks"] == [False, True, True]
        assert run([85, 99, 155, 99], pixel_tilt=30)[mode][0]["checks"] == [True, True, False]
        assert not run([95, 99, 155, 99])[mode][0]["checks"][0]
        assert not run([85, 100, 99, 155, 99])[mode][0]["checks"][0]
        assert not run([85, 155, 85, 99, 155, 99])[mode][1]["checks"][0]
    long = run([85]+[99]*limit+[155, 99])
    assert long[DWELL][0]["correctness"] == 1 and long[WIN][0]["correctness"] == 0
    assert run([85]+[99]*(limit-1)+[155, 99])[WIN][0]["correctness"] == 1
    x = np.stack([_trial_frame(e, 30 if e == 125 else 5) for e in [85, 125, 85, 155, 85]])
    for events in replay(2, x, x, np.arange(5), p0.FT, period).values():
        assert len(events) == 1 and events[0]["lo"] == 2 and events[0]["correctness"] == 1


@pytest.mark.parametrize("windowed", [False, True])
def test_phase7c2_W_reset_and_safety(windowed):
    from scripts.evaluate_tab3_phase7c2_ex2_decoupled_w import WMinimum

    tracker = WMinimum(34, windowed)
    for kwargs in ({"locked": True}, {"exercise": 5}):
        tracker.feed(85, "ECCENTRIC")
        tracker.feed(90, "ECCENTRIC", **kwargs)
        assert tracker._ex2_w_min_elbow is None
    for cobb, scope in [(40, "FULL_SPINE_OK"), (45, "FULL_SPINE_OK"), (None, "CHEST_INCOMPLETE")]:
        adapter = Ft1WebCoachAdapter(None, None, 2, cobb_deg=cobb, film_scope_status=scope)
        tracker.feed(85, "ECCENTRIC")
        adapter.reset()
        tracker.reset()
        assert tracker._ex2_w_min_elbow is None
        assert adapter.coach.safety["exercise_locked"] is False
        assert adapter.coach.safety["forward_blocked"] is (scope == "CHEST_INCOMPLETE")
        if cobb is not None:
            assert adapter.coach.safety["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
            assert adapter.coach.safety["acknowledgement_required"] is True
        else:
            for e in [85, 155, 85]:
                assert adapter.coach.update(_trial_frame(e))["total_reps"] == 0


def _trial_frame(elbow=85, tilt=5, knees=(175, 175)):
    shoulder = 150 if elbow > 145 else 90
    return np.array([elbow, elbow, shoulder, shoulder, 175, 175, *knees, tilt], np.float32)


def test_phase7c_W_sync_rest_chatter_and_abort():
    from scripts.evaluate_tab3_phase7c_fsm_ablation import Trial, W

    trial = Trial(W)
    for i in range(120):
        a = _trial_frame(85 if i == 0 else 98)
        trial.step(i, _trial_frame(80 if i == 0 else 99), a)
        assert len(trial._rep_pixel) == len(trial._rep_integrated) == len(trial.coach._rep_frames) == 1
        assert trial._rep_pixel[0][0] == 80 and trial._rep_integrated[0][0] == 85
    for i, e in enumerate((155, 99), 120):
        trial.step(i, _trial_frame(e), _trial_frame(e))
    assert (trial.coach.total_reps, trial.coach.correct_reps, trial.coach.wrong_reps) == (1, 1, 0)
    trial.reset()
    for i, e in enumerate([85, 99, 100, 125, 145, 99] * 20):
        trial.step(i, _trial_frame(e), _trial_frame(e))
    assert not trial.events and len(trial._rep_integrated) == 1
    trial.reset()
    for i, e in enumerate((85, 125, 85, 155, 85)):
        a = _trial_frame(e, 30 if e == 125 else 5)
        trial.step(i, a, a)
        if e == 125:
            assert trial.min_w_frame is None
    assert trial.events[0]["lo"] == 2
    assert (trial.coach.total_reps, trial.coach.correct_reps, trial.coach.wrong_reps) == (1, 1, 0)


def test_phase7c_entry_vs_deepest_and_strict_return():
    from scripts.evaluate_tab3_phase7c_fsm_ablation import Trial, ENTRY, DEEPEST

    for mode, end in [(ENTRY, 4), (DEEPEST, 5)]:
        trial = Trial(mode)
        for i, knees in enumerate([(140, 170), (125, 160), (130, 100), (156, 155), (170, 156)]):
            a = _trial_frame(knees=knees)
            trial.step(i, a, a)
        assert [(e["lo"], e["hi"]) for e in trial.events] == [(1, end)]


@pytest.mark.parametrize("cobb,scope", [(40, "FULL_SPINE_OK"), (45, "FULL_SPINE_OK"),
                                        (None, "CHEST_INCOMPLETE")])
def test_phase7c_locks_survive_reset(cobb, scope):
    from scripts.evaluate_tab3_phase7c_fsm_ablation import Trial, TARGET

    for mode in TARGET:
        trial = Trial(mode, cobb_deg=cobb, film_scope_status=scope)
        for _ in range(2):
            for i, elbow in enumerate((85, 155, 85)):
                a = _trial_frame(elbow, knees=(90, 110) if not i else (175, 175))
                trial.step(i, a, a)
            assert trial.coach.safety["exercise_locked"] is False
            assert trial.coach.safety["forward_blocked"] is (scope == "CHEST_INCOMPLETE")
            if scope == "CHEST_INCOMPLETE":
                assert not trial.events
            assert not trial._rep_pixel and not trial._rep_integrated
            trial.reset()


@pytest.mark.skipif(not FSM_ABLATION.is_file(), reason="Local Phase 7c replay absent")
def test_phase7c_ablation_report():
    from scripts.evaluate_tab3_phase7c_fsm_ablation import B0, BOTH, FT, TARGET, W

    report = json.loads(FSM_ABLATION.read_text(encoding="utf8"))
    assert report["baseline_parity"] and report["runtime"] == B0
    assert len(report["views"]) == 1170
    for stream in report["results"].values():
        assert len(stream) == 3
        for c in stream.values():
            assert len(c["person"]) == 10 and len(c["recording"]) == 65
            for v in (*TARGET, BOTH):
                m = c["overall"][v]
                assert m["GT"] == 2114 and m["predicted"] - m["GT"] == m["extra"] - m["missed"]
                for i in (1, 3, 4, 6):
                    assert not any(c[f"Ex{i}"]["overall"][v]["delta_vs_B0"].values())
            assert c["Ex2"]["overall"][W]["MAE"] == c["Ex2"]["overall"][B0]["MAE"]
    assert report["results"][FT]["paced_34ms"]["overall"][B0]["predicted"] == 2003
    assert report["gates"][W]["decision"] == "HOLD"


@pytest.mark.skipif(not CAUSE_REPORT.is_file(), reason="Local Phase 7b deployment replay absent")
def test_phase7b_root_cause_p0():
    report = json.loads(CAUSE_REPORT.read_text(encoding="utf8"))
    assert report["masked"] == {"c17": 15, "c18": 15}
    assert report["ft1_event_parity"] and report["threads"] == 1 and report["pad_mode"] == "edge"
    for cadence, expected in [("native_30fps", 2002), ("paced_34ms", 2003), ("paced_55ms", 2041)]:
        rows = report["views"][cadence]
        assert len(rows) == len({r["view"] for r in rows}) == 130
        assert len({r["person_id"] for r in rows}) == 10
        summary = report["cadences"][cadence]
        assert len(summary["by_person"]) == 10
        assert summary["Ex5"]["not_recorded"] == ["1", "10"]
        assert summary["overall"]["ft1_integrated"]["Pred"] == expected
        for stream in ("mocap_3d_gt", "pixel_2d_raw", "ft1_integrated"):
            assert summary["overall"][stream]["GT"] == 2114
            for i in range(1, 7):
                ex = summary[f"Ex{i}"]
                s = ex["overall"][stream]
                assert s["Pred"] - s["GT"] == s["extras"] - s["misses"]
                assert s["misses"] == sum(s["miss_reasons"].values())
                assert s["extras"] == sum(s["extra_reasons"].values())
                assert s["form"]["matched"]["n"] == s["GT"] - s["misses"]
                assert set(s["form"]["fixed"]["checkpoints"]) == {"C1", "C2", "C3"}
                assert set(ex["camera"]) == {"c17", "c18"}
                for group in ("camera", "person_id"):
                    for key in ("GT", "Pred", "views"):
                        assert sum(v[stream][key] for v in ex[group].values()) == s[key]


def test_phase7b_ex5_return_does_not_require_peak():
    from scripts.diagnose_tab3_rep_causes import PX, trace, miss_detail

    x = np.repeat(np.array([170, 130, 160], dtype=np.float32)[:, None], 9, axis=1)
    events, states = trace(5, x, x, np.arange(3), PX)
    assert len(events) == 1 and "PEAK" not in states
    partial = miss_detail(5, x[:, 6], states, 0, 2)
    assert partial["never_reached_peak"]
    assert partial["reason"] == "never_returned_above_ret"


def test_phase7_event_matching_and_mask():
    from scripts.audit_tab3_rep_ground_truth import match, summarize

    refs = [dict(lo=0, hi=10, correctness=1, mocap_erroneous=0),
            dict(lo=10, hi=20, correctness=0, mocap_erroneous=1)]
    events = [dict(lo=1, hi=9, correctness=0), dict(lo=3, hi=6, correctness=1),
              dict(lo=11, hi=16, correctness=1), dict(lo=20, hi=22, correctness=1)]
    match(refs, events)
    # A duplicate with the right label cannot displace a closer timing match.
    assert [e.get("gt_index") for e in events] == [0, None, 1, None]
    rows = [dict(gt=refs, raw=events, quality_filtered=events[:1], skipped_frames=1)]
    clean = summarize(rows, True)
    assert clean["raw"]["GT_reps"] == 1
    assert clean["raw"]["Pred_reps"] == 3
    assert clean["raw"]["matched_accuracy"] == 0
    assert clean["filtered_minus_raw"]["total_reps"] == -2


def test_phase7_selective_risk_ties():
    from scripts.analyze_tab1_calibration_v2 import selective

    errors = np.arange(20) % 2
    flat = selective(np.ones(20), errors)
    assert flat == selective(np.ones(20), errors[::-1])
    assert flat["aurc_0_to_100"] == 0.5


@pytest.mark.skipif(not GT_REPORT.is_file(), reason="Local 130-view report absent")
def test_phase7_rep_report():
    report = json.loads(GT_REPORT.read_text(encoding="utf8"))
    assert report["masked"] == {"c17": 15, "c18": 15}
    assert report["threads"] == 1 and report["pad_mode"] == "edge"
    for name, expected in [("native_30fps", 2044), ("paced_34ms", 2045), ("paced_55ms", 2075)]:
        assert len({r["view"] for r in report["views"][name]}) == 130
        for scope, gt in [("all", 2144), ("clean", 2114)]:
            group = report["cadences"][name][scope]
            pooled = group["overall"]
            assert pooled["views"] == 130
            if scope == "all":
                assert pooled["raw"]["Pred_reps"] == expected
            for mode in ("raw", "quality_filtered"):
                row = pooled[mode]
                assert row["GT_reps"] == gt
                assert row["Pred_reps"] == row["correct_reps"] + row["wrong_reps"]
                assert row["Pred_reps"] == sum(group[f"Ex{i}"][mode]["Pred_reps"] for i in range(1, 7))
                assert row["bias"] == pytest.approx((row["Pred_reps"] - gt) / 130)
                assert np.sum(row["confusion_gt_pred_wrong_correct"]) == row["matched"]
                assert 0 <= row["exact_match_rate"] <= row["within_1_rep_rate"] <= 1


@pytest.mark.skipif(not CAL_REPORT.is_file(), reason="Local NB2 calibration report absent")
def test_phase7_calibration_report():
    r = json.loads(CAL_REPORT.read_text(encoding="utf8"))
    assert r["calibration_fit"] == "VALIDATION_SET" and r["sequence_overlap"] == 0
    assert r["runtime_temperature"] == 1 and not r["promotion"]
    assert r["model_sha256"] == LEGACY_NB2_SHA
    assert r["test"]["raw"]["macro_f1"] == r["test"]["temperature"]["macro_f1"]
    for split, n in [("validation", 149), ("test", 749)]:
        for method in ("raw", "temperature", "vector"):
            metrics = r[split][method]
            for bins in (10, 15):
                assert sum(b["count"] for b in metrics[f"bins_{bins}"]) == n
            for score in ("entropy", "max_prob"):
                last = metrics[score]["curve"][-1]
                assert last["kept"] == n
                assert last["risk"] == pytest.approx(1-metrics["accuracy"], abs=0.0001)


@pytest.mark.parametrize("primary", [True, False], ids=["ft1", "nb4"])
def test_phase7_ws_ex2_full_payload_and_reject(primary, tmp_path, monkeypatch):
    import cv2
    from tests.test_web_api import _build_test_registry, _make_webcam_jpeg_bytes
    from web import routes_ws

    reg = _build_test_registry(tmp_path)
    adapters, calls = [], []
    angles = np.zeros(9, dtype=np.float32)

    class Spy(Ft1WebCoachAdapter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            adapters.append(self)

    def residual(x):
        calls.append(len(x))
        return np.zeros((len(x), 9), dtype=np.float32)

    geom = SimpleNamespace(run=lambda names, feeds: [angles[None].copy()])
    resid = SimpleNamespace(run=lambda names, feeds: [residual(feeds["input"])])
    monkeypatch.setattr(routes_ws, "Ft1WebCoachAdapter", Spy)
    monkeypatch.setattr(routes_ws, "compute_angles_coco17", lambda x: angles[None].copy())
    monkeypatch.setattr(reg, "get_ft1_sessions", lambda: (geom, resid) if primary else None)
    monkeypatch.setattr(reg, "create_calibrator_for_connection",
                        lambda: AngleCalibratorOnnx(infer_callable=residual, pad_mode="edge"))
    good = _make_webcam_jpeg_bytes()
    dark = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    required = set("""schema dataset_grounding exercise cobb_warning_threshold_deg cobb_lock_threshold_deg
        safety_tier exercise_locked forward_blocked observable_2d_angle_deg calibrated_3d_angle_deg
        axial_rotation_predicted fsm_state valid_rep_count total_reps correct_reps wrong_reps rep_label
        angles checkpoints active_error_joints safety_guardrail_flags anatomy_loop_path
        recommended_camera_deg latency_ms""".split())

    with TestClient(create_app(reg)) as client, client.websocket_connect("/ws/tab3/coach") as ws:
        guest = client.post("/api/auth/guest").json()
        tok, pid = guest["session_token"], guest["profile_id"]
        ws.send_json(dict(type="config", session_token=tok, exercise_id=2))
        assert ws.receive_json()["type"] == "config_ack"

        def send(elbow, reject=False):
            shoulder = {85: 90, 125: 115, 155: 150}[elbow]
            angles[:] = [elbow, elbow, shoulder, shoulder, 175, 175, 175, 175, 30 if elbow == 125 else 5]
            previous = len(calls)
            ws.send_bytes(dark if reject else good)
            frame = ws.receive_json()
            assert frame["type"] == "tab3_frame"
            assert frame["quality_gate"]["accepted"] == (not reject)
            assert len(calls) == previous + int(not reject)
            out = frame["coach"]
            if reject:
                assert out is None and not frame["trigger_finish"]
                return
            assert required <= out.keys() and out["schema"] == "ExerciseCoachOutput"
            assert out["checkpoints"] == frame["checkpoints"] and out["checkpoints"]
            assert all({"number", "name", "status"} <= c.keys() for c in out["checkpoints"])
            assert out["dataset_grounding"] == "REHAB24-6"
            assert out["cobb_lock_threshold_deg"] == 40 and out["cobb_warning_threshold_deg"] == 25
            assert out["observable_2d_angle_deg"] == elbow
            assert out["valid_rep_count"] == out["correct_reps"]
            assert out["latency_ms"] >= 0 and len(out["angles"]) == 9
            assert out["calibrated_3d_angle_deg"] is not None
            assert out["correct_reps"] + out["wrong_reps"] == out["total_reps"]
            return out

        def snapshot():
            if not primary:
                return None
            a = adapters[-1]
            return len(a._rep_pixel), len(a._rep_integrated), a.coach.total_reps

        for elbow in (85, 85, 85, 125):
            assert send(elbow)["total_reps"] == 0
        assert bool(adapters) == primary
        before = snapshot()
        send(155, reject=True)
        assert snapshot() == before
        assert send(85)["total_reps"] == send(155)["total_reps"] == 0
        before = snapshot()
        send(85, reject=True)
        assert snapshot() == before
        rep = send(85)
        assert (rep["total_reps"], rep["correct_reps"], rep["wrong_reps"]) == (1, 1, 0)
        reg.store.save_screening_run(
            pid,
            "tab2_xray",
            {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 40, "cobb_uncertainty_deg": 5.8},
        )
        ws.send_json(dict(type="config", session_token=tok, exercise_id=2))
        ack_advisory = ws.receive_json()["safety"]
        assert ack_advisory["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
        assert ack_advisory["exercise_locked"] is False
        assert ack_advisory["acknowledgement_required"] is True
        assert ack_advisory["cobb_uncertainty_deg"] == 5.8

        reg.store.save_screening_run(
            pid,
            "tab2_xray",
            {"film_scope_status": "CHEST_INCOMPLETE", "cobb_max_deg": None},
        )
        ws.send_json(dict(type="config", session_token=tok, exercise_id=2))
        assert ws.receive_json()["safety"]["forward_blocked"] is True
        for elbow in (85, 155, 85):
            locked = send(elbow)
            assert locked["forward_blocked"] and not locked["exercise_locked"] and locked["total_reps"] == 0
FINAL_DIR = REPO_ROOT / "results/2026-12-17/final_acceptance"
TAB3_CROSS_CADENCE_REP = FINAL_DIR / "tab3_ft1_cross_cadence_130views.json"
TAB2_GATE_C_RECHECKS = tuple(FINAL_DIR / f"tab2_gate_c_recheck_run{i}.json" for i in (1, 2, 3))


def _read_local_report(path: Path) -> dict:
    if not path.is_file():
        pytest.skip(f"Local ignored artifact unavailable: {path.relative_to(REPO_ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


def test_calibrator_window_edge_vs_zero_padding() -> None:
    angles = np.array([[170.0, 170.0, 20.0, 20.0, 172.0, 172.0, 171.0, 171.0, 5.0]], dtype=np.float32)
    confs = np.ones_like(angles)

    w_zero = build_calibrator_window(angles, confs, exercise_id=6, window_size=21, pad_mode="zero")
    w_edge = build_calibrator_window(angles, confs, exercise_id=6, window_size=21, pad_mode="edge")

    np.testing.assert_array_equal(w_zero, build_frozen_window(angles, confs, 6))
    assert w_zero.shape == (1, 21, 24)
    assert np.allclose(w_zero[0, :20, :18], 0.0)
    assert np.allclose(w_zero[0, :20, 18 + 5], 1.0)
    assert np.allclose(w_edge[0, :20, :9], w_edge[0, 20, :9])
    assert np.allclose(w_edge[0, :20, 9:18], 1.0)
    assert np.allclose(w_zero[0, 20], w_edge[0, 20])

    # Full history produces identical tensors under both pad modes
    full_a = np.tile(angles, (21, 1))
    full_c = np.ones_like(full_a)
    np.testing.assert_array_equal(build_calibrator_window(full_a, full_c, 6), build_frozen_window(full_a, full_c, 6))
    np.testing.assert_array_equal(build_calibrator_window([], None, 6, pad_mode="edge"), build_frozen_window([], None, 6))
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
    zero_resid = _ResidSession()
    zero_stream = Ft1CheckpointOnnx(_GeomSession(seq), zero_resid, 6, (640, 480))
    zero_stream.step(dummy_pose)
    np.testing.assert_array_equal(zero_resid.windows[0], build_frozen_window([seq[0]], [[0.5] * 9], 6))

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


def test_tab1_calibration_config_and_registry(tmp_path: Path) -> None:
    cfg = json.loads(TAB1_CFG.read_text(encoding="utf-8"))
    assert cfg["gate_status"] == "A2_T1_VAL_REFIT_SPEC90_APPROVED"
    assert cfg["promotion_passed"] is True
    assert cfg["model_sha256"] == ACTIVE_A2_SHA
    assert cfg["temperature"] == 1.0
    assert cfg["positive_vs_rest_threshold"] == pytest.approx(0.7740661849134934, abs=1e-12)
    assert cfg["val_n"] == 149
    assert cfg["test_n"] == 749

    reg = ModelRegistry(db_path=tmp_path / "test.db")
    summary = reg.health_summary()
    assert summary["tab1_gait"]["temperature"] == 1.0
    assert summary["tab1_gait"]["temperature_calibrated"] is False


def test_tab1_local_calibration_report_matches_config() -> None:
    report = _read_local_report(TAB1_REP)
    assert report["onnx_sha256"] == LEGACY_NB2_SHA
    assert report["active_temperature"] == 1.0
    assert report["gate_status"] == "HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT"
    if PHASE8_OOF_LOCK.is_file():
        oof_lock = json.loads(PHASE8_OOF_LOCK.read_text(encoding="utf-8"))
        config = json.loads(TAB1_CFG.read_text(encoding="utf-8"))
        assert oof_lock["locked_T_binary_rule"] == config["temperature"] == 1.0
        assert oof_lock["locked_T_3class_rule"] == config["temperature"] == 1.0


def test_tab3_ft1_coldstart_audit_eliminates_spurious_rep() -> None:
    rep = _read_local_report(TAB3_REP)
    for key in ("period_None_phase_0", "period_34_phase_0", "period_55_phase_0", "period_55_phase_27"):
        arm = rep["cadence_comparison"][key]
        assert arm["nb4_edge_pad"]["spurious_pre_105_rep"] is False
        assert arm["nb4_edge_pad"]["total_reps"] == 28
        assert arm["ft1_edge_pad"]["spurious_pre_105_rep"] is False
        assert arm["ft1_edge_pad"]["total_reps"] == 28


def test_tab2_risk_coverage_report_integrity() -> None:
    rep = _read_local_report(TAB2_REP)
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


@pytest.mark.parametrize("cobb, tier, ack", [(45.0, "SPECIALIST_REFERRAL_ADVISORY", True), (30.0, "SPECIALIST_REFERRAL_ADVISORY", True), (15.0, "NORMAL", False)])
def test_ft1_reset_keeps_safety_context(cobb, tier, ack):
    adapter = Ft1WebCoachAdapter(None, None, 6, cobb_deg=cobb, film_scope_status="CHEST_INCOMPLETE")
    before = adapter.coach.safety.copy()
    adapter.reset()
    assert adapter.coach.safety == before
    assert adapter.coach.safety["exercise_locked"] is False
    assert adapter.coach.safety["safety_tier"] == tier
    assert adapter.coach.safety["acknowledgement_required"] is ack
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
        tok = client.post("/api/auth/guest").json()["session_token"]
        first.send_json({"type": "config", "session_token": tok, "exercise_id": 6})
        assert first.receive_json()["exercise_id"] == 6
        windows[0].predict_step(np.full(9, 45.0), exercise_id=6)
        with client.websocket_connect("/ws/tab3/coach") as second:
            second.send_json({"type": "config", "session_token": tok, "exercise_id": 2})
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
    (False, .4, "match", None), (1, .4, "match", None),
    (True, .4, "mismatch", None), (True, .4, "missing", None),
    (True, .4, "no_model", 1.0),
    (True, 0, "match", None), (True, -1, "match", None),
    (True, "NaN", "match", None), (True, "inf", "match", None),
    (True, .4, "match", .4),
])
def test_temperature_requires_promotion_and_exact_model(tmp_path, promoted, temperature, hash_case, expected):
    registry = ModelRegistry(db_path=tmp_path / "temperature.db")
    model, config = tmp_path / "model.onnx", tmp_path / "temp.json"
    payload = b"model bytes"
    if hash_case != "no_model":
        model.write_bytes(payload)
    registry.paths.update(tab1_calibration=config, tab1_gait=model)
    cfg = {
        "promotion_passed": promoted,
        "temperature": temperature,
        "positive_vs_rest_threshold": 0.7740661849134934,
    }
    if hash_case != "missing":
        digest = sha256(payload).hexdigest() if hash_case != "mismatch" else "0" * 64
        cfg["model_sha256"] = f" {digest.upper()} "
    config.write_text(json.dumps(cfg), encoding="utf-8")
    if hash_case in ("mismatch", "missing"):
        with pytest.raises(ValueError, match="Unregistered Tab 1 ONNX SHA-256"):
            registry._resolve_tab1_temperature()
    elif expected is None:
        with pytest.raises(ValueError, match="Invalid Tab 1 calibration config for non-legacy ONNX SHA-256"):
            registry._resolve_tab1_temperature()
    else:
        assert registry._resolve_tab1_temperature() == expected
    config.write_text("{", encoding="utf-8")
    if hash_case == "no_model":
        assert registry._resolve_tab1_temperature() == 1.0
    else:
        with pytest.raises(ValueError, match="Unregistered Tab 1 ONNX SHA-256"):
            registry._resolve_tab1_temperature()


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


def test_unflip_matches_continuous_reflection_and_preserves_cobb() -> None:
    width, height = 240.0, 480.0
    pts = np.zeros((17, 4, 2), dtype=np.float32)
    for i in range(17):
        cy = 40.0 + i * 24.0
        tilt = np.sin(i * 0.35) * 4.0
        cx = 120.0 + np.sin(i * 0.28) * 18.0
        pts[i, 0] = [cx - 14.0, cy - 5.0 - tilt]
        pts[i, 1] = [cx + 14.0, cy - 5.0 + tilt]
        pts[i, 2] = [cx - 14.0, cy + 5.0 - tilt]
        pts[i, 3] = [cx + 14.0, cy + 5.0 + tilt]
    xy = pts.reshape(68, 2)
    flipped = unflip_xray_landmarks(xy, width)
    tl, tr, bl, br = pts.transpose(1, 0, 2)
    expected = np.stack((tr, tl, br, bl), axis=1)
    expected[..., 0] = width - expected[..., 0]
    np.testing.assert_allclose(flipped, expected.reshape(68, 2), atol=1e-5)

    orig_cobb = compute_cobb_output(xy, width=width, height=height)
    flip_cobb = compute_cobb_output(flipped, width=width, height=height)
    assert flip_cobb["cobb_angles_deg"]["main_thoracic"] == pytest.approx(
        orig_cobb["cobb_angles_deg"]["main_thoracic"], abs=1e-4
    )
    assert flip_cobb["convexity_direction"] != orig_cobb["convexity_direction"]


def test_decode_outputs_with_uncertainty_heatmap_4d_and_non4d() -> None:
    runner = XRayLandmarkOnnx(infer_callable=lambda t: (np.zeros((1, 68, 2), dtype=np.float32), np.ones((1, 68), dtype=np.float32)))
    h_hm, w_hm = 32, 16
    yy, xx = np.mgrid[0:h_hm, 0:w_hm]
    peaked = np.zeros((1, 68, h_hm, w_hm), dtype=np.float32)
    flat = np.zeros((1, 68, h_hm, w_hm), dtype=np.float32)
    for idx in range(68):
        cy = 4.0 + (idx / 68.0) * 24.0
        cx = 8.0
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        peaked[0, idx] = 12.0 * np.exp(-d2 / 0.8)
        flat[0, idx] = 2.0 * np.exp(-d2 / 18.0)

    xy_p, conf_p = runner.decode_outputs(peaked)
    xy_p2, conf_p2, meta_p = runner.decode_outputs_with_uncertainty(peaked)
    xy_f, _, meta_f = runner.decode_outputs_with_uncertainty(flat)

    np.testing.assert_array_equal(xy_p, xy_p2)
    np.testing.assert_array_equal(conf_p, conf_p2)
    assert meta_p is not None and meta_p["source"] == "heatmap_4d"
    assert meta_f is not None and meta_f["source"] == "heatmap_4d"
    assert float(np.mean(meta_f["entropy_norm"])) > float(np.mean(meta_p["entropy_norm"]))
    assert float(np.mean(meta_f["spatial_std_norm"])) > float(np.mean(meta_p["spatial_std_norm"]))

    _, _, meta_non4d = runner.decode_outputs_with_uncertainty(
        {"landmarks_norm": np.zeros((1, 68, 2), dtype=np.float32), "confidences": np.ones((1, 68), dtype=np.float32)}
    )
    assert meta_non4d is None


@pytest.fixture
def cobb_landmarks() -> np.ndarray:
    xy = np.zeros((17, 4, 2), dtype=np.float32)
    for i in range(17):
        cy = 40.0 + i * 24.0
        cx = 128.0 + np.sin(i * 0.25) * 14.0
        xy[i, 0] = [cx - 14.0, cy - 5.0]
        xy[i, 1] = [cx + 14.0, cy - 5.0]
        xy[i, 2] = [cx - 14.0, cy + 5.0]
        xy[i, 3] = [cx + 14.0, cy + 5.0]
    return xy.reshape(68, 2)


def test_propagate_cobb_uncertainty_deterministic_monotone_and_fast(cobb_landmarks) -> None:
    import time

    cov_small = np.tile([1e-5, 0.0, 1e-5], (68, 1)).astype(np.float32)
    cov_large = 4.0 * cov_small

    t0 = time.perf_counter()
    out1 = propagate_cobb_uncertainty(cobb_landmarks, cov_small, 256.0, 512.0, n_samples=128, seed=42)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out2 = propagate_cobb_uncertainty(cobb_landmarks, cov_small, 256.0, 512.0, n_samples=128, seed=42)
    out_big = propagate_cobb_uncertainty(cobb_landmarks, cov_large, 256.0, 512.0, n_samples=128, seed=42)

    assert out1 == out2
    assert np.isfinite(out1["main_cobb_std_deg"]) and out1["main_cobb_std_deg"] > 0.0
    assert out_big["main_cobb_std_deg"] > out1["main_cobb_std_deg"]
    assert elapsed_ms < 25.0


def test_propagate_cobb_uncertainty_zero_covariance(cobb_landmarks) -> None:
    out = propagate_cobb_uncertainty(cobb_landmarks, np.zeros((68, 3)), 256.0, 512.0)
    assert out["main_cobb_std_deg"] == out["fixed_pair_std_deg"] == out["main_cobb_1_96_std_deg"] == 0.0


@pytest.mark.parametrize("rho", [-1.0, 1.0])
def test_propagate_cobb_uncertainty_singular_covariance(cobb_landmarks, rho) -> None:
    cov = np.tile([1e-5, rho * 1e-5, 1e-5], (68, 1))
    cov[0] = (0.0, 0.0, 1e-5)
    cov[1] = (1e-5, 0.0, 0.0)
    cov[2] = (0.0, 0.0, 0.0)
    result = propagate_cobb_uncertainty(cobb_landmarks, cov, 256.0, 512.0)
    assert np.isfinite(result["main_cobb_std_deg"])
    assert np.isfinite(result["fixed_pair_std_deg"])
    assert result["main_cobb_1_96_std_deg"] == pytest.approx(1.96 * result["main_cobb_std_deg"], abs=0.00015)


def test_propagate_cobb_uncertainty_requires_l5(cobb_landmarks) -> None:
    with pytest.raises(ValueError, match="L5 anchor"):
        propagate_cobb_uncertainty(cobb_landmarks, np.zeros((68, 3)), 256.0, 512.0, vertebra_indices=[0, 1, 2])


def test_estimate_xray_tta_uncertainty_and_analyze_xray_opt_in() -> None:
    img = np.full((256, 128), 110, dtype=np.uint8)
    for r in range(30, 220, 12):
        img[r : r + 4, 48:80] = 175
    base = np.zeros((17, 4, 2), dtype=np.float32)
    for i in range(17):
        cy = 24.0 + i * 12.0
        tilt = (i - 8) * 0.4
        base[i, 0] = [48.0, cy - 3.0 - tilt]
        base[i, 1] = [80.0, cy - 3.0 + tilt]
        base[i, 2] = [48.0, cy + 3.0 - tilt]
        base[i, 3] = [80.0, cy + 3.0 + tilt]
    xy68 = base.reshape(68, 2)
    conf68 = np.full(68, 0.99, dtype=np.float32)

    class _SymmetricMock:
        def predict(self, image: np.ndarray):
            if abs(float(np.mean(image)) - float(np.mean(img))) > 1e-3:
                return xy68.copy(), conf68
            # Flip test check: detect mirror via left-right edge marker we set below
            if float(image[0, 0]) > 200.0:
                return unflip_xray_landmarks(xy68, float(image.shape[1])), conf68
            return xy68.copy(), conf68

    img[0, 127] = 250  # flips to img[0, 0] == 250 under cv2.flip(..., 1)
    sym_res = estimate_xray_tta_uncertainty(img, _SymmetricMock(), xy_orig=xy68, conf_orig=conf68)
    assert sym_res["mean_flip_disagreement_norm"] == pytest.approx(0.0, abs=1e-6)
    assert sym_res["tta_cobb_std_deg"] == pytest.approx(0.0, abs=1e-4)

    class _PerturbedMock:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, image: np.ndarray):
            self.calls += 1
            out = xy68.copy()
            if self.calls == 1:
                unflipped = unflip_xray_landmarks(out, float(image.shape[1]))
                unflipped[1, 1] += 4.5  # tilt top-right corner of T1 -> changes Cobb angle
                return unflipped, conf68
            out[1, 1] -= float(self.calls) * 2.5
            return out, conf68

    pert_res = estimate_xray_tta_uncertainty(img, _PerturbedMock(), xy_orig=xy68, conf_orig=conf68)
    assert pert_res["mean_flip_disagreement_norm"] > 0.0
    assert pert_res["tta_cobb_std_deg"] > 0.0
    assert pert_res["tta_cobb_1_96_std_deg"] == pytest.approx(1.96 * pert_res["tta_cobb_std_deg"], abs=0.00015)
    assert "main_cobb_ci95_halfwidth_deg" not in pert_res
    assert len(pert_res["per_vertebra_flip_disagreement_norm"]) == 17

    class _DummyPassModel:
        def predict(self, image: np.ndarray):
            return xy68.copy(), conf68

    img_tex = img.copy()
    img_tex[::4, ::4] = 40
    out_default = analyze_xray(img_tex, apply_clahe=False, apply_pii_redaction=False, model=_DummyPassModel())
    out_tta = analyze_xray(
        img_tex, apply_clahe=False, apply_pii_redaction=False, model=_DummyPassModel(), enable_tta_uncertainty=True
    )
    assert out_default["cobb_uncertainty_deg"] is None
    assert out_tta["cobb_uncertainty_deg"] is not None
    assert out_tta["cobb_uncertainty_deg"]["method"] == "tta_flip_gamma_4pass"


def test_saerens_em_recovers_synthetic_label_shift_without_labels() -> None:
    rng = np.random.default_rng(7)
    pi_s = np.array([0.8, 0.1, 0.1], dtype=np.float64)
    pi_t_true = np.array([0.25, 0.20, 0.55], dtype=np.float64)
    means = np.array([[-2.2, 0.0], [0.0, 2.2], [2.2, 0.0]], dtype=np.float64)

    # Generate Bayes-optimal source posteriors on target features drawn from pi_t_true
    n = 3000
    y_t = rng.choice(3, size=n, p=pi_t_true)
    x_t = means[y_t] + rng.normal(scale=0.85, size=(n, 2))
    # Exact Gaussian log-density + log source prior -> calibrated source posterior P_s(y|x)
    log_num = -0.5 * np.sum((x_t[:, None, :] - means[None, :, :]) ** 2, axis=-1) / (0.85 ** 2) + np.log(pi_s)[None, :]
    log_num -= log_num.max(axis=1, keepdims=True)
    probs_s = np.exp(log_num)
    probs_s /= probs_s.sum(axis=1, keepdims=True)

    _, pi_t_est, iters = saerens_em_adapt(probs_s, pi_s, max_iter=200, tol=1e-7)
    assert iters >= 1
    assert float(np.sum(np.abs(pi_t_est - pi_t_true))) < 0.05


def test_tab2_tta_report_integrity() -> None:
    tab2 = _read_local_report(TAB2_REP)
    comparators = tab2["uncertainty_comparators"]
    expected_comps = {
        "confidence_uncertainty",
        "tta_flip_disagreement_norm",
        "tta_flip_cobb_diff_deg",
        "tta_spatial_std_norm",
        "tta_cobb_std_deg",
    }
    assert set(comparators.keys()) == expected_comps
    assert comparators["tta_cobb_std_deg"]["spearman_vs_main_cobb_err"] > comparators["confidence_uncertainty"]["spearman_vs_main_cobb_err"]
    assert "tta_interval_calibration" in tab2
    assert 0.0 <= tab2["tta_interval_calibration"]["within_1_96_mc_std_rate"] <= 1.0


def test_tab1_prior_shift_report_integrity() -> None:
    shift = _read_local_report(TAB1_SHIFT_REP)
    assert shift["model_sha256"] == LEGACY_NB2_SHA
    assert shift["split_integrity"]["val_test_overlap"] == 0
    assert shift["runtime_calibration_gate_status"] == "HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT"
    assert set(shift["test_set_methods"].keys()) == {
        "raw_T1",
        "val_temp_scaled",
        "raw_T1_plus_unsupervised_saerens_em",
        "val_temp_scaled_plus_unsupervised_saerens_em",
        "oracle_prior_shift_bound",
    }
    assert shift["test_set_methods"]["oracle_prior_shift_bound"]["deployment_status"] == "ORACLE_DIAGNOSTIC_ONLY_NEVER_DEPLOY"


def test_tab2_gate_c_final_recheck_reports_integrity() -> None:
    for rep_path in TAB2_GATE_C_RECHECKS:
        rep = _read_local_report(rep_path)
        assert rep["model_sha256"] == "d5a7826d4a205917ca8a1d0c351d89b695d24c6452eecc3463203475f0b28b9d"
        rt = rep["file_to_result_runtime"]
        assert rt["all"]["n"] == 24
        assert rt["all"]["p95_ms"] <= 1000.0
        assert rt["quality_accepted"]["p95_ms"] <= 1000.0


def test_tab3_ft1_cross_cadence_130views_report_integrity() -> None:
    rep = _read_local_report(TAB3_CROSS_CADENCE_REP)
    assert rep["pad_mode"] == "edge"
    assert rep["ort_threads"] == 1
    assert rep["total_views"] == 130
    assert len(rep["by_exercise"]) == 6
    assert rep["pooled_summary"]["views"] == 130
    assert len(rep["stepwise_parity_checks"]) == 2
    assert all(check["counts_match"] is True for check in rep["stepwise_parity_checks"])


def test_web_exercise_coach_ex2_prevents_idle_bent_elbow_rep_chatter() -> None:
    bent = np.array([85.0, 85.0, 90.0, 90.0, 175.0, 175.0, 175.0, 175.0, 5.0], dtype=np.float32)
    peak_v = np.array([155.0, 155.0, 150.0, 150.0, 175.0, 175.0, 175.0, 175.0, 5.0], dtype=np.float32)

    frozen_ex2 = ExerciseCoach(2)
    web_ex2 = WebExerciseCoach(2)
    for _ in range(30):
        frozen_ex2.update(bent)
        out = web_ex2.update(bent)
    # Frozen ExerciseCoach chatters on bent-elbow rest (eccentric == ret == metric < 100).
    assert frozen_ex2.total_reps == 15
    assert web_ex2.total_reps == 0
    assert out["fsm_state"] == "ECCENTRIC"

    # Genuine W -> V -> W cycle commits exactly 1 rep with frozen evaluation rules.
    for frame in (bent, bent, peak_v, peak_v, bent):
        web_ex2.update(frame)
    assert web_ex2.total_reps == 1
    assert web_ex2.correct_reps == 1

    # Other exercises delegate untouched to frozen ExerciseCoach.
    for ex_id in (1, 3, 4, 5, 6):
        c_frozen = ExerciseCoach(ex_id)
        c_web = WebExerciseCoach(ex_id)
        for frame in (bent, peak_v, bent):
            assert c_web.update(frame)["total_reps"] == c_frozen.update(frame)["total_reps"]


def test_ft1_adapter_ex2_aborted_lift_and_rest_do_not_leak_into_next_rep() -> None:
    """P1 regression: rest and aborted partial lifts must not poison FT-1 Ex2 scoring."""
    class _PassGeom:
        def run(self, names, inputs):
            pose = inputs["pose"]
            # Encode target 9-angle vector directly in pose[:, :9, 0]
            return [pose[:, :9, 0].astype(np.float32)]

    class _ZeroResid:
        def run(self, names, inputs):
            win = inputs["input"]
            return [np.zeros((len(win), 9), dtype=np.float32)]

    def _pose_with_angles(angles_9: list[float]) -> np.ndarray:
        pose = np.ones((17, 3), dtype=np.float32)
        pose[:9, 0] = angles_9
        return pose

    bent_clean = _pose_with_angles([85.0, 85.0, 90.0, 90.0, 175.0, 175.0, 175.0, 175.0, 5.0])
    partial_bad_trunk = _pose_with_angles([125.0, 125.0, 115.0, 115.0, 175.0, 175.0, 175.0, 175.0, 30.0])
    peak_clean = _pose_with_angles([155.0, 155.0, 150.0, 150.0, 175.0, 175.0, 175.0, 175.0, 5.0])

    adapter = Ft1WebCoachAdapter(_PassGeom(), _ZeroResid(), 2, dimensions=(640, 480), pad_mode="edge")
    for _ in range(120):
        _, _, out = adapter.update(bent_clean, use_calibrator=True, valid=True)
    assert out["total_reps"] == 0
    assert len(adapter._rep_pixel) == 1
    assert len(adapter._rep_integrated) == 1

    # Aborted lift (85 -> 125 with trunk=30 -> 85) followed by clean rep (155 -> 85)
    for frame in (bent_clean, partial_bad_trunk, bent_clean, peak_clean, bent_clean):
        _, _, out = adapter.update(frame, use_calibrator=True, valid=True)
    assert out["total_reps"] == 1
    assert out["correct_reps"] == 1
    assert out["wrong_reps"] == 0
