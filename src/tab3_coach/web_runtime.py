"""WebApp streams layered on the frozen Phase 4 Tab 3 runtime."""
from __future__ import annotations

from collections import deque
from copy import copy

import numpy as np

from .angles_2d import ANGLE_NAMES, EXERCISE_META
from .calibrator import (
    WINDOW_SIZE,
    AngleCalibratorOnnx,
    build_calibrator_window as build_frozen_window,
    coco17_joint_confidences_to_angles9,
)
from .exercise_fsm import CHECKPOINT_LABELS, ExerciseCoach, _evaluate
from .ft1_checkpoint_onnx import Ft1CheckpointOnnx, score_ft1_rep


class WebExerciseCoach(ExerciseCoach):
    """WebApp coach wrapper that suppresses Ex2 Arm V-W bent-elbow rest chatter.

    Frozen Phase 4 ``exercise_fsm.py`` defines both ``eccentric`` and ``ret`` for
    Ex2 as ``mean_elbow < 100 deg``, which toggles ECCENTRIC->CONCENTRIC every
    two frames when resting below 100 deg. Require reaching PEAK (>145 deg)
    before a return below 100 deg commits a repetition, keeping all frozen
    thresholds and Phase 4 SHA-256 locks intact.
    """

    def update(self, angles9, latency_ms=0.0):
        if (
            self.exercise_id == 2
            and not self.safety["exercise_locked"]
            and not self.safety["forward_blocked"]
            and self._active
            and self.state == "ECCENTRIC"
        ):
            a = np.asarray(angles9, dtype=np.float32).reshape(9)
            metric = float(np.mean(a[:2]))
            if metric < 100.0:
                self._rep_frames = [a]
                checks = _evaluate(self.exercise_id, a)
                display_checks = self._last_checks if (self._last_checks is not None and not self._active) else checks
                statuses = ["GREEN" if c else "RED" if self.total_reps else "GRAY" for c in display_checks]
                meta = EXERCISE_META[self.exercise_id]
                return {
                    "schema": "ExerciseCoachOutput",
                    "dataset_grounding": "REHAB24-6",
                    "exercise": meta["name"],
                    "cobb_warning_threshold_deg": 25.0,
                    "cobb_lock_threshold_deg": 40.0,
                    "safety_tier": self.safety["safety_tier"],
                    "exercise_locked": self.safety["exercise_locked"],
                    "forward_blocked": self.safety["forward_blocked"],
                    "observable_2d_angle_deg": float(metric),
                    "calibrated_3d_angle_deg": None,
                    "axial_rotation_predicted": False,
                    "fsm_state": self.state,
                    "valid_rep_count": self.correct_reps,
                    "total_reps": self.total_reps,
                    "correct_reps": self.correct_reps,
                    "wrong_reps": self.wrong_reps,
                    "rep_label": f"Rep {self.total_reps}/{self.target_reps} \u00b7 \u0111\u00fang {self.correct_reps} \u00b7 sai {self.wrong_reps}",
                    "angles": dict(zip(ANGLE_NAMES, map(float, a))),
                    "checkpoints": [
                        {"number": i + 1, "name": n, "status": statuses[i]}
                        for i, n in enumerate(CHECKPOINT_LABELS[self.exercise_id])
                    ],
                    "active_error_joints": [ANGLE_NAMES[i] for i, c in enumerate(display_checks) if not c],
                    "safety_guardrail_flags": [self.safety["safety_tier"]] if self.safety["safety_tier"] != "NORMAL" else [],
                    "anatomy_loop_path": meta["anatomy_loop_path"],
                    "recommended_camera_deg": meta["recommended_camera_deg"],
                    "latency_ms": float(latency_ms),
                }
        return super().update(angles9, latency_ms=latency_ms)


def _validate_pad_mode(pad_mode):
    if pad_mode not in ("zero", "edge"):
        raise ValueError("pad_mode must be 'zero' or 'edge'")


def build_calibrator_window(angles_history, conf_history, exercise_id, window_size=WINDOW_SIZE, *, pad_mode="zero"):
    """Build the frozen window and optionally repeat its oldest row into the padding."""
    _validate_pad_mode(pad_mode)
    window = build_frozen_window(angles_history, conf_history, exercise_id, window_size)
    if pad_mode == "edge":
        n_frames = np.asarray(angles_history).size // 9
        if 0 < n_frames < window_size:
            start = window_size - n_frames
            window[:, :start, :] = window[:, start:start + 1, :]
    return window


class WebAngleCalibratorOnnx(AngleCalibratorOnnx):
    """NB4 inference with optional edge padding and one history per connection."""

    def __init__(self, model_path="models/tab3_angle_calib.onnx", *, window_size=WINDOW_SIZE,
                 session=None, infer_callable=None, allow_passthrough=True, pad_mode="zero"):
        _validate_pad_mode(pad_mode)
        if model_path is None and session is None and infer_callable is None and not allow_passthrough:
            raise FileNotFoundError(model_path)
        super().__init__(
            "" if model_path is None else model_path,
            window_size=window_size,
            session=session,
            infer_callable=infer_callable,
            allow_passthrough=allow_passthrough,
        )
        self.pad_mode = pad_mode

    def new_stream(self):
        """Share the inference engine without sharing causal history."""
        stream = copy(self)
        stream._buffer = deque(maxlen=self.window_size)
        stream._conf_buffer = deque(maxlen=self.window_size)
        return stream

    def predict_step(self, angles_9, conf_9=None, exercise_id=1):
        if self.pad_mode == "zero":
            return super().predict_step(angles_9, conf_9, exercise_id)

        angles = np.asarray(angles_9, dtype=np.float32).reshape(9)
        confidence = np.ones(9, np.float32) if conf_9 is None else np.asarray(conf_9, dtype=np.float32).reshape(9)
        self._buffer.append(angles.copy())
        self._conf_buffer.append(confidence.copy())
        window = build_calibrator_window(
            list(self._buffer), list(self._conf_buffer), exercise_id, self.window_size, pad_mode=self.pad_mode
        )
        residual = np.zeros(9, dtype=np.float32)
        if self._infer is not None:
            residual = np.asarray(self._infer(window), dtype=np.float32).reshape(-1, 9)[0]
        elif self._session is not None:
            input_name = self._input_name or self._session.get_inputs()[0].name
            output = self._session.run(None, {input_name: window})[0]
            residual = np.asarray(output, dtype=np.float32).reshape(-1, 9)[0]
        calibrated = np.clip(angles + residual, 0.0, 180.0).astype(np.float32)
        return calibrated, {
            "passthrough": self.passthrough,
            "axial_rotation_predicted": False,
            "residual_deg": residual.copy(),
            "window_size": self.window_size,
        }


class WebFt1CheckpointOnnx(Ft1CheckpointOnnx):
    """Streaming FT-1 with the frozen geometry, residual scales and rep scorer."""

    def __init__(self, geometry_session, residual_session, exercise_id, dimensions, *, pad_mode="zero"):
        _validate_pad_mode(pad_mode)
        super().__init__(geometry_session, residual_session, exercise_id, dimensions)
        self.pad_mode = pad_mode

    def step(self, pose_frame, *, valid=True):
        if self.pad_mode == "zero":
            return super().step(pose_frame, valid=valid)

        pose = np.asarray(pose_frame, dtype=np.float32)
        pixel = self.pixel_angles(pose[None, ...])[0]
        confidence = coco17_joint_confidences_to_angles9(pose)
        if not valid:
            confidence.fill(0)
        self._angles.append(pixel)
        self._confidence.append(confidence)
        window = build_calibrator_window(
            list(self._angles), list(self._confidence), self.exercise, pad_mode=self.pad_mode
        )
        return pixel, self.calibrated_angles(pixel[None, ...], window)[0]


class Ft1WebCoachAdapter:
    """Pair streaming FT-1 ONNX angles with ExerciseCoach and 3 fixed pixel checkpoints."""

    def __init__(
        self,
        geometry_session,
        residual_session,
        exercise_id,
        dimensions=(640, 480),
        *,
        target_reps=10,
        cobb_deg=None,
        film_scope_status="FULL_SPINE_OK",
        pad_mode="edge",
    ):
        self.ft1 = WebFt1CheckpointOnnx(
            geometry_session, residual_session, exercise_id, dimensions, pad_mode=pad_mode
        )
        self._cobb_deg = cobb_deg
        self._film_scope_status = film_scope_status
        self.coach = WebExerciseCoach(
            exercise_id,
            target_reps=target_reps,
            cobb_deg=cobb_deg,
            film_scope_status=film_scope_status,
        )
        self._rep_pixel: list[np.ndarray] = []
        self._rep_integrated: list[np.ndarray] = []
        self._last_rep_eval: dict | None = None

    def reset(self):
        self.ft1.reset()
        self.coach = WebExerciseCoach(
            self.coach.exercise_id,
            target_reps=self.coach.target_reps,
            cobb_deg=self._cobb_deg,
            film_scope_status=self._film_scope_status,
        )
        self._rep_pixel.clear()
        self._rep_integrated.clear()
        self._last_rep_eval = None

    def update(self, pose_17x3, *, use_calibrator=True, valid=True, latency_ms=0.0, dimensions=None):
        if dimensions is not None:
            dims = np.asarray(dimensions, dtype=np.float32)
            if dims.shape == (2,) and np.isfinite(dims).all() and (dims > 0).all():
                self.ft1.dimensions = dims
        pixel, integrated = self.ft1.step(pose_17x3, valid=valid)
        active = integrated if use_calibrator else pixel
        was_active = self.coach._active
        prev_total = self.coach.total_reps
        prev_correct = self.coach.correct_reps
        out = self.coach.update(active, latency_ms=latency_ms)

        if not was_active and self.coach._active:
            self._rep_pixel = [pixel.copy()]
            self._rep_integrated = [integrated.copy()]
        elif self.coach._active:
            if len(self.coach._rep_frames) == 1:
                self._rep_pixel = [pixel.copy()]
                self._rep_integrated = [integrated.copy()]
            else:
                self._rep_pixel.append(pixel.copy())
                self._rep_integrated.append(integrated.copy())
        elif out["total_reps"] > prev_total:
            self._rep_pixel.append(pixel.copy())
            self._rep_integrated.append(integrated.copy())
            if use_calibrator and len(self._rep_pixel) > 0:
                ft1_eval = score_ft1_rep(
                    self.coach.exercise_id,
                    np.asarray(self._rep_pixel, dtype=np.float32),
                    np.asarray(self._rep_integrated, dtype=np.float32),
                )
                if ft1_eval is not None:
                    self._last_rep_eval = ft1_eval
                    base_correct = self.coach.correct_reps > prev_correct
                    ft1_correct = bool(ft1_eval["correct"])
                    if ft1_correct != base_correct:
                        if ft1_correct:
                            self.coach.correct_reps += 1
                            self.coach.wrong_reps = max(0, self.coach.wrong_reps - 1)
                        else:
                            self.coach.correct_reps = max(0, self.coach.correct_reps - 1)
                            self.coach.wrong_reps += 1
                    checks = list(ft1_eval["metrics"]["checkpoints_passed"])
                    self.coach._last_checks = checks
                    statuses = ["GREEN" if c else "RED" for c in checks]
                    out["correct_reps"] = self.coach.correct_reps
                    out["valid_rep_count"] = self.coach.correct_reps
                    out["wrong_reps"] = self.coach.wrong_reps
                    out["rep_label"] = (
                        f"Rep {self.coach.total_reps}/{self.coach.target_reps}"
                        f" · đúng {self.coach.correct_reps} · sai {self.coach.wrong_reps}"
                    )
                    out["checkpoints"] = [
                        {"number": i + 1, "name": n, "status": statuses[i]}
                        for i, n in enumerate(CHECKPOINT_LABELS[self.coach.exercise_id])
                    ]
                    out["active_error_joints"] = [
                        ANGLE_NAMES[i] for i, c in enumerate(checks) if not c
                    ]
            self._rep_pixel.clear()
            self._rep_integrated.clear()
        elif not self.coach._active:
            self._rep_pixel.clear()
            self._rep_integrated.clear()

        if self._last_rep_eval is not None and not self.coach._active and out["total_reps"] > 0:
            checks = list(self._last_rep_eval["metrics"]["checkpoints_passed"])
            statuses = ["GREEN" if c else "RED" for c in checks]
            out["checkpoints"] = [
                {"number": i + 1, "name": n, "status": statuses[i]}
                for i, n in enumerate(CHECKPOINT_LABELS[self.coach.exercise_id])
            ]
            out["active_error_joints"] = [ANGLE_NAMES[i] for i, c in enumerate(checks) if not c]
        return pixel, integrated, out

