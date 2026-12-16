"""Opt-in FT-1 ONNX angle stream and three-checkpoint repetition scorer."""
from __future__ import annotations

from collections import deque

import numpy as np

from .angles_2d import ANGLE_NAMES, EXERCISE_META
from .calibrator import WINDOW_SIZE, build_calibrator_window, coco17_joint_confidences_to_angles9
from .exercise_fsm import CHECKPOINT_LABELS, ExerciseCoach, evaluate_rep_correctness

PIXEL_CHECKPOINTS = {2: 2, 5: 0, 6: 1}
_LIMB_RESIDUAL_SCALES = np.array([0.5] * 8 + [0.0], dtype=np.float32)


def score_ft1_rep(exercise_id, pixel_angles, integrated_angles, subtype="", *, valid=None):
    """Score an existing rep interval through the original FSM checkpoint rules."""
    pixel = np.asarray(pixel_angles, dtype=np.float32)
    integrated = np.asarray(integrated_angles, dtype=np.float32)
    if pixel.ndim != 2 or pixel.shape[1] != 9 or integrated.shape != pixel.shape:
        raise ValueError("The two angle streams must have equal shape (T, 9)")
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != (len(pixel),):
            raise ValueError("Expected one validity value per frame")
        pixel, integrated = pixel[mask], integrated[mask]
    if not len(pixel):
        return None
    exercise = int(exercise_id)
    if exercise not in CHECKPOINT_LABELS:
        raise ValueError("exercise_id must be in 1..6")
    result = evaluate_rep_correctness(exercise, integrated, subtype)
    index = PIXEL_CHECKPOINTS.get(exercise)
    if index is None:
        return result
    fixed = evaluate_rep_correctness(exercise, pixel, subtype)
    checks = result["metrics"]["checkpoints_passed"]
    checks[index] = fixed["metrics"]["checkpoints_passed"][index]
    result["correct"] = int(all(checks))
    result["failed_checkpoints"] = [
        {"number": i, "name": name}
        for i, (name, passed) in enumerate(zip(CHECKPOINT_LABELS[exercise], checks), 1)
        if not passed
    ]
    return result


class Ft1CheckpointOnnx:
    """Use the frozen geometry and residual sessions on one recording at a time."""

    def __init__(self, geometry_session, residual_session, exercise_id, dimensions, *, pad_mode="zero"):
        if pad_mode not in {"zero", "edge"}:
            raise ValueError("pad_mode must be 'zero' or 'edge'")
        self.geometry = geometry_session
        self.residual = residual_session
        self.exercise = int(exercise_id)
        self.pad_mode = str(pad_mode)
        self.dimensions = np.asarray(dimensions, dtype=np.float32)
        if self.exercise not in CHECKPOINT_LABELS:
            raise ValueError("exercise_id must be in 1..6")
        if self.dimensions.shape != (2,) or not np.isfinite(self.dimensions).all() or (self.dimensions <= 0).any():
            raise ValueError("Expected positive upright image width and height")
        self._angles = deque(maxlen=WINDOW_SIZE)
        self._confidence = deque(maxlen=WINDOW_SIZE)

    def reset(self):
        self._angles.clear()
        self._confidence.clear()

    def pixel_angles(self, pose_frames):
        pose = np.asarray(pose_frames, dtype=np.float32)
        if pose.ndim != 3 or pose.shape[1:] != (17, 3):
            raise ValueError("Expected COCO-17 frames with shape (T, 17, 3)")
        dimensions = np.broadcast_to(self.dimensions, (len(pose), 2)).copy()
        return self.geometry.run(["angles_deg"], {"pose": pose, "dimensions": dimensions})[0]

    def calibrated_angles(self, pixel_angles, windows):
        residual = self.residual.run(["residual_deg"], {"input": windows})[0]
        return np.clip(pixel_angles + _LIMB_RESIDUAL_SCALES * residual, 0.0, 180.0)

    def step(self, pose_frame, *, valid=True):
        pose = np.asarray(pose_frame, dtype=np.float32)
        pixel = self.pixel_angles(pose[None, ...])[0]
        conf = coco17_joint_confidences_to_angles9(pose)
        if not valid:
            conf.fill(0)
        self._angles.append(pixel)
        self._confidence.append(conf)
        window = build_calibrator_window(
            list(self._angles), list(self._confidence), self.exercise, pad_mode=self.pad_mode
        )
        return pixel, self.calibrated_angles(pixel[None, ...], window)[0]

    def score_rep(self, pixel_angles, integrated_angles, subtype="", *, valid=None):
        return score_ft1_rep(self.exercise, pixel_angles, integrated_angles, subtype, valid=valid)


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
        self.ft1 = Ft1CheckpointOnnx(
            geometry_session, residual_session, exercise_id, dimensions, pad_mode=pad_mode
        )
        self._cobb_deg = cobb_deg
        self._film_scope_status = film_scope_status
        self.coach = ExerciseCoach(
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
        self.coach = ExerciseCoach(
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

