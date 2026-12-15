"""Opt-in FT-1 ONNX angle stream and three-checkpoint repetition scorer."""
from __future__ import annotations

from collections import deque

import numpy as np

from .calibrator import WINDOW_SIZE, build_calibrator_window, coco17_joint_confidences_to_angles9
from .exercise_fsm import CHECKPOINT_LABELS, evaluate_rep_correctness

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

    def __init__(self, geometry_session, residual_session, exercise_id, dimensions):
        self.geometry = geometry_session
        self.residual = residual_session
        self.exercise = int(exercise_id)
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
        window = build_calibrator_window(list(self._angles), list(self._confidence), self.exercise)
        return pixel, self.calibrated_angles(pixel[None, ...], window)[0]

    def score_rep(self, pixel_angles, integrated_angles, subtype="", *, valid=None):
        return score_ft1_rep(self.exercise, pixel_angles, integrated_angles, subtype, valid=valid)

