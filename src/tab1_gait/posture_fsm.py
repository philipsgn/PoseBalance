"""Rule based webcam posture screening for Tab 1 Steps 1–3."""
from __future__ import annotations

from copy import deepcopy
from enum import Enum
from typing import Any

import numpy as np

from src.core_vision.geometry_utils import compute_static_posture_metrics
from src.core_vision.quality_gate import QualityGate


class PostureState(str, Enum):
    IDLE = "IDLE"
    STEP1_FRONTAL_HOLD = "STEP1_FRONTAL_HOLD"
    STEP2_SIDE_90_HOLD = "STEP2_SIDE_90_HOLD"
    STEP3_SIDE_BEND_90 = "STEP3_SIDE_BEND_90"
    READY_FOR_STEP4 = "READY_FOR_STEP4"


class PostureScreeningFSM:
    """Three sequential, quality-gated posture checkpoints."""

    HOLD_SECONDS = 3.0

    def __init__(self, quality_gate: QualityGate | None = None):
        self.quality_gate = quality_gate or QualityGate()
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.state = PostureState.IDLE
        self._hold_started: float | None = None
        self._outputs: list[dict[str, Any] | None] = [None, None, None]
        return self._result()

    def step(self, pose_frame: dict[str, Any] | None, image: np.ndarray,
             timestamp: float | None = None, **kwargs: Any) -> dict[str, Any]:
        """Consume a frame. ``timestamp`` is monotonic seconds; ``timestamp_ms`` is accepted too."""
        if timestamp is None:
            timestamp = kwargs.get("timestamp_ms")
            timestamp = float(timestamp) / 1000.0 if timestamp is not None else 0.0
        now = float(timestamp)
        if self.state == PostureState.IDLE:
            self.state = PostureState.STEP1_FRONTAL_HOLD
        if self.state == PostureState.READY_FOR_STEP4:
            return self._result()

        is_side = self.state in (PostureState.STEP2_SIDE_90_HOLD, PostureState.STEP3_SIDE_BEND_90)
        gate = self.quality_gate.evaluate(image, pose_frame, domain="webcam_pose", side_profile=is_side)
        if not gate.accepted or pose_frame is None:
            self._hold_started = None
            return self._result(gate=gate.to_dict())
        metrics = compute_static_posture_metrics(pose_frame, input_mode="webcam_front")
        kps = {kp["name"]: kp for kp in pose_frame.get("keypoints", [])}
        current = self.state
        if current == PostureState.STEP1_FRONTAL_HOLD:
            # Frontal means both shoulder/hip pairs are visible and roughly level. Head tilt is deliberately ignored.
            frontal = (abs(kps["left_shoulder"]["x_norm"] - kps["right_shoulder"]["x_norm"]) > .08
                       and abs(kps["left_hip"]["x_norm"] - kps["right_hip"]["x_norm"]) > .05)
            frontal = frontal and metrics["shd_norm"]["value"] <= .20 and metrics["phd_norm"]["value"] <= .20
            valid = frontal
        elif current == PostureState.STEP2_SIDE_90_HOLD:
            # Side profile: bilateral landmarks overlap horizontally; measure the CVA from the selected side.
            shoulder_gap = abs(kps["left_shoulder"]["x_norm"] - kps["right_shoulder"]["x_norm"])
            hip_gap = abs(kps["left_hip"]["x_norm"] - kps["right_hip"]["x_norm"])
            valid = shoulder_gap <= .10 and hip_gap <= .10 and metrics["craniovertebral_angle_deg"] > 0
        else:
            # The user turns 90° side-on, then bends; a reduced shoulder–hip–knee angle indicates the bend.
            shoulder_gap = abs(kps["left_shoulder"]["x_norm"] - kps["right_shoulder"]["x_norm"])
            valid = shoulder_gap <= .10 and 20.0 <= metrics["side_forward_bend_angle_deg"] <= 150.0

        if not valid:
            self._hold_started = None
            return self._result(gate=gate.to_dict(), posture_output=metrics)
        if self._hold_started is None:
            self._hold_started = now
        elapsed = max(0.0, now - self._hold_started)
        if elapsed >= self.HOLD_SECONDS:
            output = deepcopy(metrics)
            output["input_mode"] = "webcam_front" if current == PostureState.STEP1_FRONTAL_HOLD else "webcam_side"
            self._outputs[int(current == PostureState.STEP2_SIDE_90_HOLD) + 2 * int(current == PostureState.STEP3_SIDE_BEND_90)] = output
            self._hold_started = None
            self.state = {
                PostureState.STEP1_FRONTAL_HOLD: PostureState.STEP2_SIDE_90_HOLD,
                PostureState.STEP2_SIDE_90_HOLD: PostureState.STEP3_SIDE_BEND_90,
                PostureState.STEP3_SIDE_BEND_90: PostureState.READY_FOR_STEP4,
            }[current]
        return self._result(gate=gate.to_dict(), posture_output=metrics, hold_elapsed_s=elapsed)

    def _result(self, **extra: Any) -> dict[str, Any]:
        states = (PostureState.STEP1_FRONTAL_HOLD, PostureState.STEP2_SIDE_90_HOLD, PostureState.STEP3_SIDE_BEND_90)
        checkpoints = []
        for i, state in enumerate(states):
            status = "PASS" if self._outputs[i] is not None else "PENDING"
            checkpoints.append({"number": i + 1, "status": status})
        result = {"state": self.state.value, "checkpoints": checkpoints,
                  "posture_outputs": deepcopy(self._outputs),
                  "posture_output": deepcopy(self._outputs[max(0, min(2, states.index(self.state) if self.state in states else 2))] if self.state == PostureState.READY_FOR_STEP4 else None)}
        result.update(extra)
        return result
