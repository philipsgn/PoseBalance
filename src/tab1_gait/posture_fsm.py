"""Rule based webcam posture screening for Tab 1 Steps 1–4."""
from __future__ import annotations

from copy import deepcopy
from enum import Enum
import math
from typing import Any

import numpy as np

from src.core_vision.geometry_utils import (
    best_profile_side, compute_angle_deg, compute_static_posture_metrics, compute_trunk_tilt_deg,
    standing_alignment_proxies, summarize_posture_hold,
)
from src.core_vision.quality_gate import QualityGate


class PostureState(str, Enum):
    IDLE = "IDLE"
    STEP1_FRONTAL_HOLD = "STEP1_FRONTAL_HOLD"
    STEP2_REAR_HOLD = "STEP2_REAR_HOLD"
    STEP3_SIDE_90_HOLD = "STEP3_SIDE_90_HOLD"
    STEP4_SIDE_BEND_90 = "STEP4_SIDE_BEND_90"
    READY_FOR_STEP5 = "READY_FOR_STEP5"


POSTURE_STEPS = (
    PostureState.STEP1_FRONTAL_HOLD, PostureState.STEP2_REAR_HOLD,
    PostureState.STEP3_SIDE_90_HOLD, PostureState.STEP4_SIDE_BEND_90,
)
STANDING_PROXIES = ("knee_height_diff_norm", "pelvis_to_ankles_offset_norm")
STANDING_METRICS = ("shd_norm", "phd_norm", "trunk_tilt", *STANDING_PROXIES)
METRICS_BY_STEP = (
    STANDING_METRICS,
    STANDING_METRICS,
    ("craniovertebral_angle_deg",),
    ("side_forward_bend_angle_deg",),
)


class PostureScreeningFSM:
    """Four sequential, quality-gated posture checkpoints."""

    HOLD_SECONDS = 3.0
    COOLDOWN_SECONDS = 1.75
    MAX_FRAME_GAP_SECONDS = .50
    MAX_DRIFT_TORSO_RATIO = .08

    def __init__(self, quality_gate: QualityGate | None = None):
        self.quality_gate = quality_gate or QualityGate()
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.state = PostureState.IDLE
        self._hold_started: float | None = None
        self._hold_anchor = None
        self._hold_samples = []
        self._last_timestamp = None
        self._cooldown_until = 0.0
        self._outputs: list[dict[str, Any] | None] = [None] * 4
        return self._result()

    def snapshot(self):
        return self._result()

    def _clear_hold(self):
        self._hold_started = None
        self._hold_anchor = None
        self._hold_samples = []

    def step(self, pose_frame: dict[str, Any] | None, image: np.ndarray,
             timestamp: float | None = None, **kwargs: Any) -> dict[str, Any]:
        """Consume a frame. ``timestamp`` is monotonic seconds; ``timestamp_ms`` is accepted too."""
        if timestamp is None:
            timestamp = kwargs.get("timestamp_ms")
            timestamp = float(timestamp) / 1000.0 if timestamp is not None else 0.0
        now = float(timestamp)
        if not math.isfinite(now) or (self._last_timestamp is not None and now <= self._last_timestamp):
            self._clear_hold()
            return self._result(hold_status="FRAME_GAP")
        if self._last_timestamp is not None and now - self._last_timestamp > self.MAX_FRAME_GAP_SECONDS:
            self._clear_hold()
        self._last_timestamp = now
        if self.state == PostureState.IDLE:
            self.state = PostureState.STEP1_FRONTAL_HOLD
        if now < self._cooldown_until:
            return self._result(cooldown_remaining_s=self._cooldown_until - now)
        if self.state == PostureState.READY_FOR_STEP5:
            return self._result(gait_ready=True)

        current = self.state
        is_bend = current == PostureState.STEP4_SIDE_BEND_90
        is_side = current == PostureState.STEP3_SIDE_90_HOLD or is_bend
        kps = {kp["name"]: kp for kp in (pose_frame or {}).get("keypoints", [])}
        profile_side = best_profile_side(kps, ("shoulder", "hip", "knee", "ankle")) if is_bend else None
        gate = self.quality_gate.evaluate(image, pose_frame, domain="webcam_pose",
                                          side_profile=is_side, full_scan=True,
                                          scan_profile_side=profile_side)
        if not gate.accepted or pose_frame is None:
            self._clear_hold()
            evidence = gate.to_dict()
            if is_bend and gate.rejection_reasons == ["INSUFFICIENT_JOINT_VISIBILITY"]:
                evidence["user_prompt_vi"] = "Xoay nghiêng và để camera thấy vai, hông, gối và cổ chân cùng một phía."
            elif current == PostureState.STEP3_SIDE_90_HOLD and gate.rejection_reasons == ["INSUFFICIENT_JOINT_VISIBILITY"]:
                evidence["user_prompt_vi"] = "Camera chưa nhận đủ mốc hai bên. Giữ người nhìn ngang, bước chân xa lệch nhẹ trước hoặc sau và thả lỏng tay."
            return self._result(gate=evidence)
        height, width = image.shape[:2]
        names = QualityGate.CORE_JOINT_NAMES
        if is_bend:
            names = QualityGate.LEFT_CHAIN if profile_side == "left" else QualityGate.RIGHT_CHAIN
        points = np.array([(kps[name]["x_norm"] * width, kps[name]["y_norm"] * height)
                           for name in names])
        torso_axis = points[0] - points[1] if is_bend else points[:2].mean(axis=0) - points[2:4].mean(axis=0)
        torso = float(np.linalg.norm(torso_axis))
        if torso < .05 * height:
            self._clear_hold()
            return self._result(gate=gate.to_dict(), hold_status="ALIGN")
        if is_bend:
            shoulder, hip, knee, ankle = points
            tilt = compute_trunk_tilt_deg(shoulder, hip)
            bend = compute_angle_deg(shoulder, hip, knee)
            metrics = {
                "schema": "StaticPostureOutput", "input_mode": "webcam_side",
                "shd_norm": None, "phd_norm": None, "craniovertebral_angle_deg": None,
                "trunk_tilt": {"value": round(tilt, 3), "unit": "degrees"},
                "side_forward_bend_angle_deg": round(bend, 3),
                "disclaimer": "Non-diagnostic geometric estimate; does not replace physician diagnosis.",
            }
        else:
            metrics = compute_static_posture_metrics(
                pose_frame, input_mode=("webcam_side" if is_side else "webcam_rear"
                            if current == PostureState.STEP2_REAR_HOLD else "webcam_front"),
                image_size=(width, height))
        if current in POSTURE_STEPS[:2]:
            metrics.update(standing_alignment_proxies(points, torso))
            # MediaPipe uses anatomical left/right in unmirrored camera coordinates.
            direction = 1 if current == PostureState.STEP1_FRONTAL_HOLD else -1
            shoulder_span = kps["left_shoulder"]["x_norm"] - kps["right_shoulder"]["x_norm"]
            hip_span = kps["left_hip"]["x_norm"] - kps["right_hip"]["x_norm"]
            valid = (direction * shoulder_span > .08 and direction * hip_span > .05
                     and metrics["shd_norm"]["value"] <= .20 and metrics["phd_norm"]["value"] <= .20
                     and metrics["trunk_tilt"]["value"] <= 20.0)
        elif current == PostureState.STEP3_SIDE_90_HOLD:
            # Side profile: bilateral landmarks overlap horizontally; measure the CVA from the selected side.
            shoulder_gap = abs(kps["left_shoulder"]["x_norm"] - kps["right_shoulder"]["x_norm"])
            hip_gap = abs(kps["left_hip"]["x_norm"] - kps["right_hip"]["x_norm"])
            profile_side = best_profile_side(kps, ("ear", "shoulder"))
            ear = kps.get(f"{profile_side}_ear", {})
            valid = (shoulder_gap <= .075 and hip_gap <= .045
                     and metrics["trunk_tilt"]["value"] <= 20.0
                     and ear.get("confidence", 0.0) >= .5
                     and ear.get("y_norm", 1.0) < kps[f"{profile_side}_shoulder"]["y_norm"]
                     and metrics["craniovertebral_angle_deg"] > 0)
        else:
            # The user turns 90° side-on, then bends; a reduced shoulder–hip–knee angle indicates the bend.
            far_side = "right" if profile_side == "left" else "left"
            far = kps.get(f"{far_side}_shoulder", {})
            side_aligned = (far.get("confidence", 0.0) < .5
                            or abs(shoulder[0] / width - far["x_norm"]) <= .10)
            valid = (side_aligned and 70.0 <= bend <= 115.0 and tilt >= 60.0
                     and hip[1] < knee[1] < ankle[1])

        if not valid:
            self._clear_hold()
            return self._result(gate=gate.to_dict(), hold_status="ALIGN")
        if current == PostureState.STEP3_SIDE_90_HOLD:
            points = np.vstack((points, (ear["x_norm"] * width, ear["y_norm"] * height)))
        if self._hold_anchor is not None:
            anchor, anchor_torso, anchor_side = self._hold_anchor
            drift = np.linalg.norm(points - anchor, axis=1).max() / anchor_torso
            if drift > self.MAX_DRIFT_TORSO_RATIO or profile_side != anchor_side:
                self._clear_hold()
                return self._result(gate=gate.to_dict(), hold_status="MOVING")
        if self._hold_started is None:
            self._hold_started = now
            self._hold_anchor = (points, torso, profile_side)
        self._hold_samples.append(metrics)
        elapsed = max(0.0, now - self._hold_started)
        if elapsed >= self.HOLD_SECONDS:
            index = POSTURE_STEPS.index(current)
            output = summarize_posture_hold(
                self._hold_samples, METRICS_BY_STEP[index], report_only=STANDING_PROXIES,
            )
            self._clear_hold()
            if not output["stability_ok"]:
                return self._result(gate=gate.to_dict(), hold_status="UNSTABLE", posture_output=output)
            self._outputs[index] = output
            self._cooldown_until = now + self.COOLDOWN_SECONDS
            self.state = POSTURE_STEPS[index + 1] if index + 1 < len(POSTURE_STEPS) else PostureState.READY_FOR_STEP5
            return self._result(gate=gate.to_dict(), completed_step=index + 1,
                                measurement_side=profile_side, measurement_frame=metrics,
                                cooldown_remaining_s=self.COOLDOWN_SECONDS)
        return self._result(gate=gate.to_dict(), posture_output=metrics, hold_elapsed_s=elapsed)

    def _result(self, **extra: Any) -> dict[str, Any]:
        checkpoints = []
        for i in range(len(POSTURE_STEPS)):
            status = "PASS" if self._outputs[i] is not None else "PENDING"
            checkpoints.append({"number": i + 1, "status": status})
        result = {"state": self.state.value, "checkpoints": checkpoints,
                  "posture_outputs": deepcopy(self._outputs),
                  "posture_output": None, "hold_elapsed_s": 0.0, "gait_ready": False,
                  "cooldown_remaining_s": 0.0}
        result.update(extra)
        return result
