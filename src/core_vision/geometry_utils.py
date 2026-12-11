"""Rule-based anatomical geometry helpers strictly enforcing normalized ratios and degrees."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def compute_angle_deg(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Compute interior angle ABC in degrees [0, 180] with vertex at b."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    pc = np.asarray(c, dtype=np.float64)
    ba = pa - pb
    bc = pc - pb
    norm_prod = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm_prod <= 1e-9:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / norm_prod, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def normalized_height_diff(y_left: float, y_right: float, torso_len: float) -> float:
    """Compute absolute vertical landmark difference normalized by torso length (never cm/mm)."""
    if torso_len <= 1e-6:
        raise ValueError(f"torso_len must be > 1e-6 to normalize posture ratio, got {torso_len}")
    return abs(float(y_left) - float(y_right)) / float(torso_len)


def compute_trunk_tilt_deg(mid_shoulder: Sequence[float], mid_hip: Sequence[float]) -> float:
    """Compute lateral/sagittal trunk inclination angle in degrees from vertical axis."""
    dx = abs(float(mid_shoulder[0]) - float(mid_hip[0]))
    dy = abs(float(mid_hip[1]) - float(mid_shoulder[1]))
    if dx + dy <= 1e-9:
        return 0.0
    return float(math.degrees(math.atan2(dx, max(dy, 1e-9))))


def compute_craniovertebral_angle_deg(ear: Sequence[float], shoulder: Sequence[float]) -> float:
    """Compute Craniovertebral Angle between Ear-Shoulder vector and horizontal axis (degrees)."""
    dx = abs(float(ear[0]) - float(shoulder[0]))
    dy = abs(float(shoulder[1]) - float(ear[1]))
    if dx + dy <= 1e-9:
        return 0.0
    return float(math.degrees(math.atan2(dy, max(dx, 1e-9))))


def _kp_by_name(pose_frame: dict[str, Any]) -> dict[str, dict[str, float]]:
    return {kp["name"]: kp for kp in pose_frame["keypoints"]}


def compute_static_posture_metrics(
    pose_frame: dict[str, Any],
    input_mode: str = "webcam_front",
) -> dict[str, Any]:
    """Evaluate Tab 1 geometric posture indicators matching StaticPostureOutput contract."""
    kps = _kp_by_name(pose_frame)
    ls, rs = kps["left_shoulder"], kps["right_shoulder"]
    lh, rh = kps["left_hip"], kps["right_hip"]

    mid_sh = ((ls["x_norm"] + rs["x_norm"]) * 0.5, (ls["y_norm"] + rs["y_norm"]) * 0.5)
    mid_hp = ((lh["x_norm"] + rh["x_norm"]) * 0.5, (lh["y_norm"] + rh["y_norm"]) * 0.5)
    torso_len = math.hypot(mid_sh[0] - mid_hp[0], mid_sh[1] - mid_hp[1])

    shd_norm = normalized_height_diff(ls["y_norm"], rs["y_norm"], torso_len)
    phd_norm = normalized_height_diff(lh["y_norm"], rh["y_norm"], torso_len)
    trunk_tilt_deg = compute_trunk_tilt_deg(mid_sh, mid_hp)

    # Choose higher-confidence side for side profile metrics (CVA & 90-deg side forward bend)
    use_left = (ls["confidence"] + lh["confidence"]) >= (rs["confidence"] + rh["confidence"])
    ear = kps["left_ear"] if use_left else kps["right_ear"]
    sh = ls if use_left else rs
    hp = lh if use_left else rh
    kn = kps["left_knee"] if use_left else kps["right_knee"]

    cva_deg = compute_craniovertebral_angle_deg((ear["x_norm"], ear["y_norm"]), (sh["x_norm"], sh["y_norm"]))
    bend_deg = compute_angle_deg(
        (sh["x_norm"], sh["y_norm"]),
        (hp["x_norm"], hp["y_norm"]),
        (kn["x_norm"], kn["y_norm"]),
    )

    return {
        "schema": "StaticPostureOutput",
        "input_mode": input_mode,
        "shd_norm": {"value": round(shd_norm, 6), "unit": "normalized_ratio"},
        "phd_norm": {"value": round(phd_norm, 6), "unit": "normalized_ratio"},
        "trunk_tilt": {"value": round(trunk_tilt_deg, 3), "unit": "degrees"},
        "craniovertebral_angle_deg": round(cva_deg, 3),
        "side_forward_bend_angle_deg": round(bend_deg, 3),
        "disclaimer": "Non-diagnostic geometric estimate; does not replace physician diagnosis.",
    }
