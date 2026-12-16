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


def summarize_posture_hold(samples, metric_names, *, report_only=()):
    """Summarize quality-accepted frames using the existing metric units."""
    output = {key: samples[-1][key] for key in ("schema", "input_mode", "disclaimer")}
    spreads = {}
    stable = True
    for name in metric_names:
        first = samples[0][name]
        wrapped = isinstance(first, dict)
        values = [item[name]["value"] if wrapped else item[name] for item in samples]
        lower, median, upper = np.percentile(values, [25, 50, 75])
        iqr = float(upper - lower)
        ratio = name.endswith("_norm")
        precision = 6 if ratio else 3
        if name not in report_only:
            stable = stable and iqr <= (.035 if ratio else 8.0)
        spreads[name] = round(iqr, precision)
        value = round(float(median), precision)
        output[name] = {**first, "value": value} if wrapped else value
    return {**output, "sample_frames": len(samples), "stability_ok": stable, "iqr": spreads}


def standing_alignment_proxies(points, torso):
    """Project knees and pelvis relative to the ankles, in torso-length units."""
    knee_level = normalized_height_diff(points[4, 1], points[5, 1], torso)
    ankle_center = points[6:8, 0].mean()
    pelvis_offset = abs(float(points[2:4, 0].mean() - ankle_center)) / torso
    return {
        "knee_height_diff_norm": {"value": round(knee_level, 6), "unit": "normalized_ratio"},
        "pelvis_to_ankles_offset_norm": {"value": round(pelvis_offset, 6), "unit": "normalized_ratio"},
    }


def best_profile_side(kps, joint_names):
    """Choose a side using the weakest landmark required by the measurement."""
    return max(("left", "right"), key=lambda side: min(
        kps.get(f"{side}_{name}", {}).get("confidence", 0.0) for name in joint_names))


def compute_static_posture_metrics(
    pose_frame: dict[str, Any],
    input_mode: str = "webcam_front",
    *,
    image_size: tuple[int, int] = (1, 1),
) -> dict[str, Any]:
    """Measure normalized landmarks in image geometry, returning ratios and degrees."""
    kps = _kp_by_name(pose_frame)
    ls, rs = kps["left_shoulder"], kps["right_shoulder"]
    lh, rh = kps["left_hip"], kps["right_hip"]
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size must contain positive dimensions")

    def xy(keypoint):
        return keypoint["x_norm"] * width, keypoint["y_norm"] * height

    mid_sh = tuple((a + b) * 0.5 for a, b in zip(xy(ls), xy(rs)))
    mid_hp = tuple((a + b) * 0.5 for a, b in zip(xy(lh), xy(rh)))
    torso_len = math.hypot(mid_sh[0] - mid_hp[0], mid_sh[1] - mid_hp[1])

    shd_norm = normalized_height_diff(xy(ls)[1], xy(rs)[1], torso_len)
    phd_norm = normalized_height_diff(xy(lh)[1], xy(rh)[1], torso_len)
    trunk_tilt_deg = compute_trunk_tilt_deg(mid_sh, mid_hp)

    cva_side = best_profile_side(kps, ("ear", "shoulder"))
    bend_side = best_profile_side(kps, ("shoulder", "hip", "knee"))
    ear = kps.get(f"{cva_side}_ear")
    shoulder = kps[f"{cva_side}_shoulder"]
    knee = kps.get(f"{bend_side}_knee")
    cva_deg = compute_craniovertebral_angle_deg(xy(ear), xy(shoulder)) if ear else 0.0
    bend_deg = compute_angle_deg(xy(kps[f"{bend_side}_shoulder"]),
                                 xy(kps[f"{bend_side}_hip"]), xy(knee)) if knee else 0.0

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
