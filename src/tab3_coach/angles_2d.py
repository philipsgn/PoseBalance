"""Analytical, strictly 2D-observable REHAB24-6 joint angles."""
from __future__ import annotations

import numpy as np

ANGLE_NAMES = ("left_elbow_deg", "right_elbow_deg", "left_shoulder_deg", "right_shoulder_deg",
              "left_hip_deg", "right_hip_deg", "left_knee_deg", "right_knee_deg", "trunk_tilt_deg")
COCO17_TRIPLETS = ((5, 7, 9), (6, 8, 10), (11, 5, 7), (12, 6, 8), (5, 11, 13), (6, 12, 14), (11, 13, 15), (12, 14, 16))
REHAB24_TRIPLETS = ((7, 8, 9), (12, 13, 14), (16, 7, 8), (21, 12, 13), (7, 16, 17), (12, 21, 22), (16, 17, 18), (21, 22, 23))
EXERCISE_META = {
    1: {"name": "Arm Abduction", "slug": "arm_abduction", "recommended_camera_deg": "0", "anatomy_loop_path": "assets/anatomy_loops/arm_abduction.webm"},
    2: {"name": "Arm V-W", "slug": "arm_v_w", "recommended_camera_deg": "0", "anatomy_loop_path": "assets/anatomy_loops/arm_v_w.webm"},
    3: {"name": "Elevated Push-ups", "slug": "elevated_push_ups", "recommended_camera_deg": "90", "anatomy_loop_path": "assets/anatomy_loops/elevated_push_ups.webm"},
    4: {"name": "Leg Abduction", "slug": "leg_abduction", "recommended_camera_deg": "0", "anatomy_loop_path": "assets/anatomy_loops/leg_abduction.webm"},
    5: {"name": "Leg Lunge", "slug": "leg_lunge", "recommended_camera_deg": "0", "anatomy_loop_path": "assets/anatomy_loops/leg_lunge.webm"},
    6: {"name": "Squats", "slug": "squats", "recommended_camera_deg": "0", "anatomy_loop_path": "assets/anatomy_loops/squats.webm"},
}

def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    dot = np.sum(u * v, axis=-1)
    den = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    return np.degrees(np.arccos(np.clip(np.divide(dot, den, out=np.zeros_like(dot, dtype=float), where=den > 1e-8), -1, 1)))

def _compute(points: np.ndarray, triplets, left, right, vertical) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32)
    if p.ndim < 2 or p.shape[-2] <= max(max(t) for t in triplets) or p.shape[-1] < len(vertical):
        raise ValueError("points must have shape (..., joints, coordinates) with required joints")
    p = p[..., :len(vertical)]
    out = [_angle(p[..., a, :] - p[..., b, :], p[..., c, :] - p[..., b, :]) for a,b,c in triplets]
    mid_sh = (p[..., left[0], :] + p[..., left[1], :]) * .5
    mid_hip = (p[..., right[0], :] + p[..., right[1], :]) * .5
    trunk = mid_sh - mid_hip
    axis = np.broadcast_to(np.asarray(vertical, np.float32), trunk.shape)
    dot = np.sum(trunk * axis, axis=-1)
    den = np.linalg.norm(trunk, axis=-1) * np.linalg.norm(axis, axis=-1)
    cosine = np.divide(dot, den, out=np.ones_like(dot, dtype=np.float32), where=den > 1e-8)
    out.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return np.stack(out, axis=-1).astype(np.float32)

def compute_angles_coco17(frames):
    return _compute(frames, COCO17_TRIPLETS, (5,6), (11,12), (0,-1))

def compute_angles_rehab3d(frames):
    return _compute(np.asarray(frames)[..., :3], REHAB24_TRIPLETS, (7,12), (16,21), (0,1,0))

def compute_angles_rehab2d(frames):
    return _compute(np.asarray(frames)[..., :2], REHAB24_TRIPLETS, (7,12), (16,21), (0,-1))

def angles_to_dict(vec9):
    a = np.asarray(vec9, dtype=np.float32)
    if a.shape != (9,):
        raise ValueError("vec9 must have shape (9,)")
    return dict(zip(ANGLE_NAMES, map(float, a)))
