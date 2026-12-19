"""Versioned Tab 2 Cobb solver v2: centerline spline inflection (w=7, p=3) + geometric warning.

Keeps baseline_raw_max (src/tab2_xray/cobb_solver.py) untouched as configurable fallback.
Terminology: spline mode outputs "Cobb ước lượng theo đường tâm" (NOT classical Cobb).
Parameters (window_length=7, polyorder=3, mode="interp") are fixed from CV384; do NOT tune here.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from .cobb_solver import compute_cobb_output

SOLVER_ENV_VAR = "POSEBALANCE_TAB2_COBB_SOLVER"
MODE_SPLINE = "centerline_spline_inflection"
MODE_BASELINE = "baseline_raw_max"
VALID_MODES = (MODE_SPLINE, MODE_BASELINE)

SPLINE_WINDOW_LENGTH = 7
SPLINE_POLYORDER = 3
SPLINE_MODE = "interp"
TILT_JUMP_WARN_DEG = 35.0


def resolve_cobb_solver_mode(mode: str | None = None) -> str:
    """Resolve solver mode from arg/env; defaults to baseline_raw_max until v2 spline is approved."""
    raw = os.getenv(SOLVER_ENV_VAR) if mode is None else mode
    chosen = MODE_BASELINE if raw is None or raw.strip() == "" else raw.strip()
    if chosen not in VALID_MODES:
        raise ValueError(f"{SOLVER_ENV_VAR} must be one of {VALID_MODES}, got {chosen!r}")
    return chosen


def _oriented_endplate_angles_deg(pts_68x2: np.ndarray) -> np.ndarray:
    v = np.asarray(pts_68x2, dtype=np.float64).reshape(17, 4, 2)
    top = v[:, 1] - v[:, 0]
    bot = v[:, 3] - v[:, 2]
    vec = 0.5 * (top + bot)
    flip = vec[:, 0] < 0.0
    vec[flip] = -vec[flip]
    return np.degrees(np.arctan2(vec[:, 1], np.where(np.abs(vec[:, 0]) < 1e-9, 1e-9, vec[:, 0])))


def solve_centerline_spline_cobb(landmarks: np.ndarray) -> float:
    """Compute 'Cobb ước lượng theo đường tâm' from 68 vertebral corner landmarks (fixed w=7, p=3)."""
    pts = np.asarray(landmarks, dtype=np.float64).reshape(17, 4, 2)
    if not np.isfinite(pts).all():
        raise ValueError("landmarks must contain finite coordinates")
    centers = pts.mean(axis=1)
    cx = savgol_filter(centers[:, 0], window_length=SPLINE_WINDOW_LENGTH, polyorder=SPLINE_POLYORDER, mode=SPLINE_MODE)
    cy = savgol_filter(centers[:, 1], window_length=SPLINE_WINDOW_LENGTH, polyorder=SPLINE_POLYORDER, mode=SPLINE_MODE)
    dx = np.gradient(cx)
    dy = np.gradient(cy)
    theta = np.degrees(np.arctan2(dx, np.where(np.abs(dy) < 1e-6, 1e-6, dy)))
    dtheta = np.diff(theta)
    # Match exact inflection extrema selection from scripts/audit_tab2_solver_cv384.py
    extrema = [i + 1 for i in range(len(dtheta) - 1) if dtheta[i] * dtheta[i + 1] <= 0.0]
    candidates = sorted(set([1, 15, *extrema]))
    sub = theta[candidates]
    diff = np.abs(sub[:, None] - sub[None, :])
    acute = np.minimum(diff, 180.0 - diff)
    return float(np.max(acute))


def count_geom_violations(landmarks: np.ndarray) -> dict[str, Any]:
    """Deterministic anatomical/geometric violation detector on 17x4 vertebral corners."""
    v = np.asarray(landmarks, dtype=np.float64).reshape(17, 4, 2)
    if not np.isfinite(v).all():
        raise ValueError("landmarks must contain finite coordinates")
    centers = v.mean(axis=1)
    n_order_inv = int(np.sum(np.diff(centers[:, 1]) <= 0.0))
    tl, tr, bl, br = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    n_lr_inv = int(np.sum(tr[:, 0] <= tl[:, 0]) + np.sum(br[:, 0] <= bl[:, 0]))
    n_tb_inv = int(np.sum(bl[:, 1] <= tl[:, 1]) + np.sum(br[:, 1] <= tr[:, 1]))
    ang = _oriented_endplate_angles_deg(v.reshape(68, 2))
    ang_diff = np.abs(np.diff(ang))
    ang_diff = np.minimum(ang_diff, 180.0 - ang_diff)
    n_tilt_jump = int(np.sum(ang_diff > TILT_JUMP_WARN_DEG))
    total = n_order_inv + n_lr_inv + n_tb_inv + n_tilt_jump
    return {
        "n_order_inv": n_order_inv,
        "n_lr_inv": n_lr_inv,
        "n_tb_inv": n_tb_inv,
        "n_tilt_jump_gt35": n_tilt_jump,
        "max_tilt_jump_deg": round(float(np.max(ang_diff)), 4),
        "total_violations": int(total),
        "warning_triggered": bool(total >= 1),
        "threshold": 1,
        "warning_vi": (
            "Cảnh báo hình học landmark: phát hiện bất thường thứ tự/độ nghiêng đốt sống — cần kiểm tra lại phim hoặc đọc thủ công."
            if total >= 1
            else None
        ),
    }


def compute_cobb_v2_output(
    landmarks: np.ndarray,
    width: int | None = None,
    height: int | None = None,
    film_scope_status: str = "FULL_SPINE_OK",
    *,
    mode: str | None = None,
) -> dict[str, Any]:
    """Compute Cobb v2 output (baseline_raw_max default, centerline_spline_inflection opt-in) with geom warning."""
    chosen = resolve_cobb_solver_mode(mode)
    base_out = compute_cobb_output(landmarks, width=width, height=height, film_scope_status=film_scope_status)
    geom = count_geom_violations(landmarks)
    if chosen == MODE_BASELINE:
        return {
            **base_out,
            "solver_version": "v2_wrapper_baseline_fallback",
            "solver_mode": MODE_BASELINE,
            "cobb_definition_label_vi": "Cobb cổ điển (baseline_raw_max)",
            "classical_cobb": True,
            "geom_check": geom,
        }
    spline_deg = round(solve_centerline_spline_cobb(landmarks), 2)
    return {
        **base_out,
        "cobb_main_deg": spline_deg,
        "cobb_max_deg": spline_deg if film_scope_status == "FULL_SPINE_OK" else None,
        "solver_version": "cobb_solver_v2",
        "solver_mode": MODE_SPLINE,
        "spline_params": {
            "window_length": SPLINE_WINDOW_LENGTH,
            "polyorder": SPLINE_POLYORDER,
            "mode": SPLINE_MODE,
        },
        "cobb_definition_label_vi": "Cobb ước lượng theo đường tâm",
        "classical_cobb": False,
        "geom_check": geom,
        "definition_note_vi": (
            "Cobb ước lượng theo đường tâm (không phải Cobb cổ điển); "
            "sai số định nghĩa trên GT sạch holdout 97: MAE 3,45° (dải ≥40°: 3,95°)."
        ),
    }
