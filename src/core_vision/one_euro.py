"""Vectorized One-Euro and confidence-weighted temporal keypoint filters."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np


def _smoothing_factor(te: float, cutoff: np.ndarray | float) -> np.ndarray | float:
    r = 2.0 * math.pi * cutoff * te
    return r / (r + 1.0)


def _exponential_smoothing(alpha: np.ndarray | float, x: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
    return alpha * x + (1.0 - alpha) * x_prev


class OneEuroFilter:
    """Vectorized One-Euro filter supporting arbitrary NumPy coordinate arrays."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        if min_cutoff <= 0.0 or d_cutoff <= 0.0:
            raise ValueError("min_cutoff and d_cutoff must be strictly positive")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(
        self,
        x: np.ndarray,
        timestamp_s: float,
        cutoff_scale: np.ndarray | float = 1.0,
    ) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        t = float(timestamp_s)

        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr, dtype=np.float64)
            self._t_prev = t
            return x_arr.copy()

        te = max(t - self._t_prev, 1e-4)
        a_d = _smoothing_factor(te, self.d_cutoff)
        dx = (x_arr - self._x_prev) / te
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        effective_min_cutoff = np.maximum(0.05, self.min_cutoff * cutoff_scale)
        cutoff = effective_min_cutoff + self.beta * np.abs(dx_hat)
        a = _smoothing_factor(te, cutoff)
        x_hat = _exponential_smoothing(a, x_arr, self._x_prev)

        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.copy()
        self._t_prev = t
        return x_hat


class ConfidenceWeightedPoseFilter:
    """Scale One-Euro cutoff by per-joint visibility confidence on PoseFrameCOCO17 dicts."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.01, d_cutoff: float = 1.0, min_conf_weight: float = 0.15):
        self._filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.min_conf_weight = float(min_conf_weight)

    def reset(self) -> None:
        self._filter.reset()

    def filter_pose_frame(self, pose_frame: dict[str, Any]) -> dict[str, Any]:
        kps = pose_frame["keypoints"]
        coords = np.array([[kp["x_norm"], kp["y_norm"]] for kp in kps], dtype=np.float64)
        confs = np.array([kp["confidence"] for kp in kps], dtype=np.float64)[:, None]
        weights = np.clip(confs, self.min_conf_weight, 1.0)

        smoothed = self._filter.filter(coords, pose_frame["timestamp_ms"] / 1000.0, cutoff_scale=weights)
        out = copy.deepcopy(pose_frame)
        for idx, kp in enumerate(out["keypoints"]):
            kp["x_norm"] = round(float(smoothed[idx, 0]), 6)
            kp["y_norm"] = round(float(smoothed[idx, 1]), 6)
        out["filter_mode"] = "one_euro_confidence_weighted"
        return out
