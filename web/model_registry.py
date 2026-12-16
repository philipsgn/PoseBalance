"""Lazy model and persistence registry for PoseBalance Web Platform (Baseline v1)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.advisor import AsyncAdvisorWorker, ProfileStore
from src.tab1_gait import GaitClassifierOnnx
from src.tab2_xray import XRayLandmarkOnnx
from src.tab3_coach import AngleCalibratorOnnx

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick_first_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def resolve_baseline_v1_paths() -> dict[str, Path]:
    tab1_env = os.getenv("POSEBALANCE_TAB1_ONNX")
    tab2_env = os.getenv("POSEBALANCE_TAB2_ONNX")
    tab3_env = os.getenv("POSEBALANCE_TAB3_ONNX")
    db_env = os.getenv("POSEBALANCE_DB_PATH")

    tab1_path = (
        Path(tab1_env)
        if tab1_env
        else _pick_first_existing(
            [
                REPO_ROOT / "results" / "2026-12-12" / "nb2" / "PoseBalance" / "models" / "tab1_gait.onnx",
                REPO_ROOT / "models" / "tab1_gait.onnx",
            ]
        )
    )
    tab2_path = (
        Path(tab2_env)
        if tab2_env
        else _pick_first_existing(
            [
                REPO_ROOT / "models" / "tab2_xray_68lm.onnx",
                REPO_ROOT / "results" / "2026-12-13" / "nb3_13_12" / "tab2_gate_c_outputs" / "models" / "tab2_xray_68lm.onnx",
            ]
        )
    )
    tab3_path = (
        Path(tab3_env)
        if tab3_env
        else _pick_first_existing(
            [
                REPO_ROOT / "results" / "2026-12-12" / "nb4" / "PoseBalance" / "models" / "tab3_angle_calib.onnx",
                REPO_ROOT / "models" / "tab3_angle_calib.onnx",
            ]
        )
    )
    db_path = Path(db_env) if db_env else (REPO_ROOT / "exports" / "posebalance.db")
    return {
        "tab1_gait": tab1_path,
        "tab2_xray": tab2_path,
        "tab3_calibrator": tab3_path,
        "db_path": db_path,
    }


class ModelRegistry:
    """Holds lazy ONNX runners, ProfileStore, and AsyncAdvisorWorker."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        gait_model: Any | None = None,
        xray_model: Any | None = None,
        calibrator_model: Any | None = None,
        static_pose_extractor: Any | None = None,
        video_pose_factory: Any | None = None,
    ) -> None:
        self.paths = resolve_baseline_v1_paths()
        if db_path is not None:
            self.paths["db_path"] = Path(db_path)
        self.store = ProfileStore(self.paths["db_path"])
        self.advisor = AsyncAdvisorWorker()
        self._gait_model = gait_model
        self._xray_model = xray_model
        self._calibrator_model = calibrator_model
        self.static_pose_extractor = static_pose_extractor
        self.video_pose_factory = video_pose_factory

    def get_gait_model(self) -> GaitClassifierOnnx:
        if self._gait_model is None:
            self._gait_model = GaitClassifierOnnx(
                model_path=self.paths["tab1_gait"],
                backbone_candidate="ST-GCN-lite",
            )
        return self._gait_model

    def get_xray_model(self) -> XRayLandmarkOnnx:
        if self._xray_model is None:
            self._xray_model = XRayLandmarkOnnx(model_path=self.paths["tab2_xray"])
        return self._xray_model

    def get_calibrator_model(self) -> AngleCalibratorOnnx:
        if self._calibrator_model is None:
            self._calibrator_model = AngleCalibratorOnnx(
                model_path=self.paths["tab3_calibrator"],
                allow_passthrough=True,
            )
        return self._calibrator_model

    def health_summary(self) -> dict[str, Any]:
        return {
            "tab1_gait": {
                "path": str(self.paths["tab1_gait"]),
                "available": self._gait_model is not None or self.paths["tab1_gait"].is_file(),
                "backbone": "ST-GCN-lite",
                "gate_status": "PASS",
            },
            "tab2_xray": {
                "path": str(self.paths["tab2_xray"]),
                "available": self._xray_model is not None or self.paths["tab2_xray"].is_file(),
                "backbone": "HRNet-W18 FP32",
                "gate_status": "CLOSED_PASS",
            },
            "tab3_calibrator": {
                "path": str(self.paths["tab3_calibrator"]),
                "available": self._calibrator_model is not None or self.paths["tab3_calibrator"].is_file(),
                "backbone": "Residual MLP",
                "gate_status": "BASELINE_FROZEN_CROSS_VIEW_OPEN",
            },
        }
