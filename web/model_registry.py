"""Lazy model and persistence registry for PoseBalance Web Platform (Baseline v1)."""
from __future__ import annotations

from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from src.advisor import AsyncAdvisorWorker, ProfileStore
from src.tab1_gait import GaitClassifierOnnx
from src.tab2_xray import XRayLandmarkOnnx
from src.tab3_coach.web_runtime import WebAngleCalibratorOnnx

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
KNOWN_TAB1_LEGACY_SHAS = frozenset({
    "43abec0afc61a0a16a87d57b43dd1aba3da54a973f1992762d0b0834e0c7a500",
    "685860d0db7ee424bf149f650ebebca15860edf4372bd592244090af972ae9e2",
})


def _pick_first_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def resolve_baseline_v1_paths() -> dict[str, Path]:
    tab1_env = os.getenv("POSEBALANCE_TAB1_ONNX")
    tab1_calib_env = os.getenv("POSEBALANCE_TAB1_CALIB_JSON")
    tab2_env = os.getenv("POSEBALANCE_TAB2_ONNX")
    tab3_env = os.getenv("POSEBALANCE_TAB3_ONNX")
    ft1_geom_env = os.getenv("POSEBALANCE_TAB3_FT1_GEOM_ONNX")
    ft1_res_env = os.getenv("POSEBALANCE_TAB3_FT1_RESIDUAL_ONNX")
    db_env = os.getenv("POSEBALANCE_DB_PATH")

    tab1_path = (
        Path(tab1_env)
        if tab1_env
        else _pick_first_existing(
            [
                REPO_ROOT / "models" / "tab1_gait_a2_p8_v1.onnx",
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
    tab3_ft1_geom = (
        Path(ft1_geom_env)
        if ft1_geom_env
        else _pick_first_existing(
            [
                REPO_ROOT / "results" / "2026-12-14" / "ft1_aspect_ratio" / "locked_geometry.onnx",
                REPO_ROOT / "models" / "locked_geometry.onnx",
            ]
        )
    )
    tab3_ft1_res = (
        Path(ft1_res_env)
        if ft1_res_env
        else _pick_first_existing(
            [
                REPO_ROOT
                / "results"
                / "2026-12-14"
                / "ft1_aspect_inner"
                / "deployment_refit"
                / "kaggle_output_download"
                / "ft1_deployment_refit"
                / "export"
                / "tab3_ft1_residual.onnx",
                REPO_ROOT / "models" / "tab3_ft1_residual.onnx",
            ]
        )
    )
    tab1_calib_path = (
        Path(tab1_calib_env)
        if tab1_calib_env
        else (REPO_ROOT / "splits" / "tab1_calibration_config.json")
    )
    db_path = Path(db_env) if db_env else (REPO_ROOT / "exports" / "posebalance.db")
    return {
        "tab1_gait": tab1_path,
        "tab1_calibration": tab1_calib_path,
        "tab2_xray": tab2_path,
        "tab3_calibrator": tab3_path,
        "tab3_ft1_geometry": tab3_ft1_geom,
        "tab3_ft1_residual": tab3_ft1_res,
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
        self._custom_calibrator_injected = calibrator_model is not None
        self._ft1_sessions: tuple[Any, Any] | None = None
        self._ft1_load_failed = False
        self.static_pose_extractor = static_pose_extractor
        self.video_pose_factory = video_pose_factory

    def _resolve_tab1_binding(self) -> tuple[float, float, str | None]:
        """Resolve (temperature, positive_vs_rest_threshold, expected_sha256) fail-closed on unknown SHAs or invalid non-legacy configs."""
        fallback_thr = GaitClassifierOnnx.LEGACY_FALLBACK_VAL_SPEC90_THRESHOLD
        model_path = self.paths["tab1_gait"]
        if not model_path.is_file():
            return 1.0, fallback_thr, None
        digest = sha256(model_path.read_bytes()).hexdigest().lower()
        is_legacy = digest in KNOWN_TAB1_LEGACY_SHAS
        try:
            cfg = json.loads(self.paths["tab1_calibration"].read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            LOGGER.warning("Tab 1 calibration config unavailable (%s).", exc)
            if is_legacy:
                return 1.0, fallback_thr, digest
            raise ValueError(f"Unregistered Tab 1 ONNX SHA-256 ({digest}); refusing silent threshold fallback.") from exc

        if isinstance(cfg, dict):
            expected = cfg.get("model_sha256")
            expected_norm = expected.strip().lower() if isinstance(expected, str) else None
            if expected_norm and digest == expected_norm:
                if cfg.get("promotion_passed") is not True:
                    if is_legacy:
                        return 1.0, fallback_thr, expected_norm
                    raise ValueError(
                        f"Invalid Tab 1 calibration config for non-legacy ONNX SHA-256 ({digest}): "
                        "promotion_passed must be True."
                    )
                try:
                    raw_temp = cfg["temperature"]
                    raw_thr = cfg["positive_vs_rest_threshold"] if not is_legacy else cfg.get("positive_vs_rest_threshold", fallback_thr)
                    if isinstance(raw_temp, bool) or isinstance(raw_thr, bool):
                        raise TypeError("boolean is not a numeric calibration parameter")
                    temp = float(raw_temp)
                    thr = float(raw_thr)
                    if math.isfinite(temp) and temp > 0.0 and math.isfinite(thr) and 0.0 < thr < 1.0:
                        return temp, thr, expected_norm
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    LOGGER.warning("Tab 1 calibration binding invalid (%s).", exc)
                if is_legacy:
                    return 1.0, fallback_thr, expected_norm
                raise ValueError(
                    f"Invalid Tab 1 calibration config for non-legacy ONNX SHA-256 ({digest}); "
                    "refusing legacy threshold fallback."
                )

        if is_legacy:
            LOGGER.warning(
                "Tab 1 ONNX SHA-256 (%s) is a registered legacy fallback; using legacy threshold %s.",
                digest,
                fallback_thr,
            )
            return 1.0, fallback_thr, digest
        raise ValueError(f"Unregistered Tab 1 ONNX SHA-256 ({digest}); refusing silent threshold fallback.")

    def _resolve_tab1_temperature(self) -> float:
        temp, _, _ = self._resolve_tab1_binding()
        return temp

    def get_gait_model(self) -> GaitClassifierOnnx:
        if self._gait_model is None:
            temp, thr, expected_sha = self._resolve_tab1_binding()
            backbone = "ST-GCN-lite-A2-p8-v1" if (expected_sha and expected_sha not in KNOWN_TAB1_LEGACY_SHAS) else "ST-GCN-lite"
            self._gait_model = GaitClassifierOnnx(
                model_path=self.paths["tab1_gait"],
                backbone_candidate=backbone,
                temperature=temp,
                positive_vs_rest_threshold=thr,
                expected_model_sha256=expected_sha,
            )
        return self._gait_model

    def get_xray_model(self) -> XRayLandmarkOnnx:
        if self._xray_model is None:
            model_path = self.paths["tab2_xray"]
            if model_path.is_file():
                import onnxruntime as ort
                from src.core_vision.ort_runtime import (
                    DEFAULT_TAB2_INTRA_OP_THREADS,
                    TAB2_INTRA_OP_ENV,
                    build_ort_session_options,
                    resolve_ort_intra_op_threads,
                )

                threads = resolve_ort_intra_op_threads(TAB2_INTRA_OP_ENV, DEFAULT_TAB2_INTRA_OP_THREADS)
                opts = build_ort_session_options(ort, intra_op_threads=threads)
                sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self._xray_model = XRayLandmarkOnnx(model_path=model_path, session=sess)
                self._xray_model.intra_op_threads = threads
            else:
                self._xray_model = XRayLandmarkOnnx(model_path=model_path)
        return self._xray_model

    def get_calibrator_model(self) -> WebAngleCalibratorOnnx:
        if self._calibrator_model is None:
            model_path = self.paths["tab3_calibrator"]
            session = None
            threads = None
            if model_path.is_file():
                import onnxruntime as ort
                from src.core_vision.ort_runtime import (
                    DEFAULT_TAB3_INTRA_OP_THREADS,
                    TAB3_INTRA_OP_ENV,
                    build_ort_session_options,
                    resolve_ort_intra_op_threads,
                )

                threads = resolve_ort_intra_op_threads(TAB3_INTRA_OP_ENV, DEFAULT_TAB3_INTRA_OP_THREADS)
                opts = build_ort_session_options(ort, intra_op_threads=threads)
                session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._calibrator_model = WebAngleCalibratorOnnx(
                model_path=model_path,
                session=session,
                allow_passthrough=True,
                pad_mode="edge",
            )
            if session is not None:
                self._calibrator_model._input_name = session.get_inputs()[0].name
                self._calibrator_model.intra_op_threads = threads
        return self._calibrator_model

    def create_calibrator_for_connection(self) -> WebAngleCalibratorOnnx:
        calibrator = self.get_calibrator_model()
        return calibrator.new_stream() if isinstance(calibrator, WebAngleCalibratorOnnx) else calibrator

    def get_ft1_sessions(self) -> tuple[Any, Any] | None:
        if self._custom_calibrator_injected or self._ft1_load_failed:
            return None
        if self._ft1_sessions is not None:
            return self._ft1_sessions
        geom_path = self.paths["tab3_ft1_geometry"]
        resid_path = self.paths["tab3_ft1_residual"]
        if not (geom_path.is_file() and resid_path.is_file()):
            return None
        import onnxruntime as ort

        from src.core_vision.ort_runtime import (
            DEFAULT_TAB3_INTRA_OP_THREADS,
            TAB3_INTRA_OP_ENV,
            build_ort_session_options,
            resolve_ort_intra_op_threads,
        )

        threads = resolve_ort_intra_op_threads(TAB3_INTRA_OP_ENV, DEFAULT_TAB3_INTRA_OP_THREADS)
        opts = build_ort_session_options(ort, intra_op_threads=threads)
        try:
            geom_sess = ort.InferenceSession(str(geom_path), sess_options=opts, providers=["CPUExecutionProvider"])
            resid_sess = ort.InferenceSession(str(resid_path), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            self._ft1_load_failed = True
            LOGGER.warning("FT-1 session load failed; using NB4 fallback", exc_info=True)
            return None
        self._ft1_sessions = (geom_sess, resid_sess)
        return self._ft1_sessions

    def health_summary(self) -> dict[str, Any]:
        ft1_ready = self.get_ft1_sessions() is not None
        tab1_temp = (
            float(getattr(self._gait_model, "temperature", 1.0))
            if self._gait_model is not None
            else self._resolve_tab1_temperature()
        )
        return {
            "tab1_gait": {
                "path": str(self.paths["tab1_gait"]),
                "available": self._gait_model is not None or self.paths["tab1_gait"].is_file(),
                "backbone": "ST-GCN-lite",
                "gate_status": "PASS",
                "temperature": tab1_temp,
                "temperature_calibrated": abs(tab1_temp - 1.0) > 1e-6,
            },
            "tab2_xray": {
                "path": str(self.paths["tab2_xray"]),
                "available": self._xray_model is not None or self.paths["tab2_xray"].is_file(),
                "backbone": "HRNet-W18 FP32",
                "gate_status": "CLOSED_PASS",
            },
            "tab3_calibrator": {
                "path": str(self.paths["tab3_ft1_residual"] if ft1_ready else self.paths["tab3_calibrator"]),
                "available": ft1_ready or self._calibrator_model is not None or self.paths["tab3_calibrator"].is_file(),
                "backbone": "FT-1 Pixel-Metric Residual MLP" if ft1_ready else "Residual MLP",
                "gate_status": "FT1_CLOSED_PASS" if ft1_ready else "BASELINE_FROZEN_CROSS_VIEW_OPEN",
                "ft1_available": ft1_ready,
                "runtime_mode": "FT-1" if ft1_ready else "Baseline v1",
            },
        }
