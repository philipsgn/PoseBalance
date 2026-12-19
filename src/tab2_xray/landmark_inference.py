"""ONNX inference and preprocessing for the Tab 2 68-landmark model."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import time

import cv2
import numpy as np

from src.core_vision.quality_gate import QualityGate
from .cobb_solver import VERTEBRA_NAMES, compute_cobb_output, propagate_cobb_uncertainty, regional_tilt_deg
from .pii_redactor import redact_border_pii
from .scope_gatekeeper import FilmScopeStatus, evaluate_film_scope


def _gray_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("image must have 1, 3, or 4 channels")
    if arr.ndim != 2 or not arr.size:
        raise ValueError("image must be a non-empty grayscale or color image")
    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr).clip(0, 255).astype(np.uint8)
    return arr


def apply_gamma_xray(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply photometric gamma LUT to a grayscale image."""
    gray = _gray_u8(image)
    g = float(gamma)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError("gamma must be positive and finite")
    lut = np.clip(np.round(((np.arange(256, dtype=np.float64) / 255.0) ** g) * 255.0), 0, 255).astype(np.uint8)
    return lut[gray]


def unflip_xray_landmarks(xy_px: np.ndarray, width: float) -> np.ndarray:
    """Reflect x -> width - x and swap left/right vertebral corners.

    Uses continuous coordinates on [0, width], matching predict's xy_norm * [w, h].
    Discrete pixel-center indices use [0, width - 1].
    """
    w_f = float(width)
    if not np.isfinite(w_f) or w_f <= 0.0:
        raise ValueError("width must be positive")
    arr = np.asarray(xy_px, dtype=np.float32).reshape(17, 4, 2).copy()
    arr[..., 0] = w_f - arr[..., 0]
    # Vertebra corners follow [TL, TR, BL, BR]; swap Left<->Right pairs after mirroring.
    return arr[:, [1, 0, 3, 2], :].reshape(68, 2).astype(np.float32)


def apply_clahe_xray(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE to grayscale image and return uint8 output."""
    gray = _gray_u8(image)
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size)).apply(gray)


def preprocess_xray_tensor(image: np.ndarray, input_size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """Resize (width,height), replicate grayscale, ImageNet normalize to NCHW float32."""
    gray = _gray_u8(image)
    width, height = map(int, input_size)
    if width < 1 or height < 1:
        raise ValueError("input_size must contain positive width and height")
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    rgb = np.repeat(resized[None, ...], 3, axis=0)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return ((rgb - mean) / std)[None].astype(np.float32)


def _softmax(a: np.ndarray, axis: int) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(np.clip(x, -80, 0))
    return ex / np.maximum(ex.sum(axis=axis, keepdims=True), 1e-12)


class XRayLandmarkOnnx:
    """CPU ONNX wrapper. A session or callable can be injected for unit tests."""
    def __init__(self, model_path: str | Path = "models/tab2_xray_68lm.onnx", session: Any = None, *, infer_callable: Callable | None = None, input_size: tuple[int, int] = (256, 512)):
        self.model_path = Path(model_path)
        self.input_size = tuple(input_size)
        self.session = session
        self.infer_callable = infer_callable
        if self.session is None and self.infer_callable is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"ONNX model unavailable: {self.model_path}")
            import onnxruntime as ort

            from src.core_vision.ort_runtime import (
                DEFAULT_TAB2_INTRA_OP_THREADS,
                TAB2_INTRA_OP_ENV,
                build_ort_session_options,
                resolve_ort_intra_op_threads,
            )

            # Leave CPU headroom for the web server/image pipeline on a four-logical-CPU laptop.
            threads = resolve_ort_intra_op_threads(TAB2_INTRA_OP_ENV, DEFAULT_TAB2_INTRA_OP_THREADS)
            options = build_ort_session_options(ort, intra_op_threads=threads)
            self.intra_op_threads = threads
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        else:
            self.intra_op_threads = None
        self.input_name = self.session.get_inputs()[0].name if self.session is not None and hasattr(self.session, "get_inputs") else "input"

    def _raw_outputs(self, tensor: np.ndarray) -> Any:
        if self.infer_callable is not None:
            return self.infer_callable(tensor)
        if hasattr(self.session, "run"):
            names = [o.name for o in self.session.get_outputs()] if hasattr(self.session, "get_outputs") else None
            return self.session.run(names, {self.input_name: tensor})
        return self.session(tensor)

    def decode_outputs_with_uncertainty(
        self, outputs: Any
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
        """Decode landmarks and confidences, plus 4D heatmap spatial uncertainty when present."""
        if isinstance(outputs, dict):
            lower = {str(k).lower(): np.asarray(v) for k, v in outputs.items()}
            if "landmarks_norm" in lower:
                xy = lower["landmarks_norm"].reshape(-1, 68, 2)[0]
                conf = lower.get("confidences", lower.get("confidence", np.ones((1, 68))))
                return np.clip(xy, 0, 1).astype(np.float32), np.clip(conf.reshape(-1, 68)[0], 0, 1).astype(np.float32), None
            if "simcc_x" in lower and "simcc_y" in lower:
                xy, conf = self._decode_simcc(lower["simcc_x"], lower["simcc_y"])
                return xy, conf, None
            outputs = list(outputs.values())
        if isinstance(outputs, (tuple, list)):
            arrays = [np.asarray(x) for x in outputs]
            if len(arrays) >= 2 and arrays[0].shape[-2:] == (68, 2):
                xy = arrays[0].reshape(-1, 68, 2)[0]
                conf = arrays[1].reshape(-1, 68)[0]
                return np.clip(xy, 0, 1).astype(np.float32), np.clip(conf, 0, 1).astype(np.float32), None
            if len(arrays) >= 2 and arrays[0].ndim >= 2 and arrays[1].ndim >= 2:
                xy, conf = self._decode_simcc(arrays[0], arrays[1])
                return xy, conf, None
            outputs = arrays[0]
        arr = np.asarray(outputs)
        if arr.ndim == 4 and arr.shape[1] == 68:
            heat = arr[0].astype(np.float64)
            h, w = heat.shape[-2:]
            probs = _softmax(heat.reshape(68, -1), axis=1).reshape(68, h, w)
            xs = np.arange(w, dtype=np.float64)[None, None, :]
            ys = np.arange(h, dtype=np.float64)[None, :, None]
            x = (probs * xs).sum((1, 2))
            y = (probs * ys).sum((1, 2))
            peak = heat.reshape(68, -1).max(axis=1)
            mx_norm = x / max(w - 1, 1)
            my_norm = y / max(h - 1, 1)
            du = (xs / max(w - 1, 1)) - mx_norm[:, None, None]
            dv = (ys / max(h - 1, 1)) - my_norm[:, None, None]
            var_x = (probs * (du ** 2)).sum((1, 2))
            var_y = (probs * (dv ** 2)).sum((1, 2))
            cov_xy = (probs * du * dv).sum((1, 2))
            std_norm = np.sqrt(np.maximum(var_x + var_y, 0.0))
            probs_flat = probs.reshape(68, -1)
            entropy_norm = -np.sum(probs_flat * np.log(np.maximum(probs_flat, 1e-12)), axis=1) / max(
                np.log(float(h * w)), 1e-12
            )
            cov_norm = np.column_stack((var_x, cov_xy, var_y)).astype(np.float32)
            xy = np.column_stack((mx_norm, my_norm)).astype(np.float32)
            conf = (1 / (1 + np.exp(-np.clip(peak, -30, 30)))).astype(np.float32)
            hm_meta = {
                "source": "heatmap_4d",
                "entropy_norm": entropy_norm.astype(np.float32),
                "spatial_std_norm": std_norm.astype(np.float32),
                "spatial_cov_norm": cov_norm,
                "peak_logit": peak.astype(np.float32),
            }
            return xy, conf, hm_meta
        if arr.ndim >= 2 and arr.shape[-2:] == (68, 2):
            xy = arr.reshape(-1, 68, 2)[0]
            return np.clip(xy, 0, 1).astype(np.float32), np.ones(68, np.float32), None
        raise ValueError("unsupported landmark model output; expected direct, heatmap, or SimCC")

    def decode_outputs(self, outputs: Any) -> tuple[np.ndarray, np.ndarray]:
        xy, conf, _ = self.decode_outputs_with_uncertainty(outputs)
        return xy, conf

    @staticmethod
    def _decode_simcc(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        ax=np.asarray(x,dtype=np.float64).reshape(-1,68,np.asarray(x).shape[-1])[0]
        ay=np.asarray(y,dtype=np.float64).reshape(-1,68,np.asarray(y).shape[-1])[0]
        px=_softmax(ax,axis=-1); py=_softmax(ay,axis=-1)
        xx=(px*np.arange(ax.shape[-1])).sum(-1)/max(ax.shape[-1]-1,1)
        yy=(py*np.arange(ay.shape[-1])).sum(-1)/max(ay.shape[-1]-1,1)
        conf=np.sqrt(px.max(-1)*py.max(-1))
        return np.column_stack((xx,yy)).astype(np.float32), np.clip(conf,0,1).astype(np.float32)

    def predict_with_uncertainty(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
        h, w = np.asarray(image).shape[:2]
        xy, conf, hm_meta = self.decode_outputs_with_uncertainty(
            self._raw_outputs(preprocess_xray_tensor(image, self.input_size))
        )
        return (np.clip(xy, 0, 1) * np.asarray([w, h], dtype=np.float32)), conf, hm_meta

    def predict(self, image: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        h,w=np.asarray(image).shape[:2]
        xy,conf=self.decode_outputs(self._raw_outputs(preprocess_xray_tensor(image,self.input_size)))
        # Model coordinates are normalized over the resized input; map to original frame pixels.
        return (np.clip(xy,0,1)*np.asarray([w,h],dtype=np.float32)), conf

    def infer(self, image: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        return self.predict(image)


def _summarize_vertebra_uncertainty(
    conf_68: np.ndarray,
    heatmap_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scores = np.asarray(conf_68, dtype=np.float64).reshape(17, 4)
    hm_ent = (
        np.asarray(heatmap_meta["entropy_norm"], dtype=np.float64).reshape(17, 4)
        if heatmap_meta and "entropy_norm" in heatmap_meta
        else None
    )
    hm_std = (
        np.asarray(heatmap_meta["spatial_std_norm"], dtype=np.float64).reshape(17, 4)
        if heatmap_meta and "spatial_std_norm" in heatmap_meta
        else None
    )
    hm_peak = (
        np.asarray(heatmap_meta["peak_logit"], dtype=np.float64).reshape(17, 4)
        if heatmap_meta and "peak_logit" in heatmap_meta
        else None
    )
    items = []
    for idx, name in enumerate(VERTEBRA_NAMES):
        row = scores[idx]
        min_c = float(np.min(row))
        mean_c = float(np.mean(row))
        entry: dict[str, Any] = {
            "name": name,
            "index": idx,
            "min_conf": round(min_c, 4),
            "mean_conf": round(mean_c, 4),
            "uncertainty": round(max(0.0, 1.0 - min_c), 4),
            "low_confidence": bool(min_c < 0.70),
        }
        if hm_ent is not None:
            entry["mean_entropy_norm"] = round(float(np.mean(hm_ent[idx])), 6)
        if hm_std is not None:
            entry["mean_spatial_std_norm"] = round(float(np.mean(hm_std[idx])), 6)
        if hm_peak is not None:
            entry["mean_peak_logit"] = round(float(np.mean(hm_peak[idx])), 4)
        items.append(entry)
    summary: dict[str, Any] = {
        "vertebra_uncertainty": items,
        "mean_landmark_confidence": round(float(np.mean(scores)), 4),
        "min_landmark_confidence": round(float(np.min(scores)), 4),
        "uncertainty_source": str(heatmap_meta.get("source", "heatmap_4d")) if heatmap_meta else "confidence_only",
    }
    if hm_ent is not None:
        summary["mean_heatmap_entropy_norm"] = round(float(np.mean(hm_ent)), 6)
    if hm_std is not None:
        summary["mean_heatmap_spatial_std_norm"] = round(float(np.mean(hm_std)), 6)
    if hm_peak is not None:
        summary["mean_peak_logit"] = round(float(np.mean(hm_peak)), 4)
    return summary


def estimate_xray_tta_uncertainty(
    work_gray: np.ndarray,
    runner: XRayLandmarkOnnx,
    *,
    xy_orig: np.ndarray | None = None,
    conf_orig: np.ndarray | None = None,
    vertebra_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Estimate landmark and Cobb SD across four views (original, flip, gamma 0.85/1.15).

    tta_cobb_1_96_std_deg scales the view-wise Cobb SD by 1.96 for diagnostics.
    It does not represent a calibrated 95% interval.
    """
    work = _gray_u8(work_gray)
    h, w = work.shape[:2]
    if xy_orig is None:
        xy_0, conf_0 = runner.predict(work)
    else:
        xy_0 = np.asarray(xy_orig, dtype=np.float32).reshape(68, 2)
        conf_0 = np.asarray(conf_orig, dtype=np.float32).reshape(68) if conf_orig is not None else np.ones(68, dtype=np.float32)
    del conf_0

    xy_flip_raw, _ = runner.predict(cv2.flip(work, 1))
    xy_flip = unflip_xray_landmarks(xy_flip_raw, float(w))
    xy_g085, _ = runner.predict(apply_gamma_xray(work, 0.85))
    xy_g115, _ = runner.predict(apply_gamma_xray(work, 1.15))

    stack_px = np.stack(
        (
            np.asarray(xy_0, dtype=np.float64),
            np.asarray(xy_flip, dtype=np.float64),
            np.asarray(xy_g085, dtype=np.float64),
            np.asarray(xy_g115, dtype=np.float64),
        ),
        axis=0,
    )
    diag = max(1e-6, float(np.linalg.norm(stack_px[0].max(axis=0) - stack_px[0].min(axis=0))))
    flip_dist_norm = np.linalg.norm(stack_px[0] - stack_px[1], axis=-1) / diag

    stack_norm = stack_px.copy()
    stack_norm[..., 0] /= max(float(w), 1.0)
    stack_norm[..., 1] /= max(float(h), 1.0)
    centered = stack_norm - stack_norm.mean(axis=0, keepdims=True)
    denom = float(max(stack_norm.shape[0] - 1, 1))
    var_x = np.sum(centered[..., 0] ** 2, axis=0) / denom
    var_y = np.sum(centered[..., 1] ** 2, axis=0) / denom
    cov_xy = np.sum(centered[..., 0] * centered[..., 1], axis=0) / denom
    tta_spatial_cov_norm = np.column_stack((var_x, cov_xy, var_y)).astype(np.float32)
    tta_spatial_std_norm = np.sqrt(np.maximum(var_x + var_y, 0.0))

    ids_eff = list(range(17)) if vertebra_indices is None else sorted(set(map(int, vertebra_indices)))
    cobb_views = [
        float(compute_cobb_output(xy_v, width=w, height=h, vertebra_indices=ids_eff)["cobb_angles_deg"]["main_thoracic"])
        for xy_v in stack_px
    ]
    flip_cobb_diff_deg = abs(cobb_views[0] - cobb_views[1])
    tta_cobb_std_deg = float(np.std(cobb_views, ddof=1))
    mc = propagate_cobb_uncertainty(stack_px[0], tta_spatial_cov_norm, w, h, vertebra_indices=ids_eff)

    v_flip = flip_dist_norm.reshape(17, 4).mean(axis=1)
    v_std = tta_spatial_std_norm.reshape(17, 4).mean(axis=1)
    per_vertebra = [
        {
            "name": name,
            "index": idx,
            "flip_disagreement_norm": round(float(v_flip[idx]), 6),
            "tta_spatial_std_norm": round(float(v_std[idx]), 6),
        }
        for idx, name in enumerate(VERTEBRA_NAMES)
    ]
    return {
        "method": "tta_flip_gamma_4pass",
        "n_passes": 4,
        "mean_flip_disagreement_norm": round(float(np.mean(flip_dist_norm)), 6),
        "flip_cobb_diff_deg": round(flip_cobb_diff_deg, 4),
        "mean_tta_spatial_std_norm": round(float(np.mean(tta_spatial_std_norm)), 6),
        "tta_cobb_std_deg": round(tta_cobb_std_deg, 4),
        "cobb_mc_std_deg": mc["main_cobb_std_deg"],
        "tta_cobb_1_96_std_deg": round(1.96 * tta_cobb_std_deg, 4),
        "per_vertebra_flip_disagreement_norm": per_vertebra,
    }


def _empty_contract(pii: dict[str, Any], status: str, warning: str | None, prompt: str, *, quality_gate: dict | None = None) -> dict:
    return {"schema":"XRayCobbOutput","model":"tab2_xray_68lm.onnx",
        "pii_redaction_applied":bool(pii.get("pii_redaction_applied",False)),"redacted_regions_count":int(pii.get("redacted_regions_count",0)),
        "film_scope_status":status,"detected_vertebrae_count":0,"landmarks_68_present":False,
        "regional_tilt_deg":None,"forward_to_tab3":False,
        "cobb_angles_deg":{"proximal_thoracic":None,"main_thoracic":None,"thoracolumbar_lumbar":None,"cobb_max":None},
        "convexity_direction":None,"csvl_apex_offset_norm":None,"convexity_arrow_vector":None,
        "vertebra_uncertainty":[],"mean_landmark_confidence":None,"min_landmark_confidence":None,
        "uncertainty_source":"confidence_only","cobb_uncertainty_deg":None,
        "technical_simulation_notice":"Technical Cobb estimate only; phone-captured inputs not clinically validated.",
        "warnings":[warning] if warning else [],"user_prompt_vi":prompt,"quality_gate":quality_gate}


def analyze_xray(
    image: np.ndarray,
    apply_clahe: bool = True,
    apply_pii_redaction: bool = True,
    *,
    model: XRayLandmarkOnnx | None = None,
    quality_gate: QualityGate | None = None,
    enable_tta_uncertainty: bool = False,
) -> dict:
    """Run border redaction, X-ray QualityGate, 68-point model and rule-based output."""
    arr=_gray_u8(image)
    pii={"pii_redaction_applied":False,"redacted_regions_count":0}
    work=arr
    if apply_pii_redaction:
        work,pii=redact_border_pii(work)
    gate=(quality_gate or QualityGate()).evaluate(work,domain="xray_scan")
    gate_dict=gate.to_dict() if hasattr(gate,"to_dict") else dict(gate)
    if not gate_dict.get("accepted",False):
        return _empty_contract(pii,"QUALITY_REJECTED","QUALITY_GATE_REJECTED",gate_dict.get("user_prompt_vi") or "Hãy chụp lại phim rõ nét hơn",quality_gate=gate_dict)
    if apply_clahe:
        work=apply_clahe_xray(work)
    runner=model or XRayLandmarkOnnx()
    hm_meta = None
    if hasattr(runner, "predict_with_uncertainty") and not (
        isinstance(runner, XRayLandmarkOnnx) and type(runner).predict is not XRayLandmarkOnnx.predict
    ):
        xy, conf, hm_meta = runner.predict_with_uncertainty(work)
    else:
        xy, conf = runner.predict(work)
    uncertainty_meta=_summarize_vertebra_uncertainty(conf, heatmap_meta=hm_meta)
    scope=evaluate_film_scope(xy,conf)
    status=scope["film_scope_status"]
    status_value=getattr(status,"value",status)
    cobb_unc = None
    if status is FilmScopeStatus.CHEST_INCOMPLETE:
        result=_empty_contract(pii,status_value,"CHEST_INCOMPLETE",scope.get("user_prompt_vi") or "Hãy chụp lại phim toàn trục cột sống",quality_gate=gate_dict)
    elif status is FilmScopeStatus.PARTIAL_REGIONAL_ONLY:
        result=_empty_contract(pii,status_value,scope["warning"],"Hãy chụp lại phim toàn trục cột sống",quality_gate=gate_dict)
        valid=np.array(scope["valid_vertebra_indices"])
        segment=max(np.split(valid,np.flatnonzero(np.diff(valid)!=1)+1),key=len)
        result.update(regional_tilt_deg=regional_tilt_deg(xy,segment),warning_code=status_value)
    else:
        result=compute_cobb_output(xy,work.shape[1],work.shape[0],status,
                                   vertebra_indices=scope["valid_vertebra_indices"])
        result.update({"model":"tab2_xray_68lm.onnx","pii_redaction_applied":bool(pii.get("pii_redaction_applied",False)),"redacted_regions_count":int(pii.get("redacted_regions_count",0)),"technical_simulation_notice":"Technical Cobb estimate only; phone-captured inputs not clinically validated.","warnings":[],"quality_gate":gate_dict,"regional_tilt_deg":None})
        if enable_tta_uncertainty:
            cobb_unc = estimate_xray_tta_uncertainty(
                work,
                runner,
                xy_orig=xy,
                conf_orig=conf,
                vertebra_indices=scope["valid_vertebra_indices"],
            )
        elif hm_meta is not None and "spatial_cov_norm" in hm_meta:
            cobb_unc = propagate_cobb_uncertainty(
                xy,
                hm_meta["spatial_cov_norm"],
                work.shape[1],
                work.shape[0],
                vertebra_indices=scope["valid_vertebra_indices"],
            )
    result.update(uncertainty_meta)
    result["cobb_uncertainty_deg"] = cobb_unc
    result.update(detected_vertebrae_count=scope["detected_vertebrae_count"],
                  landmarks_68_present=scope["detected_vertebrae_count"]==17,
                  forward_to_tab3=scope["forward_to_tab3"])
    return result
