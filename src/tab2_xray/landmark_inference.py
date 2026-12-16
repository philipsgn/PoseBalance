"""ONNX inference and preprocessing for the Tab 2 68-landmark model."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import time

import cv2
import numpy as np

from src.core_vision.quality_gate import QualityGate
from .cobb_solver import VERTEBRA_NAMES, compute_cobb_output, regional_tilt_deg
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

            # Leave CPU headroom for the image pipeline on the four-thread laptop.
            options = ort.SessionOptions()
            options.intra_op_num_threads = 3
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        self.input_name = self.session.get_inputs()[0].name if self.session is not None and hasattr(self.session, "get_inputs") else "input"

    def _raw_outputs(self, tensor: np.ndarray) -> Any:
        if self.infer_callable is not None:
            return self.infer_callable(tensor)
        if hasattr(self.session, "run"):
            names = [o.name for o in self.session.get_outputs()] if hasattr(self.session, "get_outputs") else None
            return self.session.run(names, {self.input_name: tensor})
        return self.session(tensor)

    def decode_outputs(self, outputs: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(outputs, dict):
            lower = {str(k).lower(): np.asarray(v) for k, v in outputs.items()}
            if "landmarks_norm" in lower:
                xy = lower["landmarks_norm"].reshape(-1, 68, 2)[0]
                conf = lower.get("confidences", lower.get("confidence", np.ones((1,68))))
                return np.clip(xy, 0, 1).astype(np.float32), np.clip(conf.reshape(-1,68)[0], 0, 1).astype(np.float32)
            if "simcc_x" in lower and "simcc_y" in lower:
                return self._decode_simcc(lower["simcc_x"], lower["simcc_y"])
            outputs = list(outputs.values())
        if isinstance(outputs, (tuple, list)):
            arrays = [np.asarray(x) for x in outputs]
            if len(arrays) >= 2 and arrays[0].shape[-2:] == (68, 2):
                xy = arrays[0].reshape(-1,68,2)[0]
                conf = arrays[1].reshape(-1,68)[0]
                return np.clip(xy,0,1).astype(np.float32), np.clip(conf,0,1).astype(np.float32)
            if len(arrays) >= 2 and arrays[0].ndim >= 2 and arrays[1].ndim >= 2:
                return self._decode_simcc(arrays[0], arrays[1])
            outputs = arrays[0]
        arr = np.asarray(outputs)
        if arr.ndim == 4 and arr.shape[1] == 68:
            heat = arr[0].astype(np.float64)
            h,w=heat.shape[-2:]
            probs=_softmax(heat.reshape(68,-1),axis=1).reshape(68,h,w)
            xs=np.arange(w,dtype=np.float64)[None,None,:]
            ys=np.arange(h,dtype=np.float64)[None,:,None]
            x=(probs*xs).sum((1,2)); y=(probs*ys).sum((1,2))
            peak=heat.reshape(68,-1).max(axis=1)
            return np.column_stack((x/max(w-1,1),y/max(h-1,1))).astype(np.float32), (1/(1+np.exp(-np.clip(peak,-30,30)))).astype(np.float32)
        if arr.ndim >= 2 and arr.shape[-2:] == (68,2):
            xy=arr.reshape(-1,68,2)[0]
            return np.clip(xy,0,1).astype(np.float32), np.ones(68,np.float32)
        raise ValueError("unsupported landmark model output; expected direct, heatmap, or SimCC")

    @staticmethod
    def _decode_simcc(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        ax=np.asarray(x,dtype=np.float64).reshape(-1,68,np.asarray(x).shape[-1])[0]
        ay=np.asarray(y,dtype=np.float64).reshape(-1,68,np.asarray(y).shape[-1])[0]
        px=_softmax(ax,axis=-1); py=_softmax(ay,axis=-1)
        xx=(px*np.arange(ax.shape[-1])).sum(-1)/max(ax.shape[-1]-1,1)
        yy=(py*np.arange(ay.shape[-1])).sum(-1)/max(ay.shape[-1]-1,1)
        conf=np.sqrt(px.max(-1)*py.max(-1))
        return np.column_stack((xx,yy)).astype(np.float32), np.clip(conf,0,1).astype(np.float32)

    def predict(self, image: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        h,w=np.asarray(image).shape[:2]
        xy,conf=self.decode_outputs(self._raw_outputs(preprocess_xray_tensor(image,self.input_size)))
        # Model coordinates are normalized over the resized input; map to original frame pixels.
        return (np.clip(xy,0,1)*np.asarray([w,h],dtype=np.float32)), conf

    def infer(self, image: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        return self.predict(image)


def _summarize_vertebra_uncertainty(conf_68: np.ndarray) -> dict[str, Any]:
    scores = np.asarray(conf_68, dtype=np.float64).reshape(17, 4)
    items = []
    for idx, name in enumerate(VERTEBRA_NAMES):
        row = scores[idx]
        min_c = float(np.min(row))
        mean_c = float(np.mean(row))
        items.append(
            {
                "name": name,
                "index": idx,
                "min_conf": round(min_c, 4),
                "mean_conf": round(mean_c, 4),
                "uncertainty": round(max(0.0, 1.0 - min_c), 4),
                "low_confidence": bool(min_c < 0.70),
            }
        )
    return {
        "vertebra_uncertainty": items,
        "mean_landmark_confidence": round(float(np.mean(scores)), 4),
        "min_landmark_confidence": round(float(np.min(scores)), 4),
    }


def _empty_contract(pii: dict[str, Any], status: str, warning: str | None, prompt: str, *, quality_gate: dict | None = None) -> dict:
    return {"schema":"XRayCobbOutput","model":"tab2_xray_68lm.onnx",
        "pii_redaction_applied":bool(pii.get("pii_redaction_applied",False)),"redacted_regions_count":int(pii.get("redacted_regions_count",0)),
        "film_scope_status":status,"detected_vertebrae_count":0,"landmarks_68_present":False,
        "regional_tilt_deg":None,"forward_to_tab3":False,
        "cobb_angles_deg":{"proximal_thoracic":None,"main_thoracic":None,"thoracolumbar_lumbar":None,"cobb_max":None},
        "convexity_direction":None,"csvl_apex_offset_norm":None,"convexity_arrow_vector":None,
        "vertebra_uncertainty":[],"mean_landmark_confidence":None,"min_landmark_confidence":None,
        "technical_simulation_notice":"Technical Cobb estimate only; phone-captured inputs not clinically validated.",
        "warnings":[warning] if warning else [],"user_prompt_vi":prompt,"quality_gate":quality_gate}


def analyze_xray(image: np.ndarray, apply_clahe: bool = True, apply_pii_redaction: bool = True, *, model: XRayLandmarkOnnx | None = None, quality_gate: QualityGate | None = None) -> dict:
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
    xy,conf=runner.predict(work)
    uncertainty_meta=_summarize_vertebra_uncertainty(conf)
    scope=evaluate_film_scope(xy,conf)
    status=scope["film_scope_status"]
    status_value=getattr(status,"value",status)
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
    result.update(uncertainty_meta)
    result.update(detected_vertebrae_count=scope["detected_vertebrae_count"],
                  landmarks_68_present=scope["detected_vertebrae_count"]==17,
                  forward_to_tab3=scope["forward_to_tab3"])
    return result
