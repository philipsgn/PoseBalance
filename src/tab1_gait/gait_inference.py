"""CPU ONNX gait classifier with selective abstention metadata."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import numpy as np
from src.core_vision.ort_runtime import (
    DEFAULT_TAB1_INTRA_OP_THREADS,
    TAB1_INTRA_OP_ENV,
    build_ort_session_options,
    resolve_ort_intra_op_threads,
)
from .gait_preprocessor import pose_frames_to_array, preprocess_gait_sequence

class GaitClassifierOnnx:
    CLASSES=("Negative","Neutral","Positive")
    # Default threshold bound to A2 3-seed ensemble (Phase 8, T=1.0, offset=0.0) locked on VAL (n=149, 15 positive) at Spec>=90%.
    POSITIVE_VS_REST_VAL_SPEC90_THRESHOLD=0.7740661849134934
    LEGACY_FALLBACK_VAL_SPEC90_THRESHOLD=0.365628
    def __init__(self, model_path="models/tab1_gait.onnx", inference_session_cls=None, confidence_threshold=0.45, entropy_threshold=1.05, backbone_candidate="DRF", temperature=1.0, positive_vs_rest_threshold=None, expected_model_sha256=None):
        temp = float(temperature)
        if not np.isfinite(temp) or temp <= 0.0:
            raise ValueError("temperature must be a finite positive scalar")
        thr = self.POSITIVE_VS_REST_VAL_SPEC90_THRESHOLD if positive_vs_rest_threshold is None else float(positive_vs_rest_threshold)
        if not np.isfinite(thr) or not (0.0 < thr < 1.0):
            raise ValueError("positive_vs_rest_threshold must be a finite scalar in (0, 1)")
        if expected_model_sha256 is not None:
            actual_sha = sha256(Path(model_path).read_bytes()).hexdigest().lower()
            expected_sha = str(expected_model_sha256).strip().lower()
            if actual_sha != expected_sha:
                raise ValueError(f"Model SHA-256 mismatch for threshold binding: expected {expected_sha}, got {actual_sha}")
        if inference_session_cls is None:
            import onnxruntime as ort
            threads = resolve_ort_intra_op_threads(TAB1_INTRA_OP_ENV, DEFAULT_TAB1_INTRA_OP_THREADS)
            opts = build_ort_session_options(ort, intra_op_threads=threads)
            inference_session_cls=ort.InferenceSession
            self.session=inference_session_cls(str(model_path),sess_options=opts,providers=["CPUExecutionProvider"])
            self.intra_op_threads=threads
        else:
            try: self.session=inference_session_cls(str(model_path),providers=["CPUExecutionProvider"])
            except TypeError: self.session=inference_session_cls(str(model_path))
            self.intra_op_threads=None
        self.model_name=str(model_path).replace("\\","/").split("/")[-1]
        self.backbone_candidate=str(backbone_candidate)
        self.confidence_threshold=float(confidence_threshold); self.entropy_threshold=float(entropy_threshold)
        self.temperature=temp
        self.positive_vs_rest_threshold=thr
        self.inputs=self.session.get_inputs()
    def predict(self, skeleton, pav=None):
        x=np.asarray(skeleton,dtype=np.float32)
        if x.ndim==3: x=x[None,...]
        feed={self.inputs[0].name:x}
        if len(self.inputs)>1:
            p=pav or {}; pv=np.asarray([[p.get("shd_norm",0),p.get("phd_norm",0),p.get("trunk_tilt_deg",0)]],np.float32)
            feed[self.inputs[1].name]=pv
        raw=self.session.run(None,feed)[0]
        logits=np.asarray(raw,dtype=np.float64).reshape(-1,3)[0]
        if not np.isfinite(logits).all():
            return self._retake("NONFINITE_MODEL_OUTPUT")
        scaled=logits/self.temperature
        scaled-=np.max(scaled); probs=np.exp(scaled); probs/=probs.sum()
        entropy=float(-np.sum(probs*np.log(np.maximum(probs,1e-12))))
        idx=int(np.argmax(probs)); accepted=float(probs[idx])>=self.confidence_threshold and entropy<=self.entropy_threshold
        calibrated = abs(self.temperature - 1.0) > 1e-6
        pos_prob = float(probs[2])
        check_recommended = bool(accepted and pos_prob >= self.positive_vs_rest_threshold)
        signal_code = ("SIGNAL_CHECK" if check_recommended else "NO_SIGNAL") if accepted else None
        signal_vi = ("Tín hiệu cần kiểm tra" if check_recommended else "Chưa ghi nhận tín hiệu bất thường rõ") if accepted else None
        output={"schema":"GaitScreeningOutput","model":self.model_name,"backbone_candidate":self.backbone_candidate,"sequence_frames":int(x.shape[-2]),"mean_shd_norm":float((pav or {}).get("shd_norm",0)),"mean_phd_norm":float((pav or {}).get("phd_norm",0)),"mean_trunk_tilt_deg":float((pav or {}).get("trunk_tilt_deg",0)),"unit_policy":"normalized_ratio_and_degrees_only","predicted_class":self.CLASSES[idx] if accepted else None,"probabilities":dict(zip(self.CLASSES,map(float,probs))),"positive_probability":pos_prob if accepted else None,"positive_vs_rest_threshold":float(self.positive_vs_rest_threshold),"screening_signal":signal_code,"screening_signal_vi":signal_vi,"calibration":{"method":"temperature_scaling" if calibrated else "none","temperature":float(self.temperature),"calibrated":calibrated},"selective_prediction":{"accepted":accepted,"confidence":float(probs[idx]),"entropy":entropy},"disclaimer":"Non-invasive screening indicator only; sensitivity ~0.52 (may miss ~half of positive cases); clinical exam required for diagnosis."}
        if not accepted:
            output["user_prompt_vi"] = "Độ tin cậy dáng đi chưa đủ để kết luận — hãy quay lại đoạn đi bộ rõ toàn thân (5–10 giây)."
        return output

    def predict_clip(self, frames, *, image_size):
        """Validate captured COCO-17 frames before submitting a clip to ONNX."""
        frames = tuple(frames)
        observed = [frame for frame in frames if frame is not None]
        if not observed:
            return self._retake("NO_POSE")
        try:
            timestamps = np.asarray([frame.get("timestamp_ms", np.nan) for frame in observed], dtype=float)
        except (TypeError, ValueError):
            return self._retake("INVALID_TIMESTAMPS")
        if not np.isfinite(timestamps).all() or (timestamps < 0).any() or (np.diff(timestamps) <= 0).any():
            return self._retake("INVALID_TIMESTAMPS")
        pose_frames = [frame if frame is not None else {"keypoints": []} for frame in frames]
        array = pose_frames_to_array(pose_frames)
        anchors = array[:, [5, 6, 11, 12], :]
        midpoint_delta = anchors[:, :2, :2].mean(axis=1) - anchors[:, 2:, :2].mean(axis=1)
        torso_length = np.linalg.norm(midpoint_delta, axis=1)
        valid = (np.isfinite(anchors).all(axis=(1, 2)) & (anchors[:, :, 2] > 0).all(axis=1)
                 & (torso_length > 1e-6))
        if not valid.any():
            return self._retake("MISSING_TORSO_ANCHORS")
        skeleton, pav = preprocess_gait_sequence(array, image_size=image_size)
        return self.predict(skeleton, pav)

    def _retake(self, reason):
        return {"schema": "GaitScreeningOutput", "model": self.model_name, "backbone_candidate": self.backbone_candidate,
                "sequence_frames": 0, "mean_shd_norm": None, "mean_phd_norm": None, "mean_trunk_tilt_deg": None,
                "unit_policy": "normalized_ratio_and_degrees_only", "predicted_class": None, "probabilities": None,
                "positive_probability": None, "positive_vs_rest_threshold": float(self.positive_vs_rest_threshold),
                "screening_signal": None, "screening_signal_vi": None,
                "selective_prediction": {"accepted": False, "confidence": None, "entropy": None, "reason": reason},
                "user_prompt_vi": "Hãy quay lại đoạn đi bộ với toàn thân trong khung hình.",
                "disclaimer": "Non-invasive screening indicator only; clinical exam required for diagnosis."}

    __call__=predict
    def close(self):
        self.session=None
    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
