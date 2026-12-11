"""CPU ONNX gait classifier with selective abstention metadata."""
from __future__ import annotations
import numpy as np

class GaitClassifierOnnx:
    CLASSES=("Negative","Neutral","Positive")
    def __init__(self, model_path="models/tab1_gait.onnx", inference_session_cls=None, confidence_threshold=0.45, entropy_threshold=1.05, backbone_candidate="DRF"):
        if inference_session_cls is None:
            import onnxruntime as ort
            inference_session_cls=ort.InferenceSession
            self.session=inference_session_cls(str(model_path),providers=["CPUExecutionProvider"])
        else:
            try: self.session=inference_session_cls(str(model_path),providers=["CPUExecutionProvider"])
            except TypeError: self.session=inference_session_cls(str(model_path))
        self.model_name=str(model_path).replace("\\","/").split("/")[-1]
        self.backbone_candidate=str(backbone_candidate)
        self.confidence_threshold=float(confidence_threshold); self.entropy_threshold=float(entropy_threshold)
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
        logits-=np.max(logits); probs=np.exp(logits); probs/=probs.sum()
        entropy=float(-np.sum(probs*np.log(np.maximum(probs,1e-12))))
        idx=int(np.argmax(probs)); accepted=float(probs[idx])>=self.confidence_threshold and entropy<=self.entropy_threshold
        output={"schema":"GaitScreeningOutput","model":self.model_name,"backbone_candidate":self.backbone_candidate,"sequence_frames":int(x.shape[-2]),"mean_shd_norm":float((pav or {}).get("shd_norm",0)),"mean_phd_norm":float((pav or {}).get("phd_norm",0)),"mean_trunk_tilt_deg":float((pav or {}).get("trunk_tilt_deg",0)),"unit_policy":"normalized_ratio_and_degrees_only","predicted_class":self.CLASSES[idx] if accepted else None,"probabilities":dict(zip(self.CLASSES,map(float,probs))),"selective_prediction":{"accepted":accepted,"confidence":float(probs[idx]),"entropy":entropy},"disclaimer":"Non-invasive screening indicator only; clinical exam required for diagnosis."}
        return output
    __call__=predict
    def close(self):
        self.session=None
    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
