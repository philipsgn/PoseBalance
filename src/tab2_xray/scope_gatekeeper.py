"""Confidence and coverage gate for T1-L5 landmark detections."""
from __future__ import annotations
from enum import Enum
import numpy as np

class FilmScopeStatus(str, Enum):
    FULL_SPINE_OK="FULL_SPINE_OK"
    PARTIAL_REGIONAL_ONLY="PARTIAL_REGIONAL_ONLY"
    CHEST_INCOMPLETE="CHEST_INCOMPLETE"

PARTIAL_WARNING_VI="Phim chụp tách vùng — Chỉ mang tính tham khảo cục bộ"
RETAKE_PROMPT_VI="Hãy chụp lại phim toàn trục cột sống"

def evaluate_film_scope(landmarks, confidences=None):
    """Evaluate 17 vertebrae; each vertebra needs four points at confidence >=.70.

    landmarks may be (68,2), (17,4,2), or 68 confidence-bearing (x,y,c) points.
    """
    pts=np.asarray(landmarks, dtype=float)
    if confidences is None and pts.ndim==2 and pts.shape==(68,3):
        confidences=pts[:,2]; pts=pts[:,:2]
    if pts.shape==(17,4,2): pts=pts.reshape(68,2)
    if pts.shape!=(68,2): raise ValueError("landmarks must contain 68 xy points")
    conf=np.ones(68) if confidences is None else np.asarray(confidences,dtype=float).reshape(-1)
    if conf.size==17: conf=np.repeat(conf,4)
    if conf.size!=68: raise ValueError("confidences must contain 17 vertebra or 68 point values")
    valid=np.array([np.isfinite(pts[i*4:(i+1)*4]).all() and np.isfinite(conf[i*4:(i+1)*4]).all() and (conf[i*4:(i+1)*4]>=.70).all() for i in range(17)])
    valid_ids=np.flatnonzero(valid).tolist()
    consecutive=any(all(valid[j:j+6]) for j in range(12))
    # Reject broken vertical chains using vertebral center y order / spacing.
    centers=np.array([np.nanmean(pts[i*4:(i+1)*4,1]) for i in range(17)])
    chain_ok=consecutive
    for i in range(16):
        if valid[i] and valid[i+1] and not (centers[i+1]>centers[i]): chain_ok=False
    if len(valid_ids)>=12 and all(valid[12:17]):
        status=FilmScopeStatus.FULL_SPINE_OK
        return {"film_scope_status":status,"detected_vertebrae_count":len(valid_ids),"valid_vertebra_indices":valid_ids,"forward_to_tab3":True,"warning":None,"user_prompt_vi":None}
    if 6<=len(valid_ids)<=11 and chain_ok:
        status=FilmScopeStatus.PARTIAL_REGIONAL_ONLY
        return {"film_scope_status":status,"detected_vertebrae_count":len(valid_ids),"valid_vertebra_indices":valid_ids,"forward_to_tab3":False,"warning":PARTIAL_WARNING_VI,"user_prompt_vi":None}
    return {"film_scope_status":FilmScopeStatus.CHEST_INCOMPLETE,"detected_vertebrae_count":len(valid_ids),"valid_vertebra_indices":valid_ids,"forward_to_tab3":False,"warning":None,"user_prompt_vi":RETAKE_PROMPT_VI}

film_scope_gate = evaluate_film_scope
