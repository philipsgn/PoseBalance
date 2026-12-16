"""Algebraic Cobb angles and L5-anchored CSVL convexity."""
from __future__ import annotations
from itertools import combinations
import numpy as np

VERTEBRA_NAMES = (
    "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9",
    "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5",
)

def _points(landmarks,width=None,height=None, *, vertebra_indices=None):
    a=np.asarray(landmarks,dtype=float)
    if a.shape==(136,):
        # AASCE CSV rows store all x followed by all y, normalized by image size.
        a=np.column_stack((a[:68]*(width or 1),a[68:]*(height or 1)))
    elif a.shape in ((68,2), (17,4,2)):
        a=a.reshape(68,2).copy()
        selected = a if vertebra_indices is None else a.reshape(17,4,2)[vertebra_indices]
        if width is not None and height is not None and np.nanmax(np.abs(selected))<=1.5:
            a[:,0]*=width; a[:,1]*=height
    if a.shape!=(68,2): raise ValueError("landmarks must be 68 xy corners")
    measured = a if vertebra_indices is None else a.reshape(17,4,2)[vertebra_indices]
    if not np.isfinite(measured).all(): raise ValueError("measured landmarks must be finite")
    return a

def _midline_segments(p):
    q=p.reshape(17,4,2)
    # [TL, TR, BL, BR]: connect the midpoints of the left and right sides.
    return .5*(q[:,:2]+q[:,2:])


def _midline_vectors(p):
    segments = _midline_segments(p)
    return segments[:,1]-segments[:,0]

def _acute_deg(a,b):
    cosine=np.clip(abs(float(np.dot(a,b)))/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),-1,1)
    return float(np.degrees(np.arccos(cosine)))

def regional_tilt_deg(landmarks, vertebra_indices=None, width=None, height=None):
    ids=list(range(17)) if vertebra_indices is None else sorted(set(map(int,vertebra_indices)))
    if len(ids)<2:return 0.0
    p=_points(landmarks,width,height,vertebra_indices=ids); v=_midline_vectors(p)
    return max((_acute_deg(v[i],v[j]) for i,j in combinations(ids,2)),default=0.0)

def compute_cobb_output(landmarks,width=None,height=None,film_scope_status="FULL_SPINE_OK", *, vertebra_indices=None):
    ids = list(range(17)) if vertebra_indices is None else sorted(set(map(int, vertebra_indices)))
    if len(ids) < 2 or 16 not in ids:
        raise ValueError("Cobb measurement requires two vertebrae and the L5 anchor")
    p=_points(landmarks,width,height,vertebra_indices=ids); v=_midline_vectors(p)
    pairs=[(i,j,_acute_deg(v[i],v[j])) for i,j in combinations(ids,2)]
    pos1,pos2,main=max(pairs,key=lambda t:t[2])
    # Curves are anchored to the major curve endpoints and constrained to their regions.
    pt=max((_acute_deg(v[i],v[j]) for i,j in combinations((i for i in ids if i<=pos1),2)),default=0.0)
    tl=max((_acute_deg(v[i],v[j]) for i,j in combinations((i for i in ids if i>=pos2),2)),default=0.0)
    # L5 center midpoint [indices 64..67] is the CSVL anchor (no S1 exists in AASCE).
    l5_mid=np.mean(p[64:68],axis=0); centers=p.reshape(17,4,2).mean(axis=1)
    offsets=centers[:,0]-l5_mid[0]
    apex_idx=ids[int(np.argmax(np.abs(offsets[ids])))]; offset=float(offsets[apex_idx])
    offset_norm=offset/float(width) if width else offset
    # AP L-marker convention reverses displayed laterality.
    direction="Lồi Phải" if offset<0 else "Lồi Trái"
    apex=centers[apex_idx]
    segments = _midline_segments(p)
    def lines_norm(scale):
        return {"utv": (segments[pos1] / scale).ravel().tolist(),
                "ltv": (segments[pos2] / scale).ravel().tolist()}
    if width and height:
        w_f, h_f = float(width), float(height)
        start_xy=[float(apex[0]/w_f),float(apex[1]/h_f)]
        end_xy=[float(l5_mid[0]/w_f),float(apex[1]/h_f)]
        csvl_x_norm=float(l5_mid[0]/w_f)
        endplate_lines_norm=lines_norm((w_f, h_f))
    else:
        start_xy=apex.tolist(); end_xy=[float(l5_mid[0]),float(apex[1])]
        is_norm = float(np.nanmax(np.abs(p))) <= 1.5
        csvl_x_norm=float(l5_mid[0]) if is_norm else None
        endplate_lines_norm=lines_norm(1) if is_norm else None
    arrow={"start_xy":start_xy,"end_xy":end_xy}
    return {"schema":"XRayCobbOutput","film_scope_status":getattr(film_scope_status,"value",film_scope_status),
      "detected_vertebrae_count":len(ids),"landmarks_68_present":len(ids)==17,
      "cobb_angles_deg":{"proximal_thoracic":pt,"main_thoracic":main,"thoracolumbar_lumbar":tl,"cobb_max":max(pt,main,tl)},
      "convexity_direction":direction,"csvl_apex_offset_norm":offset_norm,
      "convexity_arrow_vector":arrow,"main_curve_positions":[pos1,pos2],
      "utv_label":VERTEBRA_NAMES[pos1],"ltv_label":VERTEBRA_NAMES[pos2],"apex_label":VERTEBRA_NAMES[apex_idx],
      "csvl_x_norm":csvl_x_norm,"endplate_lines_norm":endplate_lines_norm}

solve_cobb=compute_cobb_output
