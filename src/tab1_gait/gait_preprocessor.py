"""Shared COCO-17 gait preprocessing for dataset pixels and Gate B frames."""
from __future__ import annotations
import numpy as np

JOINTS = ("nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle")
T = 120
PREPROCESSING_VERSION = "torso_v2_missing_joint_interpolation"

def pose_frames_to_array(pose_frames):
    """Convert PoseFrameCOCO17 dictionaries into (frames,17,3) float32."""
    if isinstance(pose_frames, np.ndarray):
        a=np.asarray(pose_frames,dtype=np.float32)
        if a.ndim != 3 or a.shape[1:] != (17,3): raise ValueError("expected (T,17,3) array")
        return a.copy()
    rows=[]
    for frame in pose_frames:
        by={k.get("name"):k for k in frame.get("keypoints",[])}
        row=[]
        for name in JOINTS:
            k=by.get(name,{})
            row.append((k.get("x_norm",0),k.get("y_norm",0),k.get("confidence",0)))
        rows.append(row)
    if not rows: return np.zeros((0,17,3),dtype=np.float32)
    return np.asarray(rows,dtype=np.float32)

def _resample(a, frames):
    if len(a)==0: return np.zeros((frames,17,3),np.float32)
    if len(a)==1: return np.repeat(a,frames,axis=0)
    ix=np.linspace(0,len(a)-1,frames)
    lo=np.floor(ix).astype(int); hi=np.minimum(lo+1,len(a)-1); w=(ix-lo)[:,None,None]
    return (a[lo]*(1-w)+a[hi]*w).astype(np.float32)

def preprocess_gait_sequence(sequence, frames=T, *, image_size=None):
    """Return (3,T,17) and PAV. For normalized video xy, pass (width, height)."""
    a=pose_frames_to_array(sequence)
    if image_size is not None:
        size=np.asarray(image_size,dtype=np.float32)
        if size.shape!=(2,) or not np.isfinite(size).all() or (size<=0).any():
            raise ValueError("image_size must be a positive (width, height) pair")
        a[...,:2]*=size
    if len(a)==0: a=np.zeros((1,17,3),np.float32)
    a=np.nan_to_num(a,nan=0,posinf=0,neginf=0).astype(np.float32)
    a[...,2]=np.clip(a[...,2],0,1)
    # A detector dropout is missing data, not a landmark at image pixel (0,0).
    # Pass-2 gait scoring has the whole clip: interpolate xy only, retaining zero
    # confidence to identify imputed joints/frames to the network.
    observed=a[...,2]>0
    timeline=np.arange(len(a))
    for joint in range(17):
        valid=observed[:,joint]
        for axis in range(2):
            a[:,joint,axis]=np.interp(timeline,timeline[valid],a[valid,joint,axis]) if valid.any() else 0
    lh,rh,ls,rs=11,12,5,6
    midhip=(a[:,lh,:2]+a[:,rh,:2])*0.5
    midshoulder=(a[:,ls,:2]+a[:,rs,:2])*0.5
    torso=np.linalg.norm(midshoulder-midhip,axis=1)
    # A torso anchor missing for the entire clip cannot be reconstructed.
    if not observed[:,[lh,rh,ls,rs]].any(axis=0).all():
        torso[:]=0
    safe=np.where(torso>1e-6,torso,1.0)
    a[:,:,:2]=(a[:,:,:2]-midhip[:,None,:])/safe[:,None,None]
    a[:,:,:2]=np.where((torso>1e-6)[:,None,None],a[:,:,:2],0)
    a=_resample(a,frames)
    # PAV: shoulder/hip height differences per torso length, plus trunk inclination.
    shd=np.abs(a[:,ls,1]-a[:,rs,1]); phd=np.abs(a[:,lh,1]-a[:,rh,1])
    dx=np.abs(((a[:,ls,0]+a[:,rs,0])-(a[:,lh,0]+a[:,rh,0]))*.5)
    dy=np.abs(((a[:,lh,1]+a[:,rh,1])-(a[:,ls,1]+a[:,rs,1]))*.5)
    tilt=np.degrees(np.arctan2(dx,np.maximum(dy,1e-9)))
    pav={"shd_norm":float(np.mean(shd)),"phd_norm":float(np.mean(phd)),"trunk_tilt_deg":float(np.mean(tilt))}
    return np.transpose(a,(2,0,1)).astype(np.float32),pav

def apply_ablation1_perturbation(sequence, noise_std=0.02, joint_dropout=0.1, frame_dropout=0.1, domain_shift_scale=0.0, seed=None):
    """Apply torso-scaled Gaussian keypoint jitter, dropout, and simulated ViTPose->Gate B shift."""
    rng=np.random.default_rng(seed); a=pose_frames_to_array(sequence)
    if not len(a): return a
    out=a.copy()
    midhip=(out[:,11,:2]+out[:,12,:2])*0.5; midsh=(out[:,5,:2]+out[:,6,:2])*0.5
    torso=np.linalg.norm(midsh-midhip,axis=1)
    valid_torso=torso[torso>1e-6]
    scale=float(np.median(valid_torso)) if len(valid_torso) else 1.0
    if noise_std>0:
        out[...,:2]+=rng.normal(0,noise_std*scale,out[...,:2].shape).astype(np.float32)
    if domain_shift_scale>0:
        # Simulate systematic cross-extractor landmark bias + confidence attenuation
        bias=rng.normal(0,domain_shift_scale*scale,(1,17,2)).astype(np.float32)
        out[...,:2]+=bias
        out[...,2]=np.clip(out[...,2]*rng.uniform(0.75,1.0,out[...,2].shape),0,1).astype(np.float32)
    jm=rng.random((len(a),17))<joint_dropout; fm=rng.random(len(a))<frame_dropout
    out[jm,:]=0; out[fm,:,:]=0
    return out.astype(np.float32)
