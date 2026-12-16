"""Deterministic threshold based exercise phase and rep evaluator."""
from __future__ import annotations
import numpy as np
from .angles_2d import ANGLE_NAMES, EXERCISE_META

CHECKPOINT_LABELS={1:("Straight elbow","Shoulder ROM","Upright trunk"),2:("W-to-V elbow extension","Overhead shoulder","L/R symmetry"),3:("Elbow flexion depth","Full extension","Straight plank hip/knee"),4:("Hip abduction depth","Straight leg","Minimal trunk tilt"),5:("Lunge knee flexion","Balance","Upright torso"),6:("Bilateral squat depth","L/R symmetry","Trunk control")}

def _evaluate(exercise_id, a):
    # a = [l_elbow, r_elbow, l_shoulder, r_shoulder, l_hip, r_hip, l_knee, r_knee, trunk_tilt]
    e=int(exercise_id); mean=lambda i,j:(float(a[i])+float(a[j]))/2
    if e==1: checks=[max(a[0],a[1])>145, max(a[2],a[3])>105, a[8]<22]
    elif e==2: checks=[mean(0,1)>135, max(a[2],a[3])>125, abs(a[2]-a[3])<25 and a[8]<22]
    elif e==3: checks=[min(a[0],a[1])<105 or max(a[0],a[1])>145, min(a[4],a[5])>140, min(a[6],a[7])>145]
    elif e==4: checks=[min(a[4],a[5])<152, min(a[6],a[7])>140, a[8]<22]
    elif e==5: checks=[min(a[6],a[7])<115, abs(a[6]-a[7])<55, a[8]<22]
    else: checks=[mean(6,7)<120, abs(a[6]-a[7])<25, a[8]<46]
    return checks

def evaluate_rep_correctness(exercise_id, angles_tx9, subtype="", *, lunge_extension_knees=None):
    values=np.asarray(angles_tx9,dtype=np.float32)
    if values.ndim==1: values=values[None,:]
    if values.ndim!=2 or values.shape[1]!=9: raise ValueError("angles_tx9 must have shape (T, 9) or (9,)")
    e=int(exercise_id)
    le,re,ls,rs,lh,rh,lk,rk,tr=[values[:,i] for i in range(9)]
    if e==1:
        active_elb=re if "right" in subtype.lower() else le if "left" in subtype.lower() else np.maximum(le,re)
        active_sh=rs if "right" in subtype.lower() else ls if "left" in subtype.lower() else np.maximum(ls,rs)
        c1=bool(np.percentile(active_elb,50)>148)
        c2=bool(np.max(active_sh)>118)
        c3=bool(np.max(tr)<16)
    elif e==2:
        c1=bool(np.min(0.5*(le+re))<95 and np.max(0.5*(le+re))>142)
        c2=bool(np.max(0.5*(ls+rs))>135)
        c3=bool(np.median(np.abs(ls-rs))<22 and np.max(tr)<15)
    elif e==3:
        elb=0.5*(le+re)
        c1=bool(np.min(elb)<72)
        c2=bool(np.max(elb)>148)
        c3=bool(np.min(lh)>145 and np.min(rh)>145 and np.min(lk)>145 and np.min(rk)>145)
    elif e==4:
        c1=bool(np.min(np.minimum(lh,rh))<148)
        c2=bool(np.min(np.minimum(lk,rk))>138)
        c3=bool(np.max(tr)<22)
    elif e==5:
        knee_min=np.minimum(lk,rk)
        c1=bool(np.min(knee_min)<=102)
        extension_knees = values[:, 6:8]
        if lunge_extension_knees is not None:
            extension_knees = np.asarray(lunge_extension_knees, dtype=np.float32)
            if extension_knees.shape != (len(values), 2) or not np.isfinite(extension_knees).all():
                raise ValueError("Leg Lunge extension knees must be finite with shape (T, 2)")
        c2=bool(np.max(extension_knees)>=145)
        c3=bool(np.max(tr)<22)
    else:
        knee=0.5*(lk+rk)
        c1=bool(58<=np.min(knee)<=105)
        c2=bool(np.percentile(np.abs(lk-rk),90)<22)
        c3=bool(np.max(tr)<46)
    checks=[c1,c2,c3]
    names=CHECKPOINT_LABELS[e]
    failed=[i+1 for i,c in enumerate(checks) if not c]
    return {"correct":int(all(checks)),"failed_checkpoints":[{"number":i,"name":names[i-1]} for i in failed],"metrics":{"frames":len(values),"checkpoints_passed":checks,"subtype":subtype}}

class ExerciseCoach:
    def __init__(self, exercise_id, target_reps=10, cobb_deg=None, film_scope_status="FULL_SPINE_OK"):
        if int(exercise_id) not in EXERCISE_META: raise ValueError("exercise_id must be in 1..6")
        self.exercise_id=int(exercise_id); self.target_reps=int(target_reps); self.total_reps=0; self.correct_reps=0; self.wrong_reps=0; self.state="IDLE"; self._active=False
        self._rep_frames=[]; self._last_checks=None
        from .safety_guardrails import evaluate_cobb_safety
        self.safety=evaluate_cobb_safety(cobb_deg,film_scope_status)
    def update(self, angles9, latency_ms=0.0):
        a=np.asarray(angles9,dtype=np.float32).reshape(9); checks=_evaluate(self.exercise_id,a)
        m=float(np.mean(a[:2])); e=self.exercise_id
        if e==1:
            metric=float(max(a[2],a[3])); eccentric, peak, ret = metric>70, metric>110, metric<50
        elif e==2:
            metric=m; eccentric, peak, ret = metric<100, metric>145, metric<100
        elif e==3:
            metric=m; eccentric, peak, ret = metric<120, metric<90, metric>150
        elif e==4:
            metric=float(min(a[4],a[5])); eccentric, peak, ret = metric<158, metric<145, metric>162
        else:
            metric=float(min(a[6],a[7])); eccentric, peak, ret = metric<140, metric<110, metric>155
        if not self.safety["exercise_locked"] and not self.safety["forward_blocked"]:
            if peak:
                self.state="PEAK"; self._active=True; self._rep_frames.append(a)
            elif eccentric and not self._active:
                self.state="ECCENTRIC"; self._active=True; self._rep_frames=[a]
            elif self._active and not ret:
                self._rep_frames.append(a)
            elif ret and self._active and self.state in ("PEAK","ECCENTRIC"):
                self.state="CONCENTRIC"; self._rep_frames.append(a); self.total_reps+=1
                rep_eval=evaluate_rep_correctness(self.exercise_id,np.asarray(self._rep_frames,dtype=np.float32))
                self._last_checks=list(rep_eval["metrics"]["checkpoints_passed"])
                if rep_eval["correct"]: self.correct_reps+=1
                else: self.wrong_reps+=1
                self._active=False; self._rep_frames=[]
            elif not self._active: self.state="IDLE"
        display_checks=self._last_checks if (self._last_checks is not None and not self._active) else checks
        statuses=["GREEN" if c else "RED" if self.total_reps else "GRAY" for c in display_checks]
        meta=EXERCISE_META[self.exercise_id]
        return {"schema":"ExerciseCoachOutput","dataset_grounding":"REHAB24-6","exercise":meta["name"],"cobb_warning_threshold_deg":25.0,"cobb_lock_threshold_deg":40.0,
                "safety_tier":self.safety["safety_tier"],"exercise_locked":self.safety["exercise_locked"],"forward_blocked":self.safety["forward_blocked"],"observable_2d_angle_deg":float(metric),"calibrated_3d_angle_deg":None,"axial_rotation_predicted":False,
                "fsm_state":self.state,"valid_rep_count":self.correct_reps,"total_reps":self.total_reps,"correct_reps":self.correct_reps,"wrong_reps":self.wrong_reps,
                "rep_label":f"Rep {self.total_reps}/{self.target_reps} \u00b7 \u0111\u00fang {self.correct_reps} \u00b7 sai {self.wrong_reps}","angles":dict(zip(ANGLE_NAMES,map(float,a))),
                "checkpoints":[{"number":i+1,"name":n,"status":statuses[i]} for i,n in enumerate(CHECKPOINT_LABELS[self.exercise_id])],
                "active_error_joints":[ANGLE_NAMES[i] for i,c in enumerate(display_checks) if not c],"safety_guardrail_flags":[self.safety["safety_tier"]] if self.safety["safety_tier"]!="NORMAL" else [],
                "anatomy_loop_path":meta["anatomy_loop_path"],"recommended_camera_deg":meta["recommended_camera_deg"],"latency_ms":float(latency_ms)}

ExerciseFSM=ExerciseCoach
