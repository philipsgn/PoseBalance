"""Low-cost workout set waveform and asymmetric finish gesture analytics."""
from __future__ import annotations
from collections import deque
import numpy as np

class WorkoutSetTracker:
    def __init__(self, sample_hz=12.0, hold_s=2.0, up_margin=0.12, down_margin=0.12):
        if not 10 <= sample_hz <= 15: raise ValueError("sample_hz must be between 10 and 15")
        self.sample_hz=float(sample_hz); self.sample_period=1/self.sample_hz
        self.hold_s=float(hold_s); self.up_margin=float(up_margin); self.down_margin=float(down_margin)
        self.history=[]; self.rep_durations=[]; self.common_mistakes=[]; self._last_sample=None
        self._gesture_start=None; self.gesture_progress=0.0; self.trigger_finish=False; self.gesture_side=None
    def check_finish_gesture(self, t, left_wrist_y, right_wrist_y, nose_y, torso_len=1.0, down_margin=None):
        down=self.down_margin if down_margin is None else float(down_margin)
        left_up=left_wrist_y < nose_y-self.up_margin*torso_len
        right_up=right_wrist_y < nose_y-self.up_margin*torso_len
        left_down=left_wrist_y > nose_y+down*torso_len
        right_down=right_wrist_y > nose_y+down*torso_len
        side="left" if left_up and right_down else "right" if right_up and left_down else None
        if side is None: self._gesture_start=None; self.gesture_progress=0.0; self.trigger_finish=False; self.gesture_side=None
        else:
            if self._gesture_start is None: self._gesture_start=float(t)
            self.gesture_side=side; self.gesture_progress=float(np.clip((float(t)-self._gesture_start)/self.hold_s,0,1))
            self.trigger_finish=self.gesture_progress>=1.0
        return {"gesture_progress":self.gesture_progress,"trigger_finish":self.trigger_finish,"gesture_side":self.gesture_side}
    def update_frame(self, t, left_deg, right_deg, *, left_wrist_y=None, right_wrist_y=None, nose_y=None, torso_len=1.0, rep_completed=False, rep_duration_s=None, common_mistakes=None):
        t=float(t)
        if self._last_sample is None or t-self._last_sample >= self.sample_period-1e-9:
            self.history.append({"t":t,"l_deg":float(left_deg),"r_deg":float(right_deg)}); self._last_sample=t
        if rep_completed and rep_duration_s is not None: self.rep_durations.append(float(rep_duration_s))
        if common_mistakes: self.common_mistakes.extend(common_mistakes)
        if left_wrist_y is not None and right_wrist_y is not None and nose_y is not None:
            g=self.check_finish_gesture(t,left_wrist_y,right_wrist_y,nose_y,torso_len)
        else: g={"gesture_progress":self.gesture_progress,"trigger_finish":self.trigger_finish,"gesture_side":self.gesture_side}
        return g
    def generate_set_summary(self, exercise="", total_reps=None, per_rep_duration_s=None):
        h=self.history; reps=list(self.rep_durations if per_rep_duration_s is None else per_rep_duration_s)
        n=len(reps) if total_reps is None else int(total_reps)
        left=[x['l_deg'] for x in h]; right=[x['r_deg'] for x in h]
        pl=max(left,default=0.0); pr=max(right,default=0.0); denom=max(pl,pr)
        asym=abs(pl-pr)/denom*100 if denom else 0.0
        duration=max(0.0,h[-1]['t']-h[0]['t']) if len(h)>1 else 0.0
        avg=float(np.mean(reps)) if reps else (duration/n if n else 0.0)
        fatigue=max(0.0,(np.mean(reps[-max(1,len(reps)//3):])-np.mean(reps[:max(1,len(reps)//3)]))/max(np.mean(reps[:max(1,len(reps)//3)]),1e-8)*100) if len(reps)>=2 else 0.0
        errors=list(dict.fromkeys(self.common_mistakes))
        return {"schema":"SetSummaryPayload","exercise":exercise,"total_reps":n,"set_duration_s":duration,
                "avg_sec_per_rep":avg,"peak_left_deg":pl,"peak_right_deg":pr,"asymmetry_pct":asym,
                "fatigue_pct":float(fatigue),"per_rep_duration_s":reps,"waveform_sample_hz":self.sample_hz,
                "waveform_history":list(h),"common_form_errors":errors,
                "gesture_trigger":"ASYMMETRIC_ONE_HAND_OVERHEAD_2S",
                "advisor_payload":{"schema":"AdvisorPayload","execution_mode":"asynchronous_background",
                    "fallback_policy":"deterministic_vietnamese_template","source_tab":"tab3_coach",
                    "cobb_max_deg":None,"convexity_direction":None,"used_template_fallback":True,
                    "advisor_summary_vi":"H\u00e3y t\u1eadp ch\u1eadm v\u00e0 d\u1eebng l\u1ea1i n\u1ebfu th\u1ea5y \u0111au.",
                    "disclaimer_vi":"C\u00f4ng c\u1ee5 h\u1ed7 tr\u1ee3 v\u1eadn \u0111\u1ed9ng, kh\u00f4ng thay th\u1ebf b\u00e1c s\u0129."}}
