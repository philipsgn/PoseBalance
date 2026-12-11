import time
import numpy as np
from src.tab3_coach.set_analytics import WorkoutSetTracker

def test_asymmetric_gesture_and_bilateral_no_false_trigger():
    tr=WorkoutSetTracker()
    for k in range(37):
        g=tr.update_frame(k/12,20,30,left_wrist_y=.2,right_wrist_y=.8,nose_y=.5)
    assert g["trigger_finish"] and g["gesture_progress"]==1
    tr=WorkoutSetTracker()
    for k in range(37): g=tr.update_frame(k/12,150,152,left_wrist_y=.2,right_wrist_y=.2,nose_y=.5)
    assert not g["trigger_finish"] and g["gesture_progress"]==0

def test_summary_formula_downsample_and_latency():
    tr=WorkoutSetTracker()
    start=time.perf_counter()
    for k in range(300): tr.update_frame(k/30,100+k%10,90+k%10)
    elapsed=(time.perf_counter()-start)/300*1000
    assert elapsed<.5
    assert 10<=len(tr.history)/10<=15
    payload=tr.generate_set_summary("Arm V-W",total_reps=3,per_rep_duration_s=[2,3,4])
    assert payload["schema"]=="SetSummaryPayload"
    assert payload["asymmetry_pct"]==abs(payload["peak_left_deg"]-payload["peak_right_deg"])/max(payload["peak_left_deg"],payload["peak_right_deg"])*100
    assert payload["avg_sec_per_rep"]==3
    assert payload["advisor_payload"]["schema"]=="AdvisorPayload"
