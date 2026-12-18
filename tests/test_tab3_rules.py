"""Tab 3 deterministic rule contract and Cobb boundary regression tests."""
import numpy as np
import pytest
from src.tab3_coach.exercise_fsm import ExerciseCoach, evaluate_rep_correctness
from src.tab3_coach.safety_guardrails import evaluate_cobb_safety

@pytest.mark.parametrize("angle,tier,ack", [(19.999,"NORMAL",False),(20.,"SPECIALIST_REFERRAL_ADVISORY",True),(39.999,"SPECIALIST_REFERRAL_ADVISORY",True),(40.,"SPECIALIST_REFERRAL_ADVISORY",True)])
def test_exact_cobb_boundary(angle,tier,ack):
    out=evaluate_cobb_safety(angle)
    assert out["safety_tier"]==tier and out["acknowledgement_required"] is ack
    assert out["exercise_locked"] is False and out["warning_banner"] is None
    assert out["advisory_tone"]=="neutral" and out["cobb_uncertainty_deg"]==14.15

def test_squat_rep_rules_and_chest_incomplete_blocking():
    seq=np.array([[165,165,40,40,165,165,k,k,15] for k in (170,125,88,130,170)],dtype=np.float32)
    assert evaluate_rep_correctness(6,seq)["correct"]==1
    # High AI Cobb remains non-locking (neutral advisory); CHEST_INCOMPLETE blocks forward coaching.
    coach_high=ExerciseCoach(6,cobb_deg=40.)
    for a in seq: out_high=coach_high.update(a)
    assert out_high["total_reps"]==1 and not out_high["exercise_locked"]
    coach_chest=ExerciseCoach(6,cobb_deg=40.,film_scope_status="CHEST_INCOMPLETE")
    for a in seq: out_chest=coach_chest.update(a)
    assert out_chest["total_reps"]==0 and out_chest["forward_blocked"]
