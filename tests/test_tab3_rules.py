"""Tab 3 deterministic rule contract and Cobb boundary regression tests."""
import numpy as np
import pytest
from src.tab3_coach.exercise_fsm import ExerciseCoach, evaluate_rep_correctness
from src.tab3_coach.safety_guardrails import evaluate_cobb_safety

@pytest.mark.parametrize("angle,tier,locked", [(24.999,"NORMAL",False),(25.,"WARNING_BANNER",False),(39.999,"WARNING_BANNER",False),(40.,"LOCKED",True)])
def test_exact_cobb_boundary(angle,tier,locked):
    out=evaluate_cobb_safety(angle)
    assert out["safety_tier"]==tier and out["exercise_locked"]==locked

def test_squat_rep_rules_and_locked_coaching():
    seq=np.array([[165,165,40,40,165,165,k,k,15] for k in (170,125,88,130,170)],dtype=np.float32)
    assert evaluate_rep_correctness(6,seq)["correct"]==1
    coach=ExerciseCoach(6,cobb_deg=40.)
    for a in seq: out=coach.update(a)
    assert out["total_reps"]==0 and out["exercise_locked"]
