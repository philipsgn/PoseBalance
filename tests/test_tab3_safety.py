import inspect
from src.tab3_coach.safety_guardrails import evaluate_cobb_safety, check_user_query_safety

def test_cobb_tiers_and_incomplete_scope():
    assert evaluate_cobb_safety(None)["safety_tier"]=="UNSCREENED_NORMAL"
    assert evaluate_cobb_safety(18)["safety_tier"]=="NORMAL"
    warn=evaluate_cobb_safety(32); assert warn["safety_tier"]=="WARNING_BANNER" and warn["warning_banner"] and not warn["exercise_locked"]
    assert evaluate_cobb_safety(42)["exercise_locked"]
    chest=evaluate_cobb_safety(18,"CHEST_INCOMPLETE"); assert chest["forward_blocked"] and chest["notice"]

def test_yoga_twist_rejection_and_ascii_vietnamese():
    result=check_user_query_safety("Can I do deep Yoga twists?")
    assert result["blocked"] and not result["safe"] and "b\u1ec7nh vi\u1ec7n" in result["guidance_vi"]
    source=inspect.getsource(__import__("src.tab3_coach.safety_guardrails",fromlist=["x"]))
    assert "?" not in source
