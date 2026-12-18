import inspect
from src.tab3_coach.safety_guardrails import evaluate_cobb_safety, check_user_query_safety

def test_cobb_tiers_and_incomplete_scope():
    assert evaluate_cobb_safety(None)["safety_tier"]=="UNSCREENED_NORMAL"
    normal=evaluate_cobb_safety(18)
    assert normal["safety_tier"]=="NORMAL" and not normal["acknowledgement_required"] and not normal["exercise_locked"]
    adv=evaluate_cobb_safety(32,cobb_uncertainty_deg=5.2)
    assert adv["safety_tier"]=="SPECIALIST_REFERRAL_ADVISORY" and adv["advisory_tone"]=="neutral"
    assert adv["acknowledgement_required"] and adv["warning_banner"] is None and not adv["exercise_locked"]
    assert adv["cobb_uncertainty_deg"]==5.2 and "32.0°" in str(adv["advisory_text"]) and "p90 |AE|" in str(adv["advisory_text"])
    assert "14.15°" in str(adv["advisory_text"]) and "5.2°" not in str(adv["advisory_text"])
    assert "±" not in str(adv["advisory_text"])
    high=evaluate_cobb_safety(42)
    assert high["safety_tier"]=="SPECIALIST_REFERRAL_ADVISORY" and not high["exercise_locked"] and high["cobb_uncertainty_deg"]==14.15
    chest=evaluate_cobb_safety(18,"CHEST_INCOMPLETE"); assert chest["forward_blocked"] and chest["notice"]

def test_yoga_twist_rejection_and_ascii_vietnamese():
    result=check_user_query_safety("Can I do deep Yoga twists?")
    assert result["blocked"] and not result["safe"] and "b\u1ec7nh vi\u1ec7n" in result["guidance_vi"]
    source=inspect.getsource(__import__("src.tab3_coach.safety_guardrails",fromlist=["x"]))
    assert "?" not in source
