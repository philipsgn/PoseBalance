"""Deterministic non-clinical safety guardrails for exercise coaching."""
from __future__ import annotations
import re

def evaluate_cobb_safety(cobb_deg=None, film_scope_status="FULL_SPINE_OK"):
    if cobb_deg is None:
        tier, locked, warning = "UNSCREENED_NORMAL", False, None
    elif float(cobb_deg) >= 40.0:
        tier, locked, warning = "LOCKED", True, None
    elif float(cobb_deg) >= 25.0:
        tier, locked = "WARNING_BANNER", False
        warning = "Cobb estimate is 25–40 degrees. Pause for specialist advice before continuing."
    else:
        tier, locked, warning = "NORMAL", False, None
    incomplete = film_scope_status == "CHEST_INCOMPLETE"
    return {"safety_tier": tier, "exercise_locked": locked, "warning_banner": warning,
            "forward_blocked": incomplete,
            "notice": "Chest film may not show the full spine; coaching is blocked until full-spine screening." if incomplete else None,
            "cobb_warning_threshold_deg": 25.0, "cobb_lock_threshold_deg": 40.0}

_TWIST = re.compile(r"yoga|twist|xoay|vặn|nắn|manipulat|chiropract|asymmetr|một bên", re.I)
def check_user_query_safety(text):
    text = str(text or "")
    unsafe = bool(_TWIST.search(text))
    guidance = ("Tr\u00e1nh c\u00e1c \u0111\u1ed9ng t\u00e1c Yoga v\u1eb7n xo\u1eafn c\u1ed9t s\u1ed1ng s\u00e2u v\u00e0 t\u1ef1 \u00fd n\u1eafn ch\u1ec9nh c\u1ed9t s\u1ed1ng. "
                "H\u00e3y h\u1ecfi b\u00e1c s\u0129 chuy\u00ean khoa Ch\u1ea5n th\u01b0\u01a1ng Ch\u1ec9nh h\u00ecnh ho\u1eb7c b\u1ec7nh vi\u1ec7n Ph\u1ee5c h\u1ed3i ch\u1ee9c n\u0103ng." if unsafe else
                "H\u00e3y t\u1eadp trong gi\u1edbi h\u1ea1n tho\u1ea3i m\u00e1i; d\u1eebng l\u1ea1i n\u1ebfu \u0111au v\u00e0 h\u1ecfi chuy\u00ean gia y t\u1ebf khi c\u1ea7n.")
    return {"safe": not unsafe, "blocked": unsafe, "guidance_vi": guidance,
            "matched_safety_topic": "twist_or_manual_manipulation" if unsafe else None}
