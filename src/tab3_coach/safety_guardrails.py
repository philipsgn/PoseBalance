"""Deterministic non-clinical safety guardrails for exercise coaching."""
from __future__ import annotations

import math
import re

HOLDOUT_COBB_P90_AE_DEG = 14.15
DEFAULT_COBB_UNCERTAINTY_DEG = HOLDOUT_COBB_P90_AE_DEG
AAFP_REFERRAL_MILESTONE_DEG = 20.0
SPECIALIST_REVIEW_NOTE_DEG = 40.0


def _clean_uncertainty(val: float | None) -> float:
    if val is None or isinstance(val, bool):
        return DEFAULT_COBB_UNCERTAINTY_DEG
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return DEFAULT_COBB_UNCERTAINTY_DEG
    return round(abs(parsed), 2) if math.isfinite(parsed) else DEFAULT_COBB_UNCERTAINTY_DEG


def evaluate_cobb_safety(
    cobb_deg: float | None = None,
    film_scope_status: str = "FULL_SPINE_OK",
    cobb_uncertainty_deg: float | None = None,
) -> dict[str, object]:
    """Build neutral specialist-referral advisory policy (never hard-locks on AI Cobb).

    Holdout AI Main Cobb MAE is ~6.94 deg (p90 |AE| 14.15 deg on 97 scans; ~31% off-by-1
    tier and 2/97 off-by-2+ tiers), so AI Cobb estimates must never automatically hard-lock
    exercises, show red/yellow alarms, or display +/- MAE as a confidence interval.
    Instead, estimates >= 20 deg require explicit user acknowledgement of a neutral referral
    advisory reporting holdout p90 |AE| and tier-shift risk. CHEST_INCOMPLETE still blocks
    unscreened forwarding until a full-spine film is evaluated.
    """
    cobb_raw: float | None = None
    cobb_val: float | None = None
    if cobb_deg is not None and not isinstance(cobb_deg, bool):
        parsed = float(cobb_deg)
        if math.isfinite(parsed):
            cobb_raw = parsed
            cobb_val = round(parsed, 2)

    incomplete = film_scope_status == "CHEST_INCOMPLETE"
    unc_val = _clean_uncertainty(cobb_uncertainty_deg) if cobb_raw is not None else None

    if cobb_raw is None:
        tier = "UNSCREENED_NORMAL"
        ack_req = False
        advisory_text = (
            "Chưa có phim X-quang toàn trục. Có thể tập các bài đối xứng REHAB24-6 trong tầm thoải mái; "
            "tránh tự ý tập Yoga vặn xoắn sâu khi chưa có đánh giá chuyên khoa."
        )
    elif cobb_raw >= AAFP_REFERRAL_MILESTONE_DEG:
        tier = "SPECIALIST_REFERRAL_ADVISORY"
        ack_req = True
        assert unc_val is not None
        high_note = (
            f" (tham khảo mốc ≥ {int(SPECIALIST_REVIEW_NOTE_DEG)}° cần khám Chuyên khoa Chấn thương Chỉnh hình sớm)"
            if cobb_raw >= SPECIALIST_REVIEW_NOTE_DEG
            else ""
        )
        advisory_text = (
            f"Ước lượng góc Cobb: {cobb_raw:.1f}° (phân vị lỗi p90 |AE| trên 97 ảnh holdout: {HOLDOUT_COBB_P90_AE_DEG:.2f}°; "
            f"có thể lệch một bậc AAFP, lệch >= 2 bậc 2/97 ca) — chạm mốc tham khảo chuyển khám AAFP ≥ 20°{high_note}. "
            "Hệ thống không tự khóa bài tập; hãy mang phim gốc đi khám chuyên khoa "
            "và xác nhận đã đọc khuyến nghị này trước khi tập."
        )
    else:
        tier = "NORMAL"
        ack_req = False
        assert unc_val is not None
        advisory_text = (
            f"Ước lượng góc Cobb: {cobb_raw:.1f}° (< mốc tham khảo chuyển khám AAFP 20°; "
            f"phân vị lỗi p90 |AE| holdout: {HOLDOUT_COBB_P90_AE_DEG:.2f}°, có thể lệch một bậc, lệch >= 2 bậc 2/97 ca). "
            "Tập các bài đối xứng REHAB24-6 trong giới hạn thoải mái và dừng ngay nếu đau."
        )

    return {
        "safety_tier": tier,
        "exercise_locked": False,
        "warning_banner": None,
        "forward_blocked": incomplete,
        "notice": (
            "Chest film may not show the full spine; coaching is blocked until full-spine screening."
            if incomplete
            else None
        ),
        "advisory_tone": "neutral",
        "advisory_text": advisory_text,
        "acknowledgement_required": ack_req,
        "cobb_estimate_deg": cobb_val,
        "cobb_uncertainty_deg": unc_val,
        "referral_milestone_deg": AAFP_REFERRAL_MILESTONE_DEG,
        "cobb_warning_threshold_deg": AAFP_REFERRAL_MILESTONE_DEG,
        "cobb_lock_threshold_deg": None,
    }

_TWIST = re.compile(r"yoga|twist|xoay|vặn|nắn|manipulat|chiropract|asymmetr|một bên", re.I)
def check_user_query_safety(text):
    text = str(text or "")
    unsafe = bool(_TWIST.search(text))
    guidance = ("Tr\u00e1nh c\u00e1c \u0111\u1ed9ng t\u00e1c Yoga v\u1eb7n xo\u1eafn c\u1ed9t s\u1ed1ng s\u00e2u v\u00e0 t\u1ef1 \u00fd n\u1eafn ch\u1ec9nh c\u1ed9t s\u1ed1ng. "
                "H\u00e3y h\u1ecfi b\u00e1c s\u0129 chuy\u00ean khoa Ch\u1ea5n th\u01b0\u01a1ng Ch\u1ec9nh h\u00ecnh ho\u1eb7c b\u1ec7nh vi\u1ec7n Ph\u1ee5c h\u1ed3i ch\u1ee9c n\u0103ng." if unsafe else
                "H\u00e3y t\u1eadp trong gi\u1edbi h\u1ea1n tho\u1ea3i m\u00e1i; d\u1eebng l\u1ea1i n\u1ebfu \u0111au v\u00e0 h\u1ecfi chuy\u00ean gia y t\u1ebf khi c\u1ea7n.")
    return {"safe": not unsafe, "blocked": unsafe, "guidance_vi": guidance,
            "matched_safety_topic": "twist_or_manual_manipulation" if unsafe else None}
