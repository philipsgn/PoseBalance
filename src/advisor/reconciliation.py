"""SpineProfile assembly and Tab 1 <-> Tab 2 software-level reconciliation."""
from __future__ import annotations

import math
from typing import Any

from src.tab3_coach.safety_guardrails import evaluate_cobb_safety

FIXED_DISCLAIMER_VI = "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng."


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _extract_tab1_summary(tab1: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(tab1, dict) or not tab1:
        return None
    sel = tab1.get("selective_prediction") if isinstance(tab1.get("selective_prediction"), dict) else {}
    raw_status = str(tab1.get("gait_status") or "").strip().upper()
    abstained = (sel.get("accepted") is False) or (raw_status == "ABSTAINED")
    gait_class = None if abstained else (tab1.get("predicted_class") or tab1.get("gait_class"))
    shd = _finite_float(tab1.get("shd_norm") if "shd_norm" in tab1 else tab1.get("mean_shd_norm"))
    phd = _finite_float(tab1.get("phd_norm") if "phd_norm" in tab1 else tab1.get("mean_phd_norm"))
    tilt = _finite_float(tab1.get("trunk_tilt_deg") if "trunk_tilt_deg" in tab1 else tab1.get("mean_trunk_tilt_deg"))
    if gait_class is None and shd is None and phd is None and tilt is None and not abstained and raw_status != "SKIPPED_SPACE":
        return None
    result = {
        "gait_class": str(gait_class) if gait_class is not None else None,
        "shd_norm": round(shd, 4) if shd is not None else None,
        "phd_norm": round(phd, 4) if phd is not None else None,
        "trunk_tilt_deg": round(tilt, 2) if tilt is not None else None,
    }
    if abstained:
        result["gait_status"] = "ABSTAINED"
        result["selective_prediction"] = {"accepted": False, **{k: sel[k] for k in ("reason",) if k in sel}}
    else:
        if "gait_status" in tab1:
            result["gait_status"] = tab1["gait_status"]
        for key in ("screening_signal", "screening_signal_vi"):
            if key in tab1 and tab1[key] is not None:
                result[key] = str(tab1[key])
        for key in ("positive_probability", "positive_vs_rest_threshold"):
            val = _finite_float(tab1.get(key))
            if val is not None:
                result[key] = round(val, 6)
    for name in ("shd_rear_norm", "phd_rear_norm", "trunk_tilt_rear_deg", "cva_deg", "side_forward_bend_deg"):
        if name in tab1:
            result[name] = _finite_float(tab1[name])
    return result


def extract_cobb_uncertainty(payload: dict[str, Any] | None) -> float | None:
    """Extract scalar Cobb uncertainty (deg) from nested Tab 2 report or scalar field."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("cobb_uncertainty_deg")
    if isinstance(raw, dict):
        for key in ("tta_cobb_1_96_std_deg", "tta_cobb_std_deg", "main_cobb_1_96_std_deg", "cobb_mc_std_deg"):
            val = _finite_float(raw.get(key))
            if val is not None:
                return round(abs(val), 2)
        return None
    val = _finite_float(raw)
    return round(abs(val), 2) if val is not None else None


def extract_tab2_summary(tab2: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize raw results and stored summaries using the same scope gate."""
    if not isinstance(tab2, dict) or not tab2:
        return None
    scope = str(tab2.get("film_scope_status") or "UNKNOWN")
    # Legacy full-spine records omit this flag. Reject malformed explicit flags.
    forward_allowed = scope == "FULL_SPINE_OK" and tab2.get("forward_to_tab3", True) is True
    cobb_dict = tab2.get("cobb_angles_deg") if isinstance(tab2.get("cobb_angles_deg"), dict) else {}
    raw_cobb = _finite_float(tab2.get("cobb_max_deg") if "cobb_max_deg" in tab2 else cobb_dict.get("cobb_max"))
    gated_cobb = round(raw_cobb, 2) if (forward_allowed and raw_cobb is not None) else None
    convexity = tab2.get("convexity_direction") if gated_cobb is not None else None
    unc = extract_cobb_uncertainty(tab2)
    safety = evaluate_cobb_safety(cobb_deg=gated_cobb, film_scope_status=scope, cobb_uncertainty_deg=unc)
    return {
        "film_scope_status": scope,
        "forward_to_tab3": bool(forward_allowed and gated_cobb is not None),
        "cobb_max_deg": gated_cobb,
        "cobb_uncertainty_deg": safety["cobb_uncertainty_deg"],
        "acknowledgement_required": bool(safety["acknowledgement_required"]),
        "convexity_direction": str(convexity) if convexity is not None else None,
        "regional_tilt_deg": _finite_float(tab2.get("regional_tilt_deg")),
        "safety_tier": str(safety["safety_tier"]),
    }


def _tab1_tier(t1: dict[str, Any]) -> int:
    """Return ordinal screening tier (0=low, 1=mild, 2=elevated)."""
    gait = str(t1.get("gait_class") or "").strip().lower()
    shd = _finite_float(t1.get("shd_norm")) or 0.0
    phd = _finite_float(t1.get("phd_norm")) or 0.0
    tilt = abs(_finite_float(t1.get("trunk_tilt_deg")) or 0.0)
    if gait == "positive" or max(shd, phd) >= 0.08 or tilt >= 7.0:
        return 2
    if gait == "neutral" or max(shd, phd) >= 0.035 or tilt >= 3.0:
        return 1
    return 0


def _tab2_tier(cobb: float) -> int:
    if cobb >= 20.0:
        return 2
    if cobb >= 10.0:
        return 1
    return 0


def reconcile_tab1_tab2(tab1_screening: dict[str, Any] | None, tab2_xray: dict[str, Any] | None) -> dict[str, Any]:
    """Compare Tab 1 external screening vs Tab 2 full-spine Cobb estimate at software level."""
    t1 = _extract_tab1_summary(tab1_screening)
    t2 = extract_tab2_summary(tab2_xray)
    if t1 is None or t2 is None:
        return {
            "comparable": False,
            "agreement_state": "NOT_COMPARABLE",
            "software_note_vi": "Cần có đủ kết quả Tab 1 (tư thế/dáng đi) và Tab 2 (phim X-quang toàn trục FULL_SPINE_OK) để đối chiếu giao diện; thẻ này không khẳng định giá trị lâm sàng.",
        }
    cobb = _finite_float(t2.get("cobb_max_deg"))
    if t2.get("film_scope_status") != "FULL_SPINE_OK" or cobb is None:
        return {
            "comparable": False,
            "agreement_state": "NOT_COMPARABLE",
            "software_note_vi": "Phim Tab 2 hiện chưa đủ phạm vi toàn trục (FULL_SPINE_OK) hoặc thiếu góc Cobb hợp lệ nên không thể đối chiếu với Tab 1.",
        }

    tier1 = _tab1_tier(t1)
    tier2 = _tab2_tier(cobb)
    if abs(tier1 - tier2) <= 1 and not (tier1 == 0 and tier2 == 2) and not (tier1 == 2 and tier2 == 0):
        return {
            "comparable": True,
            "agreement_state": "CONSISTENT",
            "software_note_vi": "Hai kết quả cùng ở mức theo dõi tương đồng; thẻ đối chiếu chỉ kiểm tra đồng nhất giao diện và không khẳng định giá trị lâm sàng.",
        }
    return {
        "comparable": True,
        "agreement_state": "DIVERGENT",
        "software_note_vi": "Chỉ số hình chiếu tư thế ngoài cơ thể (Tab 1) và góc Cobb ước lượng trên X-quang (Tab 2) khác biệt miền đo do bù trừ cơ hoặc góc chụp; hãy mang phim gốc tới bác sĩ chuyên khoa Chấn thương Chỉnh hình để đánh giá trực tiếp.",
    }


def build_spine_profile_payload(
    profile_id: str,
    tab1_screening: dict[str, Any] | None = None,
    tab2_xray: dict[str, Any] | None = None,
    pdf_report_path: str = "",
) -> dict[str, Any]:
    """Assemble exact SpineProfilePayload matching TECH_ARCHITECTURE.md contract."""
    t1 = _extract_tab1_summary(tab1_screening)
    t2 = extract_tab2_summary(tab2_xray)
    reconciled = reconcile_tab1_tab2(t1, tab2_xray)
    return {
        "schema": "SpineProfilePayload",
        "profile_id": str(profile_id),
        "tab1_screening": t1,
        "tab2_xray": t2,
        "tab1_tab2_reconciliation": reconciled,
        "pdf_report_path": str(pdf_report_path or ""),
        "disclaimer_vi": FIXED_DISCLAIMER_VI,
    }
