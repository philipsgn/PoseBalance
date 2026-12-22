"""Unit tests for Branch 5A: ProfileStore, reconciliation, AsyncAdvisorWorker, and PDF export."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from src.advisor import (
    AsyncAdvisorWorker,
    ProfileStore,
    build_spine_profile_payload,
    generate_vietnamese_pdf,
    reconcile_tab1_tab2,
    render_template_advice,
)


def test_profile_store_guest_register_login_and_persistence(tmp_path: Path):
    db_path = tmp_path / "posebalance.db"
    store = ProfileStore(db_path)

    guest = store.create_guest_session()
    assert guest["is_guest"] is True
    assert store.resolve_session(guest["session_token"])["profile_id"] == guest["profile_id"]

    # Binary bytes must be rejected and image keys stripped cleanly.
    with pytest.raises(ValueError):
        store.save_screening_run(guest["profile_id"], "tab2_xray", {"raw": b"binary"})

    store.save_screening_run(
        guest["profile_id"],
        "tab1_gait",
        {"predicted_class": "Neutral", "mean_shd_norm": 0.048, "mean_phd_norm": 0.031, "image_bytes": "drop_me"},
    )
    store.save_screening_run(
        guest["profile_id"],
        "tab2_xray",
        {"film_scope_status": "FULL_SPINE_OK", "cobb_angles_deg": {"cobb_max": 18.7}, "convexity_direction": "Lồi Phải"},
    )
    store.save_workout_set(
        guest["profile_id"],
        {"exercise": "Arm V-W", "total_reps": 8, "peak_left_deg": 164.0, "peak_right_deg": 168.0, "asymmetry_pct": 2.38, "avg_sec_per_rep": 3.0, "fatigue_pct": 17.0},
    )

    registered = store.register_user("Student@Example.com", "secret123", guest_profile_id=guest["profile_id"],
                                     guest_token=guest["session_token"])
    assert registered["profile_id"] == guest["profile_id"]
    assert registered["is_guest"] is False

    # Reopen store from disk to verify persistence across sessions.
    reopened = ProfileStore(db_path)
    logged_in = reopened.login_user("student@example.com", "secret123")
    assert logged_in["profile_id"] == guest["profile_id"]
    bundle = reopened.get_profile_bundle(guest["profile_id"])
    assert len(bundle["screening_runs"]) == 2
    assert len(bundle["workout_sets"]) == 1
    assert bundle["profile"]["schema"] == "SpineProfilePayload"
    assert bundle["profile"]["tab2_xray"]["cobb_max_deg"] == 18.7
    assert "image_bytes" not in bundle["screening_runs"][0]["payload"]

    with pytest.raises(ValueError):
        reopened.login_user("student@example.com", "wrong-password")


def test_reconciliation_states_and_partial_film_blocking():
    assert reconcile_tab1_tab2(None, None)["agreement_state"] == "NOT_COMPARABLE"

    consistent = build_spine_profile_payload(
        "p1",
        tab1_screening={"predicted_class": "Neutral", "mean_shd_norm": 0.048},
        tab2_xray={"film_scope_status": "FULL_SPINE_OK", "cobb_angles_deg": {"cobb_max": 18.7}, "convexity_direction": "Lồi Phải"},
    )
    assert consistent["tab1_tab2_reconciliation"]["agreement_state"] == "CONSISTENT"
    assert consistent["tab2_xray"]["safety_tier"] == "NORMAL"
    assert consistent["disclaimer_vi"] == "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng."

    divergent = build_spine_profile_payload(
        "p2",
        tab1_screening={"predicted_class": "Negative", "mean_shd_norm": 0.01, "mean_phd_norm": 0.01, "mean_trunk_tilt_deg": 1.0},
        tab2_xray={"film_scope_status": "FULL_SPINE_OK", "cobb_angles_deg": {"cobb_max": 32.0}, "convexity_direction": "Lồi Trái"},
    )
    assert divergent["tab1_tab2_reconciliation"]["agreement_state"] == "DIVERGENT"
    assert divergent["tab2_xray"]["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY"
    assert divergent["tab2_xray"]["acknowledgement_required"] is True
    assert divergent["tab2_xray"]["cobb_uncertainty_deg"] == 14.15

    partial = build_spine_profile_payload(
        "p3",
        tab1_screening={"predicted_class": "Neutral"},
        tab2_xray={"film_scope_status": "PARTIAL_REGIONAL_ONLY", "forward_to_tab3": False, "cobb_angles_deg": {"cobb_max": 28.0}, "regional_tilt_deg": 14.5},
    )
    assert partial["tab2_xray"]["cobb_max_deg"] is None
    assert partial["tab2_xray"]["forward_to_tab3"] is False
    assert partial["tab2_xray"]["safety_tier"] == "UNSCREENED_NORMAL"
    assert partial["tab1_tab2_reconciliation"]["agreement_state"] == "NOT_COMPARABLE"


def test_async_advisor_worker_offline_fallback_and_safety(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    async def _run():
        worker = AsyncAdvisorWorker()
        await worker.start()
        t0 = time.perf_counter()
        out_tab2 = await worker.submit(
            "tab2_xray",
            {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 42.5, "convexity_direction": "Lồi Phải"},
        )
        out_tab3 = await worker.submit(
            "tab3_coach",
            {"exercise": "Arm V-W", "total_reps": 8, "asymmetry_pct": 2.4, "avg_sec_per_rep": 3.0, "user_question": "Có nên tập Yoga vặn xoắn không?"},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        await worker.stop()
        return out_tab2, out_tab3, elapsed_ms

    out_tab2, out_tab3, elapsed_ms = asyncio.run(_run())
    assert elapsed_ms < 50.0
    for payload in (out_tab2, out_tab3):
        assert payload["schema"] == "AdvisorPayload"
        assert payload["execution_mode"] == "asynchronous_background"
        assert payload["fallback_policy"] == "deterministic_vietnamese_template"
        assert payload["used_template_fallback"] is True
        assert "?" not in payload["advisor_summary_vi"]

    assert "40 độ" in out_tab2["advisor_summary_vi"]
    assert "Chấn thương Chỉnh hình" in out_tab2["advisor_summary_vi"]
    assert "Yoga" in out_tab3["advisor_summary_vi"]

    t1 = render_template_advice("tab1_static", {"shd_norm": 0.052, "phd_norm": 0.021, "trunk_tilt_deg": 4.2})
    assert "SHD_norm=0.052" in t1["advisor_summary_vi"]
    assert "cm" not in t1["advisor_summary_vi"].lower() and "mm" not in t1["advisor_summary_vi"].lower()


@pytest.mark.parametrize("fields,expected", [
    ({}, None),
    ({"film_scope_status": "PARTIAL_REGIONAL_ONLY"}, None),
    ({"film_scope_status": "CHEST_INCOMPLETE"}, None),
    ({"film_scope_status": "QUALITY_REJECTED"}, None),
    ({"film_scope_status": "FULL_SPINE_OK"}, 42.0),
    ({"film_scope_status": "FULL_SPINE_OK", "forward_to_tab3": True}, 42.0),
    *[({"film_scope_status": "FULL_SPINE_OK", "forward_to_tab3": flag}, None)
      for flag in (False, "false", "true", 1, None)],
])
def test_xray_scope_consistent_in_profile_advisor_pdf(fields, expected, tmp_path, monkeypatch):
    from fpdf import FPDF

    raw = dict(fields, cobb_max_deg=42.0, convexity_direction="fixture-direction")
    profile = build_spine_profile_payload("fixture", tab2_xray=raw)
    assert profile["tab2_xray"]["cobb_max_deg"] == expected
    for data in (raw, profile["tab2_xray"]):
        assert render_template_advice("tab2_xray", data)["cobb_max_deg"] == expected

    # Check the text actually sent to fpdf2, even for unnormalized input.
    lines = []
    original = FPDF.multi_cell

    def capture(self, w, h, text, **kwargs):
        lines.append(text)
        return original(self, w, h, text, **kwargs)

    monkeypatch.setattr(FPDF, "multi_cell", capture)
    generate_vietnamese_pdf({**profile, "tab2_xray": raw}, output_path=tmp_path / "scope.pdf")
    line = next(line for line in lines if "Cobb " in line and " | " in line)
    assert ("42.0" in line) == (expected is not None)
    assert ("fixture-direction" in line) == (expected is not None)


def test_generate_vietnamese_pdf_output(tmp_path: Path):
    profile = build_spine_profile_payload(
        "prof_pdf_01",
        tab1_screening={"predicted_class": "Neutral", "mean_shd_norm": 0.048, "mean_phd_norm": 0.031, "mean_trunk_tilt_deg": 2.9},
        tab2_xray={"film_scope_status": "FULL_SPINE_OK", "cobb_angles_deg": {"cobb_max": 18.7}, "convexity_direction": "Lồi Phải"},
    )
    advisor = render_template_advice("tab2_xray", {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 18.7, "convexity_direction": "Lồi Phải"})
    out_pdf = generate_vietnamese_pdf(
        profile,
        advisor_payload=advisor,
        workout_sets=[{"exercise": "Arm V-W", "total_reps": 8, "peak_left_deg": 164.0, "peak_right_deg": 168.0, "asymmetry_pct": 2.38, "avg_sec_per_rep": 3.0, "fatigue_pct": 17.0}],
        output_path=tmp_path / "report.pdf",
    )
    assert out_pdf.is_file()
    raw = out_pdf.read_bytes()
    assert raw.startswith(b"%PDF-") and len(raw) > 1500
