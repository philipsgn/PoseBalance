"""Deterministic Vietnamese PDF report generator using fpdf2."""
from __future__ import annotations

from src.advisor.reconciliation import extract_tab2_summary
from src.tab3_coach.safety_guardrails import HOLDOUT_COBB_P90_AE_DEG
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fpdf import FPDF

_FONT_CANDIDATES = (
    (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
    (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf")),
    (Path(r"C:\Windows\Fonts\tahoma.ttf"), Path(r"C:\Windows\Fonts\tahomabd.ttf")),
    (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    (Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"), Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf")),
)


def _setup_unicode_font(pdf: FPDF) -> tuple[str, bool]:
    for regular, bold in _FONT_CANDIDATES:
        if regular.is_file():
            pdf.add_font("PoseUnicode", "", str(regular))
            bold_path = bold if bold.is_file() else regular
            pdf.add_font("PoseUnicode", "B", str(bold_path))
            return "PoseUnicode", True
    return "Helvetica", False


def _clean_text(text: Any, unicode_ready: bool) -> str:
    txt = str(text or "")
    if unicode_ready:
        return txt
    return txt.encode("latin-1", "replace").decode("latin-1")


def generate_vietnamese_pdf(
    profile_payload: dict[str, Any],
    advisor_payload: dict[str, Any] | None = None,
    workout_sets: list[dict[str, Any]] | None = None,
    output_path: Path | str = "exports/spine_profile_report.pdf",
) -> Path:
    """Export SpineProfile, Tab 1-3 metrics, reconciliation, and advisor guidance to PDF."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    font_family, unicode_ready = _setup_unicode_font(pdf)

    def heading(title: str) -> None:
        pdf.ln(3)
        pdf.set_font(font_family, "B", 12)
        pdf.cell(0, 8, _clean_text(title, unicode_ready), new_x="LMARGIN", new_y="NEXT")

    def body(line: str) -> None:
        pdf.set_font(font_family, "", 10)
        pdf.multi_cell(0, 6, _clean_text(line, unicode_ready), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, "B", 15)
    pdf.cell(0, 10, _clean_text("PoseBalance — Báo cáo Sàng lọc Cột sống & Vận động", unicode_ready), new_x="LMARGIN", new_y="NEXT")

    disclaimer = profile_payload.get("disclaimer_vi") or "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng."
    pdf.set_font(font_family, "B", 10)
    pdf.multi_cell(0, 6, _clean_text(f"LƯU Ý BẮT BUỘC: {disclaimer}", unicode_ready), new_x="LMARGIN", new_y="NEXT")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body(f"Mã hồ sơ (SpineProfile): {profile_payload.get('profile_id', 'unknown')} | Xuất lúc: {stamp}")

    heading("1. Tab 1 — Sàng lọc Tư thế & Dáng đi (Đơn vị chuẩn hóa / độ)")
    t1 = profile_payload.get("tab1_screening")
    if isinstance(t1, dict) and t1:
        if t1.get("gait_status") == "SKIPPED_SPACE":
            gait_label = "Chưa thực hiện (không gian hẹp)"
        elif t1.get("gait_status") == "ABSTAINED" or (
            isinstance(t1.get("selective_prediction"), dict)
            and t1["selective_prediction"].get("accepted") is False
        ):
            gait_label = "Chưa đủ độ tin cậy (cần quay lại đoạn đi bộ)"
        elif t1.get("screening_signal_vi"):
            gait_label = str(t1["screening_signal_vi"])
        elif t1.get("screening_signal") == "SIGNAL_CHECK":
            gait_label = "Tín hiệu cần kiểm tra"
        elif t1.get("screening_signal") == "NO_SIGNAL":
            gait_label = "Chưa ghi nhận tín hiệu bất thường rõ"
        elif str(t1.get("gait_class") or "").strip().lower() == "positive":
            gait_label = "Tín hiệu cần kiểm tra"
        elif t1.get("gait_class"):
            gait_label = "Chưa ghi nhận tín hiệu bất thường rõ"
        else:
            gait_label = "Chưa đo"
        body(
            f"- Tín hiệu dáng đi (Positive-vs-Rest): {gait_label} | "
            f"SHD_norm: {t1.get('shd_norm') if t1.get('shd_norm') is not None else 'Chưa đo'} | "
            f"PHD_norm: {t1.get('phd_norm') if t1.get('phd_norm') is not None else 'Chưa đo'} | "
            f"Trunk Tilt: {t1.get('trunk_tilt_deg') if t1.get('trunk_tilt_deg') is not None else 'Chưa đo'} độ"
        )
        body(
            "- Giới hạn sàng lọc (không hiển thị xác suất phần trăm): mô hình A2 (T=1,0, ngưỡng VAL refit 0,7741) "
            "có độ nhạy ~0,52 (bỏ sót khoảng một nửa ca dương) và đặc hiệu 0,9242 trên TEST; "
            "PPV giả định theo prevalence: 2% -> 0,123, 3% -> 0,176, 5% -> 0,266, 10% -> 0,434 "
            "(nguồn prevalence thật và đặc hiệu dân số: UNVERIFIED)."
        )
        if t1.get("shd_rear_norm") is not None:
            body(f"- Quay lưng: SHD_norm {t1['shd_rear_norm']} | PHD_norm {t1['phd_rear_norm']} | "
                 f"Nghiêng thân {t1['trunk_tilt_rear_deg']} độ")
        if t1.get("cva_deg") is not None and t1.get("side_forward_bend_deg") is not None:
            body(f"- Nhìn nghiêng: CVA {t1['cva_deg']} độ | Góc vai–hông–gối {t1['side_forward_bend_deg']} độ")
    else:
        body("- Chưa có dữ liệu Tab 1 trong hồ sơ này.")

    heading("2. Tab 2 — Phân tích X-quang Cột sống (HRNet-W18 FP32 + Cobb/CSVL)")
    t2 = extract_tab2_summary(profile_payload.get("tab2_xray"))
    if isinstance(t2, dict) and t2:
        cobb = t2.get("cobb_max_deg")
        cobb_txt = (
            f"{cobb} độ (p90 |AE| holdout: {HOLDOUT_COBB_P90_AE_DEG:.2f} độ; có thể lệch một bậc, lệch >= 2 bậc 2/97 ca)"
            if cobb is not None
            else "Chưa có số đo toàn trục hợp lệ"
        )
        body(
            f"- Trạng thái phạm vi phim: {t2.get('film_scope_status')} | "
            f"Cobb tối đa ước lượng: {cobb_txt} | "
            f"Hướng lồi giải phẫu: {t2.get('convexity_direction') or 'N/A'} | "
            f"Khuyến nghị Tab 3: {t2.get('safety_tier')}"
        )
        body("- Lưu ý kỹ thuật: Ảnh chụp lại qua màn hình là mô phỏng kỹ thuật, chưa thay thế thẩm định lâm sàng.")
    else:
        body("- Chưa có dữ liệu Tab 2 trong hồ sơ này.")

    heading("3. Đối chiếu Giao diện Tab 1 <-> Tab 2")
    rec = profile_payload.get("tab1_tab2_reconciliation") or {}
    body(f"- Trạng thái đối chiếu: {rec.get('agreement_state', 'NOT_COMPARABLE')}")
    if rec.get("software_note_vi"):
        body(f"- Ghi chú phần mềm: {rec['software_note_vi']}")

    heading("4. Tab 3 — Nhật ký Hiệp tập Phục hồi (REHAB24-6)")
    sets = workout_sets or []
    if sets:
        for idx, item in enumerate(sets[-5:], start=1):
            summary = item.get("summary") if isinstance(item.get("summary"), dict) else item
            body(
                f"#{idx} {summary.get('exercise', item.get('exercise', 'Bài tập'))}: "
                f"{summary.get('total_reps', 0)} nhịp | Đỉnh Trái/Phải: "
                f"{summary.get('peak_left_deg', 0)}/{summary.get('peak_right_deg', 0)} độ | "
                f"Asymmetry: {summary.get('asymmetry_pct', 0)}% | "
                f"Tempo: {summary.get('avg_sec_per_rep', 0)} giây/nhịp | "
                f"Fatigue: {summary.get('fatigue_pct', 0)}%"
            )
    else:
        body("- Chưa có hiệp tập Tab 3 nào được lưu.")

    heading("5. Khuyến nghị từ AI Advisor (Không chẩn đoán)")
    if isinstance(advisor_payload, dict) and advisor_payload.get("advisor_summary_vi"):
        body(str(advisor_payload["advisor_summary_vi"]))
    else:
        body("Tránh các động tác Yoga vặn xoắn sâu hoặc nắn chỉnh truyền miệng; tham khảo bác sĩ chuyên khoa Chấn thương Chỉnh hình.")

    pdf.output(str(dest))
    return dest
