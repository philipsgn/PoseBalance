"""Asynchronous Vietnamese AI Advisor with deterministic template fallback."""
from __future__ import annotations

import asyncio
import json
import math
import os
import urllib.request
from typing import Any

from src.advisor.reconciliation import extract_cobb_uncertainty, extract_tab2_summary
from src.tab3_coach.safety_guardrails import HOLDOUT_COBB_P90_AE_DEG
from src.tab3_coach.safety_guardrails import check_user_query_safety, evaluate_cobb_safety

DISCLAIMER_VI = "Công cụ sàng lọc và hỗ trợ vận động, không thay thế bác sĩ."
SPECIALIST_REFERRAL_VI = (
    "Hãy mang phim gốc hoặc kết quả tới bác sĩ chuyên khoa Chấn thương Chỉnh hình hoặc bệnh viện Phục hồi chức năng để xác nhận trực tiếp."
)


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def render_template_advice(source_tab: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate deterministic Vietnamese advice strictly grounded in verified JSON metrics."""
    data = payload if isinstance(payload, dict) else {}
    tab = str(source_tab or "tab1_gait").strip().lower()
    if tab == "tab2_xray":
        data = extract_tab2_summary(data) or {}
    cobb_dict = data.get("cobb_angles_deg") if isinstance(data.get("cobb_angles_deg"), dict) else {}
    raw_cobb = _num(data.get("cobb_max_deg") if "cobb_max_deg" in data else cobb_dict.get("cobb_max"))
    scope = str(data.get("film_scope_status") or ("FULL_SPINE_OK" if raw_cobb is not None else "UNKNOWN"))
    forward_allowed = (scope == "FULL_SPINE_OK") and (data.get("forward_to_tab3", True) is not False)
    cobb = round(raw_cobb, 2) if (raw_cobb is not None and forward_allowed) else None
    convexity = data.get("convexity_direction") if (forward_allowed and data.get("convexity_direction")) else None

    unc = extract_cobb_uncertainty(data)
    safety = evaluate_cobb_safety(cobb_deg=cobb, film_scope_status=scope, cobb_uncertainty_deg=unc)
    query_text = data.get("user_question") or data.get("query") or ""
    query_safety = check_user_query_safety(query_text) if query_text else {"blocked": False, "guidance_vi": ""}

    parts: list[str] = []
    if tab.startswith("tab1"):
        signal_vi = data.get("screening_signal_vi")
        signal_code = data.get("screening_signal")
        pos_prob = _num(data.get("positive_probability"))
        probs = data.get("probabilities") if isinstance(data.get("probabilities"), dict) else {}
        if pos_prob is None and probs:
            pos_prob = _num(probs.get("Positive"))
        gait_cls = data.get("predicted_class") or data.get("gait_class")
        shd = _num(data.get("shd_norm") if "shd_norm" in data else data.get("mean_shd_norm"))
        phd = _num(data.get("phd_norm") if "phd_norm" in data else data.get("mean_phd_norm"))
        tilt = _num(data.get("trunk_tilt_deg") if "trunk_tilt_deg" in data else data.get("mean_trunk_tilt_deg"))
        metrics_txt = []
        if signal_vi:
            metrics_txt.append(f"tín hiệu dáng đi Positive-vs-Rest: {signal_vi}")
        elif signal_code == "SIGNAL_CHECK" or (pos_prob is not None and pos_prob >= 0.365628):
            metrics_txt.append("tín hiệu dáng đi Positive-vs-Rest: Tín hiệu cần kiểm tra")
        elif signal_code == "NO_SIGNAL" or pos_prob is not None:
            metrics_txt.append("tín hiệu dáng đi Positive-vs-Rest: Chưa ghi nhận tín hiệu bất thường rõ")
        elif gait_cls is not None:
            mapped_gait = (
                "Tín hiệu cần kiểm tra"
                if str(gait_cls).strip().lower() == "positive"
                else "Chưa ghi nhận tín hiệu bất thường rõ"
            )
            metrics_txt.append(f"tín hiệu dáng đi: {mapped_gait}")
        if shd is not None:
            metrics_txt.append(f"SHD_norm={shd:.3f}")
        if phd is not None:
            metrics_txt.append(f"PHD_norm={phd:.3f}")
        if tilt is not None:
            metrics_txt.append(f"Trunk Tilt={tilt:.1f} độ")
        joined = ", ".join(metrics_txt) if metrics_txt else "chỉ số tư thế chuẩn hóa"
        parts.append(f"Kết quả Tab 1 ghi nhận {joined}. Đây chỉ là chỉ báo sàng lọc không xâm lấn, không thay thế chẩn đoán y khoa.")
        parts.append(SPECIALIST_REFERRAL_VI)
    elif tab == "tab2_xray":
        if scope in {"CHEST_INCOMPLETE", "QUALITY_REJECTED"}:
            parts.append("Phim hiện tại chưa đủ phạm vi cột sống toàn trục hoặc chất lượng đạt ngưỡng; hãy chụp lại phim X-quang toàn trục cột sống.")
        elif scope == "PARTIAL_REGIONAL_ONLY":
            rtilt = _num(data.get("regional_tilt_deg"))
            tilt_str = f" (độ nghiêng tham khảo cục bộ {rtilt:.1f} độ)" if rtilt is not None else ""
            parts.append(f"Phim chụp tách vùng{tilt_str} chỉ mang tính tham khảo cục bộ. Không chuyển góc nghiêng vùng thành góc Cobb ở Tab 3.")
        elif cobb is not None:
            conv_str = f" ({convexity})" if convexity else ""
            err_note = (
                f" (p90 |AE| holdout: {HOLDOUT_COBB_P90_AE_DEG:.2f} độ; có thể lệch một bậc AAFP, lệch >= 2 bậc 2/97 ca)"
                if safety.get("cobb_uncertainty_deg") is not None
                else ""
            )
            parts.append(
                f"Góc Cobb ước lượng kỹ thuật là {cobb:.1f} độ{conv_str}{err_note}. "
                "Ảnh chụp lại qua màn hình chỉ là mô phỏng kỹ thuật, chưa thay thế thẩm định lâm sàng."
            )
        else:
            parts.append("Chưa có số đo góc Cobb toàn trục hợp lệ.")
        if safety["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY" and cobb is not None:
            early_note = " (cần khám chuyên khoa sớm khi ước lượng từ 40 độ trở lên)" if cobb >= 40.0 else ""
            parts.append(
                f"Khuyến nghị chuyển khám theo mốc tham khảo AAFP (≥ 20°): ước lượng {cobb:.1f}° "
                f"(p90 |AE| holdout: {HOLDOUT_COBB_P90_AE_DEG:.2f}°; có thể lệch một bậc, lệch >= 2 bậc 2/97 ca){early_note}. "
                "Vui lòng đối chiếu phim gốc với bác sĩ chuyên khoa trước khi tự tập."
            )
        parts.append(SPECIALIST_REFERRAL_VI)
    else:
        ex = str(data.get("exercise") or "bài tập phục hồi")
        reps = int(data.get("total_reps") or data.get("valid_rep_count") or 0)
        asym = _num(data.get("asymmetry_pct"))
        tempo = _num(data.get("avg_sec_per_rep"))
        fatigue = _num(data.get("fatigue_pct"))
        parts.append(f"Tổng kết hiệp tập {ex}: hoàn thành {reps} nhịp.")
        if asym is not None or tempo is not None:
            sub = []
            if asym is not None:
                sub.append(f"độ lệch hai bên {asym:.1f}%")
            if tempo is not None:
                sub.append(f"tốc độ {tempo:.1f} giây/nhịp")
            if fatigue is not None:
                sub.append(f"suy giảm biên độ {fatigue:.1f}%")
            parts.append("Chỉ số kỹ thuật: " + ", ".join(sub) + ".")
        errors = data.get("common_form_errors") or []
        if errors:
            parts.append("Lỗi tư thế cần chỉnh ở hiệp sau: " + ", ".join(str(e) for e in errors[:3]) + ".")
        if safety["safety_tier"] == "SPECIALIST_REFERRAL_ADVISORY" and cobb is not None:
            parts.append(
                f"Khuyến nghị theo mốc AAFP (ước lượng {cobb:.1f}°, p90 |AE| holdout: {HOLDOUT_COBB_P90_AE_DEG:.2f}°; có thể lệch một bậc, lệch >= 2 bậc 2/97 ca): "
                "chỉ tập các bài đối xứng nhẹ sau khi xác nhận đã đọc khuyến nghị khám chuyên khoa, tránh vặn xoắn sâu."
            )
        else:
            parts.append("Lưu ý an toàn: tránh tự ý tập các động tác Yoga vặn xoắn sâu hoặc ép lệch một bên khi chưa có chỉ định chuyên khoa.")
        parts.append(SPECIALIST_REFERRAL_VI)

    if query_safety.get("blocked"):
        parts.append(str(query_safety["guidance_vi"]))

    return {
        "schema": "AdvisorPayload",
        "execution_mode": "asynchronous_background",
        "fallback_policy": "deterministic_vietnamese_template",
        "source_tab": tab,
        "cobb_max_deg": cobb,
        "convexity_direction": str(convexity) if convexity is not None else None,
        "used_template_fallback": True,
        "advisor_summary_vi": " ".join(parts).strip(),
        "disclaimer_vi": DISCLAIMER_VI,
    }


def _call_gemini_sync(api_key: str, model: str, prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 260},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=4.5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    if not text:
        raise ValueError("Empty Gemini advisor output")
    return text


class AsyncAdvisorWorker:
    """Non-blocking asyncio.Queue advisor worker with deterministic Vietnamese fallback."""

    def __init__(self, *, timeout_s: float = 5.0, max_queue: int = 32, gemini_model: str = "gemini-2.0-flash") -> None:
        self.timeout_s = float(timeout_s)
        self.max_queue = int(max_queue)
        self.gemini_model = str(gemini_model)
        self._queue: asyncio.Queue[tuple[str, dict[str, Any], asyncio.Future[dict[str, Any]]] | None] | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._queue = asyncio.Queue(maxsize=self.max_queue)
        self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        if self._queue is not None and self._task is not None and not self._task.done():
            await self._queue.put(None)
            await self._task
        self._task = None

    async def _run_loop(self) -> None:
        assert self._queue is not None
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            source_tab, payload, fut = item
            try:
                result = await self.generate_advice(source_tab, payload)
                if not fut.done():
                    fut.set_result(result)
            except Exception as exc:
                if not fut.done():
                    fut.set_exception(exc)
            finally:
                self._queue.task_done()

    async def generate_advice(self, source_tab: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        template = render_template_advice(source_tab, payload)
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return template
        prompt = (
            "Bạn là trợ lý viết lại tóm tắt sàng lọc cột sống bằng tiếng Việt ngắn gọn, trung lập, KHÔNG chẩn đoán bệnh, "
            "giữ nguyên tuyệt đối mọi con số và cảnh báo an toàn từ bản gốc sau:\n"
            + template["advisor_summary_vi"]
        )
        try:
            enriched = await asyncio.wait_for(
                asyncio.to_thread(_call_gemini_sync, api_key, self.gemini_model, prompt),
                timeout=self.timeout_s,
            )
            out = dict(template)
            out["used_template_fallback"] = False
            out["advisor_summary_vi"] = enriched
            return out
        except Exception:
            return template

    async def submit(self, source_tab: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._queue is None or self._task is None or self._task.done():
            await self.start()
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._queue.put_nowait((source_tab, payload or {}, fut))
        return await fut
