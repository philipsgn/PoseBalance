"""Rule-based 2D back-contour asymmetry estimator for Rear Forward Bend photos."""
from __future__ import annotations

import base64
import math
from time import perf_counter
from typing import Any

import cv2
import numpy as np

SIDE_LABELS_VI = {
    "BALANCED": "Hai điểm viền ảnh có cao độ gần nhau",
    "LEFT": "Điểm phía trái ảnh cao hơn",
    "RIGHT": "Điểm phía phải ảnh cao hơn",
}


def _rejected(prompt_vi: str, t0: float, *, preview_url: str | None = None) -> dict[str, Any]:
    return {
        "schema": "RearBendContour2DOutput",
        "accepted": False,
        "back_contour_tilt_deg": None,
        "back_height_asym_ratio": None,
        "higher_side": None,
        "higher_side_label_vi": None,
        "unit_policy": "normalized_ratio_and_degrees_only",
        "latency_ms": round((perf_counter() - t0) * 1000.0, 2),
        "annotated_preview_data_url": preview_url,
        "disclaimer": "Geometric 2D silhouette asymmetry estimate for screening only; does not replace Scoliometer or clinician exam.",
        "user_prompt_vi": prompt_vi,
    }


def _median_smooth_1d(values: np.ndarray, window: int = 7) -> np.ndarray:
    n = len(values)
    if n < 3 or window <= 1:
        return values.astype(np.float32, copy=True)
    half = window // 2
    out = np.empty(n, dtype=np.float32)
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        out[idx] = float(np.median(values[lo:hi]))
    return out


def _draw_dashed_hline(img: np.ndarray, x0: int, x1: int, y: int, color: tuple[int, int, int]) -> None:
    dash = 8
    gap = 6
    x = x0
    while x < x1:
        x_end = min(x1, x + dash)
        cv2.line(img, (x, y), (x_end, y), color, 1, cv2.LINE_AA)
        x += dash + gap


def _half_peak(cols: list[int], y_smooth: np.ndarray) -> tuple[float, float]:
    pairs = sorted((float(y_smooth[idx]), int(idx)) for idx in range(len(cols)))
    # Smaller y = higher visual ridge; take the top 15% highest ridge points.
    k = max(1, int(round(0.15 * len(pairs))))
    top = pairs[:k]
    y_val = float(np.median([p[0] for p in top]))
    x_val = float(np.median([cols[p[1]] for p in top]))
    return x_val, y_val


def analyze_rear_bend_contour(bgr: np.ndarray, *, level_roll_deg: float | None = None) -> dict[str, Any]:
    """Estimate 2D back-ridge tilt angle and height ratio from a rear bend image."""
    t0 = perf_counter()
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0 or bgr.ndim < 2:
        return _rejected("Ảnh không hợp lệ hoặc bị trống; vui lòng chọn ảnh khác.", t0)
    if level_roll_deg is None or not math.isfinite(level_roll_deg):
        return _rejected("Cần đánh dấu một đường chuẩn nằm ngang trong cảnh để kiểm tra camera.", t0)
    if abs(level_roll_deg) > 2.0:
        return _rejected("Đường chuẩn cho thấy camera bị nghiêng. Cân lại camera và chụp lại.", t0)

    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / float(max(h, w)))
    work = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
    wh, ww = work.shape[:2]

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    if mean_luma < 30.0 or mean_luma > 245.0:
        return _rejected("Ánh sáng chưa đạt (quá tối hoặc quá chói); hãy chụp ở nơi đủ sáng đều.", t0)
    if std_luma < 5.0:
        return _rejected("Chưa tách được đường viền vùng lưng khỏi nền; hãy chụp trước nền sáng gọn.", t0)

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2Lab).astype(np.float32)
    top_h = max(2, int(round(0.12 * wh)))
    side_w = max(2, int(round(0.08 * ww)))
    border_pixels = np.concatenate(
        [
            lab[:top_h, :, :].reshape(-1, 3),
            lab[:, :side_w, :].reshape(-1, 3),
            lab[:, max(0, ww - side_w) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0)
    if float(np.percentile(np.linalg.norm(border_pixels - bg_lab, axis=1), 90)) > 22.0:
        return _rejected("Nền ở viền ảnh không đồng đều. Dùng nền trơn và ánh sáng đều.", t0)
    dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
    if float(np.max(dist)) < 8.0:
        return _rejected("Độ tương phản giữa lưng và phông nền quá thấp; hãy dùng nền trơn sáng.", t0)

    dist_u8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(dist_u8, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _rejected("Không tìm thấy đường viền vùng lưng rõ nét; hãy đứng gọn trước nền đơn giản.", t0)

    best_cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best_cnt))
    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    if bw < 0.20 * ww or bh < 0.15 * wh or area < 0.05 * ww * wh:
        return _rejected("Vùng lưng quá nhỏ hoặc bị khuất; hãy đặt camera ngang tầm lưng cách 1.2–1.8m.", t0)
    if bx <= 1 or bx + bw >= ww - 1 or abs((bx + bw / 2) / ww - .5) > .07:
        return _rejected("Không tách được vùng lưng ở giữa ảnh. Tránh đồ vật chồng vào viền và căn chính giữa.", t0)

    sil_mask = np.zeros((wh, ww), dtype=np.uint8)
    cv2.drawContours(sil_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

    x0 = bx + int(round(0.15 * bw))
    x1 = bx + int(round(0.85 * bw))
    cols: list[int] = []
    y_raw: list[float] = []
    for x in range(max(0, x0), min(ww, x1)):
        ys = np.flatnonzero(sil_mask[:, x] > 0)
        if ys.size > 0:
            cols.append(x)
            y_raw.append(float(ys[0]))

    if len(cols) < 14:
        return _rejected("Không đủ dữ liệu đường viền đỉnh lưng hai bên để đo góc 2D.", t0)

    y_smooth = _median_smooth_1d(np.array(y_raw, dtype=np.float32), window=7)
    x_mid = 0.5 * float(x0 + x1)
    x_values = np.asarray(cols)
    center = np.abs(x_values - x_mid) <= .13 * bw
    flank = ~center
    if np.any(center) and np.any(flank):
        slope, intercept = np.polyfit(x_values[flank], y_smooth[flank], 1)
        residuals = y_smooth - (slope * x_values + intercept)
        if float(np.percentile(residuals[center], 15) - np.percentile(residuals[flank], 15)) < -max(8.0, .06 * bw):
            return _rejected("Đỉnh viền giữa có thể là đầu hoặc tóc. Buộc tóc gọn và chụp lại.", t0)
        if float(np.ptp(y_smooth)) < 2.0:
            return _rejected("Viền quá phẳng để xác nhận vùng lưng; kiểm tra lại góc chụp và nền.", t0)
    left_indices = [idx for idx, col in enumerate(cols) if float(col) < x_mid]
    right_indices = [idx for idx, col in enumerate(cols) if float(col) >= x_mid]
    if len(left_indices) < 4 or len(right_indices) < 4:
        return _rejected("Vùng lưng bị lệch khỏi khung hình; hãy căn chính giữa khung ảnh.", t0)

    left_cols = [cols[idx] for idx in left_indices]
    right_cols = [cols[idx] for idx in right_indices]
    x_l, y_l = _half_peak(left_cols, y_smooth[left_indices])
    x_r, y_r = _half_peak(right_cols, y_smooth[right_indices])

    dx = max(1.0, float(x_r - x_l))
    dx_raw, dy_raw = dx, float(y_r - y_l)
    roll = math.radians(level_roll_deg)
    dx = math.cos(roll) * dx_raw + math.sin(roll) * dy_raw
    dy = -math.sin(roll) * dx_raw + math.cos(roll) * dy_raw
    tilt_deg = round(abs(math.degrees(math.atan2(dy, dx))), 1)
    height_ratio = round(abs(dy) / max(1.0, float(bw)), 3)

    if tilt_deg < 2.0:
        higher_side = "BALANCED"
    elif y_l < y_r:
        higher_side = "LEFT"
    else:
        higher_side = "RIGHT"

    vis = work.copy()
    ridge_pts = np.array([[col, int(round(y_smooth[idx]))] for idx, col in enumerate(cols)], dtype=np.int32)
    cv2.polylines(vis, [ridge_pts], False, (238, 211, 34), 2, cv2.LINE_AA)
    y_ref = int(round(0.5 * (y_l + y_r)))
    _draw_dashed_hline(vis, x0, x1, y_ref, (226, 232, 240))

    line_color = (238, 211, 34)
    pt_l = (int(round(x_l)), int(round(y_l)))
    pt_r = (int(round(x_r)), int(round(y_r)))
    cv2.line(vis, pt_l, pt_r, line_color, 3, cv2.LINE_AA)
    for pt in (pt_l, pt_r):
        cv2.circle(vis, pt, 7, (15, 23, 42), -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 5, line_color, -1, cv2.LINE_AA)

    badge_text = f"2D Tilt: {tilt_deg:.1f} deg | Ratio: {height_ratio:.3f}"
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(vis, (12, 12), (24 + tw, 24 + th), (15, 23, 42), -1)
    cv2.putText(vis, badge_text, (18, 18 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (248, 250, 252), 2, cv2.LINE_AA)

    ok, enc = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    preview_url = f"data:image/jpeg;base64,{base64.b64encode(enc.tobytes()).decode('ascii')}" if ok else None

    return {
        "schema": "RearBendContour2DOutput",
        "accepted": True,
        "back_contour_tilt_deg": tilt_deg,
        "back_height_asym_ratio": height_ratio,
        "higher_side": higher_side,
        "higher_side_label_vi": SIDE_LABELS_VI[higher_side],
        "unit_policy": "normalized_ratio_and_degrees_only",
        "latency_ms": round((perf_counter() - t0) * 1000.0, 2),
        "annotated_preview_data_url": preview_url,
        "disclaimer": "Geometric 2D silhouette asymmetry estimate for screening only; does not replace Scoliometer or clinician exam.",
        "user_prompt_vi": "",
    }
