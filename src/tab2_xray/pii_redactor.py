"""Deterministic border-only radiograph annotation masking (< 5 ms CPU)."""
from __future__ import annotations

import time
import cv2
import numpy as np


def _detect_strip_boxes(
    strip: np.ndarray,
    x_offset: int,
    y_offset: int,
    scale: float,
    kernel: np.ndarray,
    max_area: int,
) -> list[tuple[int, int, int, int]]:
    if strip.size == 0 or strip.shape[0] < 3 or strip.shape[1] < 3:
        return []
    work = (
        cv2.resize(
            strip,
            (max(3, int(round(strip.shape[1] * scale))), max(3, int(round(strip.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else strip
    )
    hat = cv2.morphologyEx(work, cv2.MORPH_TOPHAT, kernel)
    bw = cv2.adaptiveThreshold(hat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    inv = 1.0 / scale
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, bw_, bh_, area = map(int, stats[i])
        if area < 3 or area > max_area or bw_ < 2 or bh_ < 2:
            continue
        ar = bw_ / bh_
        if 0.15 <= ar <= 18.0:
            boxes.append(
                (
                    int(round(x * inv)) + x_offset,
                    int(round(y * inv)) + y_offset,
                    max(2, int(round(bw_ * inv))),
                    max(2, int(round(bh_ * inv))),
                )
            )
    return boxes


def redact_border_pii(image: np.ndarray, manual_boxes=None, *, mask_value: int = 0):
    """Mask border PII regions using Morphological Top-Hat strictly on outer margin strips."""
    start = time.perf_counter()
    if image is None or image.ndim not in (2, 3):
        raise ValueError("image must be a grayscale or color image")
    out = image.copy()
    h, w = image.shape[:2]
    top, bottom, left, right = int(0.08 * h), int(0.94 * h), int(0.06 * w), int(0.94 * w)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = min(1.0, 512.0 / float(max(h, w)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    max_area = max(40, int(0.002 * (w * scale) * (h * scale)))

    strips = (
        (0, 0, w, top),
        (0, bottom, w, h),
        (0, top, left, bottom),
        (right, top, w, bottom),
    )
    boxes: list[tuple[int, int, int, int]] = []
    for sx0, sy0, sx1, sy1 in strips:
        if sx1 > sx0 and sy1 > sy0:
            boxes.extend(_detect_strip_boxes(gray[sy0:sy1, sx0:sx1], sx0, sy0, scale, kernel, max_area))

    if manual_boxes is not None:
        for box in manual_boxes:
            x, y, bw_, bh_ = map(int, box)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + bw_), min(h, y + bh_)
            if x1 <= x0 or y1 <= y0:
                continue
            for a, b, c, d in strips:
                xx0, yy0, xx1, yy1 = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
                if xx1 > xx0 and yy1 > yy0:
                    boxes.append((xx0, yy0, xx1 - xx0, yy1 - yy0))

    merged: list[tuple[int, int, int, int]] = []
    for x, y, bw_, bh_ in sorted(set(boxes), key=lambda b: (b[1], b[0])):
        x0, y0, x1, y1 = x, y, x + bw_, y + bh_
        hit = []
        for j, (a, b, c, d) in enumerate(merged):
            if x0 <= c + 2 and x1 >= a - 2 and y0 <= d + 2 and y1 >= b - 2:
                hit.append(j)
                x0, y0, x1, y1 = min(x0, a), min(y0, b), max(x1, c), max(y1, d)
        for j in reversed(hit):
            merged.pop(j)
        merged.append((x0, y0, x1, y1))

    for x0, y0, x1, y1 in merged:
        out[y0:y1, x0:x1] = mask_value

    return out, {
        "pii_redaction_applied": bool(merged),
        "redacted_regions_count": len(merged),
        "redacted_boxes": [[x, y, x1 - x, y1 - y] for x, y, x1, y1 in merged],
        "latency_ms": (time.perf_counter() - start) * 1000.0,
    }


redact_pii = redact_border_pii
