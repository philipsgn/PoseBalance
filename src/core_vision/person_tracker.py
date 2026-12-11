"""Primary-person selection using box size, frame position, and temporal overlap."""
from __future__ import annotations
from collections.abc import Sequence, Iterable
from typing import Any

Box = tuple[float, float, float, float]

def _box_tuple(box: Any) -> Box:
    if isinstance(box, dict):
        for keys in (("x1", "y1", "x2", "y2"), ("xmin", "ymin", "xmax", "ymax")):
            if all(key in box for key in keys):
                return tuple(float(box[key]) for key in keys)
    values = tuple(float(value) for value in box)
    if len(values) != 4:
        raise ValueError("A bounding box must contain x1, y1, x2, y2")
    return values

def landmarks_to_bbox(landmarks: Iterable[Any], padding: float = 0.08) -> Box | None:
    """Return a padded normalized box around visible normalized landmarks."""
    if padding < 0:
        raise ValueError("padding must be non-negative")
    xs, ys = [], []
    for point in landmarks:
        if isinstance(point, dict):
            x, y = point.get("x_norm", point.get("x")), point.get("y_norm", point.get("y"))
            confidence = point.get("confidence", point.get("visibility", 1.0))
        else:
            x, y = getattr(point, "x", None), getattr(point, "y", None)
            confidence = getattr(point, "visibility", 1.0)
        if x is None or y is None or float(confidence) <= 0.05:
            continue
        x, y = float(x), float(y)
        if x == x and y == y:
            xs.append(x)
            ys.append(y)
    if not xs:
        return None
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x2 - x1) * padding, (y2 - y1) * padding
    return max(0.0, x1-px), max(0.0, y1-py), min(1.0, x2+px), min(1.0, y2+py)

def _iou(a: Box, b: Box) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0

class PersonTracker:
    """Choose a large, centered subject and retain it through box IoU."""
    def __init__(self, iou_threshold: float = 0.1, center_weight: float = 0.35):
        if not 0 <= iou_threshold <= 1 or not 0 <= center_weight <= 1:
            raise ValueError("iou_threshold and center_weight must be in [0, 1]")
        self.iou_threshold = float(iou_threshold)
        self.center_weight = float(center_weight)
        self._previous_box: Box | None = None

    @property
    def previous_box(self) -> Box | None:
        return self._previous_box

    def reset(self) -> None:
        self._previous_box = None

    def select(self, boxes: Sequence[Any], frame_shape: Sequence[int] | None = None) -> int | None:
        """Return the chosen box index, or None when there are no boxes."""
        candidates = [_box_tuple(box) for box in boxes]
        if not candidates:
            self.reset()
            return None
        if frame_shape is not None:
            height, width = float(frame_shape[0]), float(frame_shape[1])
            normalized = [(b[0]/width, b[1]/height, b[2]/width, b[3]/height) for b in candidates]
        elif max(abs(v) for box in candidates for v in box) > 1.5:
            max_x = max(box[2] for box in candidates) or 1.0
            max_y = max(box[3] for box in candidates) or 1.0
            normalized = [(b[0]/max_x, b[1]/max_y, b[2]/max_x, b[3]/max_y) for b in candidates]
        else:
            normalized = candidates
        if self._previous_box is not None:
            overlaps = [_iou(self._previous_box, box) for box in normalized]
            if max(overlaps) >= self.iou_threshold:
                index = max(range(len(overlaps)), key=lambda i: (overlaps[i], self._central_size_score(normalized[i])))
                self._previous_box = normalized[index]
                return index
        index = max(range(len(normalized)), key=lambda i: self._central_size_score(normalized[i]))
        self._previous_box = normalized[index]
        return index

    def _central_size_score(self, box: Box) -> float:
        area = max(0.0, box[2]-box[0]) * max(0.0, box[3]-box[1])
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        distance = min(1.0, ((cx-.5)**2 + (cy-.5)**2)**0.5 / 0.70710678)
        return area * (1.0 - self.center_weight * distance)

    update = select
