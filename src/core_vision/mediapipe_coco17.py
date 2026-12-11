"""Map 33-point MediaPipe BlazePose landmarks to standardized COCO-17 schema."""

from __future__ import annotations

from typing import Any, Iterable

COCO17_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Canonical MediaPipe Pose (33 landmarks) -> COCO-17 indices
MEDIAPIPE33_TO_COCO17: tuple[int, ...] = (
    0,   # nose
    2,   # left_eye (inner/center eye)
    5,   # right_eye
    7,   # left_ear
    8,   # right_ear
    11,  # left_shoulder
    12,  # right_shoulder
    13,  # left_elbow
    14,  # right_elbow
    15,  # left_wrist
    16,  # right_wrist
    23,  # left_hip
    24,  # right_hip
    25,  # left_knee
    26,  # right_knee
    27,  # left_ankle
    28,  # right_ankle
)


def _extract_xyc(landmark: Any) -> tuple[float, float, float]:
    """Extract normalized (x, y, confidence) from object, dict, or sequence."""
    if isinstance(landmark, dict):
        x = float(landmark.get("x_norm", landmark.get("x", 0.0)))
        y = float(landmark.get("y_norm", landmark.get("y", 0.0)))
        c = float(landmark.get("confidence", landmark.get("visibility", landmark.get("score", 1.0))))
        return x, y, max(0.0, min(1.0, c))
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        x = float(landmark.x)
        y = float(landmark.y)
        c = float(getattr(landmark, "visibility", getattr(landmark, "confidence", 1.0)))
        return x, y, max(0.0, min(1.0, c))
    seq = list(landmark)
    if len(seq) < 2:
        raise ValueError(f"Expected landmark with >= 2 coordinates, got {seq!r}")
    x, y = float(seq[0]), float(seq[1])
    c = float(seq[-1]) if len(seq) >= 3 else 1.0
    return x, y, max(0.0, min(1.0, c))


def map_mediapipe_to_coco17(
    mp_landmarks: Iterable[Any],
    frame_index: int = 0,
    timestamp_ms: float = 0.0,
    latency_ms: float = 0.0,
    extractor_backend: str = "mediapipe",
    filter_mode: str = "raw",
) -> dict[str, Any]:
    """Convert 33 MediaPipe Pose landmarks into canonical PoseFrameCOCO17 dict."""
    items = list(mp_landmarks)
    if len(items) < 29:
        raise ValueError(f"Expected >= 29 MediaPipe landmarks to map COCO-17, got {len(items)}")

    keypoints = []
    for coco_id, (name, mp_idx) in enumerate(zip(COCO17_NAMES, MEDIAPIPE33_TO_COCO17)):
        x_norm, y_norm, confidence = _extract_xyc(items[mp_idx])
        keypoints.append(
            {
                "id": coco_id,
                "name": name,
                "x_norm": round(x_norm, 6),
                "y_norm": round(y_norm, 6),
                "confidence": round(confidence, 6),
            }
        )

    return {
        "schema": "PoseFrameCOCO17",
        "extractor_backend": extractor_backend,
        "frame_index": int(frame_index),
        "timestamp_ms": round(float(timestamp_ms), 3),
        "latency_ms": round(float(latency_ms), 3),
        "keypoints": keypoints,
        "filter_mode": filter_mode,
    }
