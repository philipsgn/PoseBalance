"""Quality-gated static standing photo analysis."""
from __future__ import annotations

from typing import Any
import numpy as np

from src.core_vision.geometry_utils import compute_static_posture_metrics
from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner, PoseExtractorProtocol
from src.core_vision.quality_gate import QualityGate


def analyze_static_standing_photo(image: np.ndarray, view_mode: str = "static_photo_rear",
                                  pose_extractor: PoseExtractorProtocol | None = None,
                                  quality_gate: QualityGate | None = None) -> dict[str, Any]:
    """Analyze front/rear standing photo; internally created extractor is always closed."""
    if view_mode not in {"static_photo_front", "static_photo_rear"}:
        raise ValueError("view_mode must be static_photo_front or static_photo_rear")
    gate = quality_gate or QualityGate()
    owns_extractor = pose_extractor is None
    extractor = pose_extractor or MediaPipeTasksRunner(model_variant="full", running_mode="IMAGE", num_poses=1)
    try:
        frame = extractor.process_frame(image, frame_index=0, timestamp_ms=0.0)
        quality = gate.evaluate(image, frame, domain="static_photo").to_dict()
    finally:
        if owns_extractor:
            extractor.close()
    accepted = bool(quality["accepted"] and frame is not None)
    reasons = list(quality["rejection_reasons"])
    if accepted:
        by_name = {kp.get("name"): kp for kp in frame.get("keypoints", [])}
        required = ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
        if any(name not in by_name for name in required):
            accepted = False
            reasons.append("MISSING_REQUIRED_LANDMARKS")
        else:
            ys = [float(by_name[name]["y_norm"]) for name in required]
            if min(ys) < 0.0 or max(ys) > 1.0:
                accepted = False
                reasons.append("LANDMARKS_OUTSIDE_IMAGE")
            shoulders = abs(float(by_name["left_shoulder"]["x_norm"]) - float(by_name["right_shoulder"]["x_norm"]))
            hips = abs(float(by_name["left_hip"]["x_norm"]) - float(by_name["right_hip"]["x_norm"]))
            if shoulders < .025 or hips < .015:
                accepted = False
                reasons.append("UNALIGNED_STANDING_POSE")
    height, width = image.shape[:2]
    output = compute_static_posture_metrics(frame, input_mode=view_mode, image_size=(width, height)) if accepted else None
    quality["accepted"] = accepted
    quality["rejection_reasons"] = reasons
    return {"accepted": accepted, "quality_gate": quality, "posture_output": output,
            "checkpoints": [{"number": i, "status": "PASS" if accepted else "FAIL"} for i in (1, 2, 3)],
            "user_prompt_vi": "" if accepted else (quality.get("user_prompt_vi") or "Hãy chụp lại: đứng thẳng, đủ sáng và để toàn thân trong khung hình.")}
