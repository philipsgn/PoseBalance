"""Deterministic, provisional image quality checks for PoseBalance input domains."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
import cv2
import numpy as np

@dataclass(frozen=True)
class QualityGateResult:
    schema: str
    domain: str
    accepted: bool
    quality_score: float
    blur_laplacian_var: float
    mean_luma: float
    visible_core_joints_ratio: float
    rejection_reasons: list[str]
    user_prompt_vi: str
    can_proceed_with_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

class QualityGate:
    """Evaluate frame quality with fixed provisional thresholds and no learned model."""
    DOMAINS = {"webcam_pose", "static_photo", "gait_clip", "xray_scan"}
    CORE_JOINT_NAMES = ("left_shoulder", "right_shoulder", "left_hip", "right_hip",
                        "left_knee", "right_knee", "left_ankle", "right_ankle")

    LEFT_CHAIN = ("left_shoulder", "left_hip", "left_knee", "left_ankle")
    RIGHT_CHAIN = ("right_shoulder", "right_hip", "right_knee", "right_ankle")

    def __init__(
        self,
        blur_threshold: float = 20.0,
        xray_blur_threshold: float = 3.0,
        xray_border_clip_threshold: float = 0.50,
    ):
        self.blur_threshold = float(blur_threshold)
        self.xray_blur_threshold = float(xray_blur_threshold)
        self.xray_border_clip_threshold = float(xray_border_clip_threshold)

    def evaluate(
        self,
        image: np.ndarray,
        pose_frame: dict[str, Any] | None = None,
        domain: str = "webcam_pose",
        side_profile: bool = False,
        *,
        full_scan: bool = False,
        scan_profile_side: str | None = None,
    ) -> QualityGateResult:
        domain = domain.lower()
        if domain not in self.DOMAINS:
            raise ValueError(f"domain must be one of {sorted(self.DOMAINS)}")
        frame = np.asarray(image)
        if frame.size == 0 or frame.ndim not in (2, 3):
            raise ValueError("image must be a non-empty grayscale or color image")
        if frame.ndim == 3:
            if frame.shape[2] == 4:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
            elif frame.shape[2] == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                raise ValueError("color image must have three or four channels")
        else:
            gray = frame
        gray = np.asarray(gray, dtype=np.uint8)
        if full_scan and domain in ("webcam_pose", "gait_clip"):
            # The 8-bit, ksize=1 Laplacian fits in signed 16 bits.
            laplacian = cv2.Laplacian(gray, cv2.CV_16S)
            _, spread = cv2.meanStdDev(laplacian)
            blur = float(spread[0, 0] ** 2)
            if abs(blur - self.blur_threshold) <= 1e-9:
                blur = float(laplacian.var())
            mean_luma = float(cv2.mean(gray)[0])
        else:
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            mean_luma = float(np.mean(gray))
        visible_ratio = self._visible_ratio(pose_frame)
        reasons: list[str] = []
        active_blur_thr = self.xray_blur_threshold if domain == "xray_scan" else self.blur_threshold
        if blur < active_blur_thr:
            reasons.append("BLURRY_IMAGE")
        if domain == "xray_scan":
            spread = float(np.percentile(gray, 99) - np.percentile(gray, 1))
            if spread < 40.0:
                reasons.append("LOW_DYNAMIC_RANGE")
            border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
            if float(np.mean((border <= 2) | (border >= 253))) > self.xray_border_clip_threshold:
                reasons.append("BORDER_CLIPPED")
            if float(np.mean(gray >= 250)) > 0.15:
                reasons.append("EXCESSIVE_GLARE")
        else:
            if mean_luma < 55.0:
                reasons.append("LOW_LIGHTING")
            elif mean_luma > 225.0:
                reasons.append("OVEREXPOSED")
            if pose_frame is None:
                reasons.append("PERSON_NOT_DETECTED")
            else:
                vis_ok = visible_ratio >= 0.85 or (
                    side_profile and self._has_complete_unilateral_chain(pose_frame)
                )
                if not vis_ok:
                    reasons.append("INSUFFICIENT_JOINT_VISIBILITY")
            if pose_frame is not None and not full_scan and self._body_clipped(pose_frame):
                reasons.append("PARTIAL_BODY_CLIPPED")
            if full_scan and pose_frame is not None:
                reasons.extend(reason for reason in self._scan_framing_reasons(pose_frame, scan_profile_side)
                               if reason not in reasons)
        accepted = not reasons
        score = max(0.0, min(1.0, 1.0 - len(reasons) / (4.0 if domain == "xray_scan" else 5.0)))
        return QualityGateResult(schema="QualityGateResult", domain=domain, accepted=accepted,
            quality_score=round(score, 4), blur_laplacian_var=round(blur, 4), mean_luma=round(mean_luma, 4),
            visible_core_joints_ratio=round(visible_ratio, 4), rejection_reasons=reasons,
            user_prompt_vi="" if accepted else self._prompt(reasons),
            can_proceed_with_fallback=bool(not accepted and domain == "xray_scan" and "BLURRY_IMAGE" not in reasons))

    def __call__(
        self,
        image: np.ndarray,
        pose_frame: dict[str, Any] | None = None,
        domain: str = "webcam_pose",
        side_profile: bool = False,
    ) -> QualityGateResult:
        return self.evaluate(image, pose_frame, domain, side_profile=side_profile)

    @classmethod
    def _scan_framing_reasons(cls, pose_frame: dict[str, Any], profile_side: str | None = None) -> list[str]:
        points = {}
        for kp in pose_frame.get("keypoints", []):
            x, y = kp.get("x_norm", np.nan), kp.get("y_norm", np.nan)
            if kp.get("confidence", 0.0) >= .5 and np.isfinite(x) and np.isfinite(y):
                points[kp["name"]] = (x, y)
        heads = {"nose", "left_ear", "right_ear"} & points.keys()
        required = {"left": cls.LEFT_CHAIN, "right": cls.RIGHT_CHAIN}.get(profile_side, cls.CORE_JOINT_NAMES)
        if not heads or not all(name in points for name in required):
            return ["INSUFFICIENT_JOINT_VISIBILITY"]
        xs, ys = zip(*points.values())
        if min(xs) < .03 or max(xs) > .97 or min(ys) < .06 or max(ys) > .95:
            return ["PARTIAL_BODY_CLIPPED"]
        if max(ys) - min(ys) < .36:
            return ["BODY_TOO_SMALL"]
        if not .35 <= (min(xs) + max(xs)) / 2 <= .65:
            return ["BODY_OFF_CENTER"]
        return []

    @classmethod
    def _has_complete_unilateral_chain(cls, pose_frame: dict[str, Any]) -> bool:
        by_name = {kp.get("name"): kp for kp in pose_frame.get("keypoints", [])}
        return any(
            all(name in by_name and float(by_name[name].get("confidence", 0.0)) >= 0.5 for name in chain)
            for chain in (cls.LEFT_CHAIN, cls.RIGHT_CHAIN)
        )

    @classmethod
    def _visible_ratio(cls, pose_frame: dict[str, Any] | None) -> float:
        if pose_frame is None:
            return 0.0
        by_name = {kp.get("name"): kp for kp in pose_frame.get("keypoints", [])}
        return sum(1 for name in cls.CORE_JOINT_NAMES
                   if name in by_name and float(by_name[name].get("confidence", 0.0)) >= 0.5) / len(cls.CORE_JOINT_NAMES)

    @classmethod
    def _body_clipped(cls, pose_frame: dict[str, Any]) -> bool:
        by_name = {kp.get("name"): kp for kp in pose_frame.get("keypoints", [])}
        for name in cls.CORE_JOINT_NAMES:
            kp = by_name.get(name)
            if kp is None or float(kp.get("confidence", 0.0)) < 0.5:
                continue
            x, y = float(kp.get("x_norm", .5)), float(kp.get("y_norm", .5))
            if x < .03 or x > .97 or y < .03 or y > .97:
                return True
        return False

    @staticmethod
    def _prompt(reasons: list[str]) -> str:
        prompts = {
            "BLURRY_IMAGE": "giữ máy ổn định và lấy nét rõ hơn",
            "LOW_LIGHTING": "tăng ánh sáng để thấy rõ cơ thể",
            "OVEREXPOSED": "giảm ánh sáng chiếu trực tiếp vào camera",
            "PERSON_NOT_DETECTED": "đứng trọn người trong khung hình",
            "INSUFFICIENT_JOINT_VISIBILITY": "đứng thẳng và để lộ rõ vai, hông, gối, cổ chân",
            "PARTIAL_BODY_CLIPPED": "đưa toàn thân vào trong khung hình",
            "BODY_TOO_SMALL": "tiến gần camera hơn, giữ đủ đầu và chân trong khung",
            "BODY_OFF_CENTER": "đứng gần giữa khung hình",
            "LOW_DYNAMIC_RANGE": "chọn ảnh phim có đủ tương phản",
            "BORDER_CLIPPED": "chụp lại để thấy trọn vùng phim và các đường viền",
            "EXCESSIVE_GLARE": "tránh phản sáng trên phim",
        }
        return "Hãy chụp lại: " + "; ".join(prompts[item] for item in reasons)
