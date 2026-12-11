"""CPU ONNX Runtime YOLOX + RTMPose SimCC extractor for COCO-17."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .mediapipe_coco17 import COCO17_NAMES
from .mediapipe_tasks_runner import PoseFrameCOCO17
from .one_euro import ConfidenceWeightedPoseFilter
from .person_tracker import PersonTracker


def _bbox_xyxy2cs(bbox: np.ndarray, padding: float = 1.25) -> tuple[np.ndarray, np.ndarray]:
    """Convert xyxy bounding box into (center, padded_scale)."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    scale = np.array([max(1.0, (x2 - x1) * padding), max(1.0, (y2 - y1) * padding)], dtype=np.float32)
    return center, scale


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = a - b
    return b + np.array([-direction[1], direction[0]], dtype=np.float32)


def _top_down_affine(
    input_size: tuple[int, int],
    scale: np.ndarray,
    center: np.ndarray,
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp bbox region preserving target aspect ratio via OpenCV affine transform."""
    dst_w, dst_h = int(input_size[0]), int(input_size[1])
    aspect_ratio = dst_w / float(dst_h)
    bw, bh = float(scale[0]), float(scale[1])
    if bw > bh * aspect_ratio:
        bh = bw / aspect_ratio
    else:
        bw = bh * aspect_ratio
    fixed_scale = np.array([bw, bh], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center
    src[1, :] = center + np.array([0.0, -bw * 0.5], dtype=np.float32)
    src[2, :] = _get_3rd_point(src[0, :], src[1, :])

    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = [dst_w * 0.5, dst_h * 0.5 - dst_w * 0.5]
    dst[2, :] = _get_3rd_point(dst[0, :], dst[1, :])

    warp_mat = cv2.getAffineTransform(src, dst)
    warped = cv2.warpAffine(image, warp_mat, (dst_w, dst_h), flags=cv2.INTER_LINEAR)
    return warped, fixed_scale


class RTMPoseOnnxRunner:
    """Run optional YOLOX person detector + SimCC RTMPose ONNX on CPU."""

    POSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    POSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def __init__(
        self,
        pose_model_path: str | Path,
        detector_model_path: str | Path | None = None,
        input_size: tuple[int, int] = (192, 256),
        detector_input_size: tuple[int, int] = (416, 416),
        color_order: str = "BGR",
        enable_filter: bool = True,
        session_options: Any = None,
        inference_session_cls: Any = None,
        simcc_split_ratio: float = 2.0,
        detect_every_k: int = 1,
        det_score_thr: float = 0.3,
    ):
        if inference_session_cls is None:
            import onnxruntime as ort

            inference_session_cls = ort.InferenceSession
        if color_order.upper() not in {"BGR", "RGB"}:
            raise ValueError("color_order must be BGR or RGB")
        if simcc_split_ratio <= 0:
            raise ValueError("simcc_split_ratio must be positive")
        if detect_every_k < 1:
            raise ValueError("detect_every_k must be >= 1")

        self.pose_model_path = Path(pose_model_path)
        self.detector_model_path = Path(detector_model_path) if detector_model_path is not None else None
        self.input_size = tuple(map(int, input_size))
        self.detector_input_size = tuple(map(int, detector_input_size))
        self.color_order = color_order.upper()
        self.simcc_split_ratio = float(simcc_split_ratio)
        self.detect_every_k = int(detect_every_k)
        self.det_score_thr = float(det_score_thr)

        self._pose = inference_session_cls(
            str(self.pose_model_path), sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        self._detector = None
        if self.detector_model_path is not None:
            self._detector = inference_session_cls(
                str(self.detector_model_path), sess_options=session_options, providers=["CPUExecutionProvider"]
            )

        self._tracker = PersonTracker()
        self._filter = ConfidenceWeightedPoseFilter() if enable_filter else None
        self._closed = False
        self._cached_box: tuple[float, float, float, float] | None = None

        self._pose_input = self._pose.get_inputs()[0]
        self._det_input = self._detector.get_inputs()[0] if self._detector is not None else None
        if self._det_input is not None and len(getattr(self._det_input, "shape", [])) == 4:
            dh, dw = self._det_input.shape[2], self._det_input.shape[3]
            if isinstance(dh, int) and isinstance(dw, int):
                self.detector_input_size = (dw, dh)

    @staticmethod
    def decode_simcc(
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        input_width: int,
        input_height: int,
        split_ratio: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode (1,K,L) SimCC logits using independent 1D argmax."""
        x = np.asarray(simcc_x)
        y = np.asarray(simcc_y)
        if x.ndim == 3:
            x = x[0]
        if y.ndim == 3:
            y = y[0]
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != 17 or y.shape[0] != 17:
            raise ValueError("SimCC outputs must have shape (1,17,L) or (17,L)")
        ix = np.argmax(x, axis=-1)
        iy = np.argmax(y, axis=-1)
        conf = np.sqrt(np.max(x, axis=-1).clip(0) * np.max(y, axis=-1).clip(0))
        return np.stack([ix / split_ratio, iy / split_ratio], axis=1), conf

    def _pose_tensor(self, warped_crop: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(warped_crop, cv2.COLOR_BGR2RGB) if self.color_order == "BGR" else warped_crop
        tensor = (img.astype(np.float32) - self.POSE_MEAN) / self.POSE_STD
        if len(self._pose_input.shape) == 4 and self._pose_input.shape[1] == 3:
            tensor = tensor.transpose(2, 0, 1)
        return np.ascontiguousarray(tensor[None], dtype=np.float32)

    def _det_tensor(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        dw, dh = self.detector_input_size
        h, w = image.shape[:2]
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if self.color_order == "RGB" else image
        if (w, h) == (dw, dh):
            padded = bgr
            ratio = 1.0
        else:
            ratio = min(dh / float(h), dw / float(w))
            rw, rh = max(1, int(w * ratio)), max(1, int(h * ratio))
            padded = np.full((dh, dw, 3), 114, dtype=np.uint8)
            padded[:rh, :rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        tensor = padded.transpose(2, 0, 1)[None].astype(np.float32)
        return np.ascontiguousarray(tensor), float(ratio)

    def _detect_boxes(self, image: np.ndarray) -> list[tuple[float, float, float, float]]:
        h, w = image.shape[:2]
        if self._detector is None:
            return [(0.0, 0.0, float(w), float(h))]
        inp, ratio = self._det_tensor(image)
        outs = self._detector.run(None, {self._det_input.name: inp})
        dets = np.asarray(outs[0])
        if dets.ndim == 3:
            dets = dets[0]
        labels = np.asarray(outs[1])[0] if len(outs) > 1 else None
        boxes: list[tuple[float, float, float, float]] = []
        for idx, row in enumerate(dets):
            if len(row) < 5 or float(row[4]) < self.det_score_thr:
                continue
            if labels is not None and int(labels[idx]) != 0:
                continue
            x1, y1, x2, y2 = (float(row[k]) / ratio for k in range(4))
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes.append((x1, y1, x2, y2))
        return boxes

    def process_frame(
        self,
        image: np.ndarray,
        frame_index: int = 0,
        timestamp_ms: float | None = None,
    ) -> dict[str, Any] | None:
        if self._closed:
            raise RuntimeError("RTMPoseOnnxRunner is closed")
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise ValueError("image must be a 3-channel color image")
        if frame.shape[2] == 4:
            code = cv2.COLOR_BGRA2BGR if self.color_order == "BGR" else cv2.COLOR_RGBA2RGB
            frame = cv2.cvtColor(frame, code)

        h, w = frame.shape[:2]
        ts = float(frame_index * 1000.0 / 30.0 if timestamp_ms is None else timestamp_ms)
        start = time.perf_counter()

        run_detector = (
            self._detector is None
            or self._cached_box is None
            or (int(frame_index) % self.detect_every_k == 0)
        )
        if run_detector:
            boxes = self._detect_boxes(frame)
            if not boxes:
                self._cached_box = None
                self._tracker.reset()
                if self._filter is not None:
                    self._filter.reset()
                return None
            idx = self._tracker.select(boxes, frame.shape)
            if idx is None:
                self._cached_box = None
                return None
            self._cached_box = boxes[idx]

        bbox = np.array(self._cached_box, dtype=np.float32)
        center, scale = _bbox_xyxy2cs(bbox, padding=1.25)
        warped, fixed_scale = _top_down_affine(self.input_size, scale, center, frame)

        outs = self._pose.run(None, {self._pose_input.name: self._pose_tensor(warped)})
        if len(outs) < 2:
            raise ValueError("RTMPose ONNX must return SimCC x and y outputs")
        coords, scores = self.decode_simcc(outs[0], outs[1], *self.input_size, self.simcc_split_ratio)

        iw, ih = float(self.input_size[0]), float(self.input_size[1])
        kps = []
        for i, (xy, score) in enumerate(zip(coords, scores)):
            px = float(xy[0]) / iw * float(fixed_scale[0]) + float(center[0]) - float(fixed_scale[0]) * 0.5
            py = float(xy[1]) / ih * float(fixed_scale[1]) + float(center[1]) - float(fixed_scale[1]) * 0.5
            kps.append(
                {
                    "id": i,
                    "name": COCO17_NAMES[i],
                    "x_norm": round(px / float(w), 6),
                    "y_norm": round(py / float(h), 6),
                    "confidence": round(float(np.clip(score, 0.0, 1.0)), 6),
                }
            )

        result = PoseFrameCOCO17(
            {
                "schema": "PoseFrameCOCO17",
                "extractor_backend": "rtmpose_onnx",
                "frame_index": int(frame_index),
                "timestamp_ms": round(ts, 3),
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
                "keypoints": kps,
                "filter_mode": "raw",
            }
        )
        if self._filter is not None:
            result = PoseFrameCOCO17(self._filter.filter_pose_frame(result))
        return result

    def close(self) -> None:
        if not self._closed:
            for session in (self._detector, self._pose):
                if session is not None and hasattr(session, "close"):
                    session.close()
            self._cached_box = None
            self._closed = True

    def __enter__(self) -> "RTMPoseOnnxRunner":
        if self._closed:
            raise RuntimeError("RTMPoseOnnxRunner is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
