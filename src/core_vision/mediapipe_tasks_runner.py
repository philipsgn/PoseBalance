"""CPU MediaPipe Tasks pose extractor for IMAGE and VIDEO inputs."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
import cv2
import numpy as np
from .mediapipe_coco17 import map_mediapipe_to_coco17
from .one_euro import ConfidenceWeightedPoseFilter
from .person_tracker import PersonTracker, landmarks_to_bbox

class PoseFrameCOCO17(dict[str, Any]):
    """Dictionary contract for one COCO-17 pose frame."""
    def to_dict(self) -> dict[str, Any]:
        return dict(self)

@runtime_checkable
class PoseExtractorProtocol(Protocol):
    """Shared interface for per-frame pose extractors."""
    def process_frame(self, image: np.ndarray, frame_index: int = 0, timestamp_ms: float | None = None) -> dict[str, Any] | None: ...
    def close(self) -> None: ...

class MediaPipeTasksRunner:
    """Run a MediaPipe PoseLandmarker model on CPU and emit COCO-17 frames."""
    def __init__(self, model_path: str | Path | None = None, model_variant: str = "full",
                 running_mode: str = "VIDEO", num_poses: int = 1, color_order: str = "BGR",
                 enable_filter: bool = True, *, cpu_threads: int | None = None):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
        if cpu_threads is not None and (type(cpu_threads) is not int or not 1 <= cpu_threads < 2**31):
            raise ValueError("cpu_threads must be a positive C integer")

        class ThreadedCpuOptions(BaseOptions):
            def to_ctypes(self):
                native = super().to_ctypes()
                # The C bridge exposes these options before Python BaseOptions does.
                if not hasattr(native, "cpu_num_threads") or not hasattr(native, "cpu_use_xnnpack"):
                    raise RuntimeError("Installed MediaPipe C bridge does not expose CPU thread control")
                native.cpu_num_threads = cpu_threads
                native.cpu_use_xnnpack = True
                return native

        mode_name = running_mode.upper()
        if mode_name not in {"VIDEO", "IMAGE"}:
            raise ValueError("running_mode must be 'VIDEO' or 'IMAGE'")
        if color_order.upper() not in {"BGR", "RGB"}:
            raise ValueError("color_order must be 'BGR' or 'RGB'")
        if num_poses < 1:
            raise ValueError("num_poses must be >= 1")
        variant = model_variant.lower()
        if variant not in {"lite", "full"}:
            raise ValueError("model_variant must be 'lite' or 'full'")
        default_path = Path(__file__).resolve().parents[2] / "models" / "mediapipe" / f"pose_landmarker_{variant}.task"
        self.model_path = Path(model_path) if model_path is not None else default_path
        if not self.model_path.is_file():
            raise FileNotFoundError(f"MediaPipe task model not found: {self.model_path}")
        self.running_mode = mode_name
        self.color_order = color_order.upper()
        self._running_mode_enum = RunningMode.VIDEO if mode_name == "VIDEO" else RunningMode.IMAGE
        options_class = BaseOptions if cpu_threads is None else ThreadedCpuOptions
        options = PoseLandmarkerOptions(
            base_options=options_class(model_asset_path=str(self.model_path), delegate=BaseOptions.Delegate.CPU),
            running_mode=self._running_mode_enum, num_poses=int(num_poses), output_segmentation_masks=False)
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._tracker = PersonTracker()
        self._filter = ConfidenceWeightedPoseFilter() if enable_filter else None
        self._closed = False
        self._last_video_timestamp_ms: int | None = None
        self.profile_stages = False
        self.last_stage_ms: tuple[float, float] | None = None
        self.reuse_rgb_buffer = False
        self._rgb_buffer: np.ndarray | None = None

    def process_frame(self, image: np.ndarray, frame_index: int = 0,
                      timestamp_ms: float | None = None) -> dict[str, Any] | None:
        profile_started = time.perf_counter() if self.profile_stages else None
        if profile_started is not None:
            self.last_stage_ms = None
        if self._closed:
            raise RuntimeError("MediaPipeTasksRunner is closed")
        if timestamp_ms is None:
            timestamp_ms = frame_index * (1000.0 / 30.0) if self.running_mode == "VIDEO" else 0.0
        if self.running_mode == "VIDEO":
            if not np.isfinite(timestamp_ms) or timestamp_ms < 0:
                return None
            backend_timestamp = int(timestamp_ms)
            if self._last_video_timestamp_ms is not None and backend_timestamp <= self._last_video_timestamp_ms:
                return None
        frame = np.asarray(image)
        if frame.ndim not in (2, 3):
            raise ValueError("image must be a grayscale or color image")
        if frame.ndim == 3 and frame.shape[2] == 4:
            code = cv2.COLOR_BGRA2RGB if self.color_order == "BGR" else cv2.COLOR_RGBA2RGB
            frame = cv2.cvtColor(frame, code)
        if frame.ndim == 3 and frame.shape[2] not in (3, 4):
            raise ValueError("color image must have three or four channels")
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            rgb = frame
        elif self.color_order == "BGR":
            if self.reuse_rgb_buffer and frame.dtype == np.uint8:
                if self._rgb_buffer is None or self._rgb_buffer.shape != frame.shape:
                    self._rgb_buffer = np.empty(frame.shape, dtype=np.uint8)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=self._rgb_buffer)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            rgb = frame
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        import mediapipe as mp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        started = time.perf_counter()
        if self.running_mode == "VIDEO":
            result = self._landmarker.detect_for_video(mp_image, backend_timestamp)
            self._last_video_timestamp_ms = backend_timestamp
        else:
            result = self._landmarker.detect(mp_image)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if profile_started is not None:
            self.last_stage_ms = ((started - profile_started) * 1000.0, latency_ms)
        poses = getattr(result, "pose_landmarks", None) or []
        if not poses:
            self._tracker.reset()
            if self._filter is not None:
                self._filter.reset()
            return None
        boxes = [landmarks_to_bbox(pose) for pose in poses]
        valid = [index for index, box in enumerate(boxes) if box is not None]
        if not valid:
            return None
        selected = self._tracker.select([boxes[index] for index in valid])
        if selected is None:
            return None
        frame_dict = map_mediapipe_to_coco17(poses[valid[selected]], frame_index=frame_index,
            timestamp_ms=timestamp_ms, latency_ms=latency_ms, extractor_backend="mediapipe_tasks")
        filtered = self._filter.filter_pose_frame(frame_dict) if self._filter is not None else frame_dict
        return PoseFrameCOCO17(filtered)

    def process_image(self, image: np.ndarray, frame_index: int = 0) -> dict[str, Any] | None:
        if self.running_mode != "IMAGE":
            raise RuntimeError("process_image requires running_mode='IMAGE'")
        return self.process_frame(image, frame_index=frame_index, timestamp_ms=0.0)

    def process_video(self, image: np.ndarray, frame_index: int,
                      timestamp_ms: float | None = None) -> dict[str, Any] | None:
        if self.running_mode != "VIDEO":
            raise RuntimeError("process_video requires running_mode='VIDEO'")
        return self.process_frame(image, frame_index=frame_index, timestamp_ms=timestamp_ms)

    def close(self) -> None:
        if not self._closed:
            self._landmarker.close()
            self._closed = True

    def __enter__(self) -> "MediaPipeTasksRunner":
        if self._closed:
            raise RuntimeError("MediaPipeTasksRunner is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


