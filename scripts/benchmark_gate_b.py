"""Real office laptop CPU probe for Gate B (MediaPipe Tasks Lite vs Full + COCO-17 + One-Euro)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import zipfile
from ctypes import wintypes
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core_vision.mediapipe_coco17 import map_mediapipe_to_coco17
from src.core_vision.one_euro import ConfidenceWeightedPoseFilter

REHAB_VIDEOS_ZIP = ROOT / "dataset" / "REHAB24-6" / "videos.zip"
SAMPLE_VIDEO_ENTRY = "Ex1/PM_000-Camera17-30fps.mp4"
MODEL_DIR = ROOT / "models" / "mediapipe"
OUT_JSON = ROOT / "splits" / "gate_b_mediapipe_probe.json"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_memory_mb() -> dict[str, float]:
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        proc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return {
                "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
                "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
            }
    except OSError:
        pass
    return {"rss_mb": -1.0, "peak_rss_mb": -1.0}


def _load_sample_frames(n_frames: int = 105) -> tuple[list[Any], tuple[int, int], float]:
    with zipfile.ZipFile(REHAB_VIDEOS_ZIP, "r") as zf:
        video_bytes = zf.read(SAMPLE_VIDEO_ENTRY)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(video_bytes)
        tmp_path = Path(tf.name)

    frames = []
    try:
        cap = cv2.VideoCapture(str(tmp_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        while len(frames) < n_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr)
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)
    return frames, (w, h), fps


def benchmark_model(
    model_name: str,
    model_path: Path,
    frames_bgr: list[Any],
    warmup: int = 5,
    resize_width: int | None = None,
) -> dict[str, Any]:
    base_options = mp_python.BaseOptions(
        model_asset_path=str(model_path),
        delegate=mp_python.BaseOptions.Delegate.CPU,
    )
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    pose_filter = ConfidenceWeightedPoseFilter()
    latencies_ms: list[float] = []
    infer_only_ms: list[float] = []
    detected = 0
    mem_before = _get_memory_mb()

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        for idx, bgr in enumerate(frames_bgr):
            t0 = time.perf_counter()
            img_in = bgr
            if resize_width is not None and bgr.shape[1] != resize_width:
                scale = resize_width / float(bgr.shape[1])
                img_in = cv2.resize(bgr, (resize_width, int(round(bgr.shape[0] * scale))))
            rgb = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round((idx + 1) * (1000.0 / 30.0)))

            t_inf0 = time.perf_counter()
            res = landmarker.detect_for_video(mp_img, ts_ms)
            t_inf1 = time.perf_counter()

            has_pose = bool(res.pose_landmarks and len(res.pose_landmarks) > 0)
            if has_pose:
                pose_frame = map_mediapipe_to_coco17(
                    res.pose_landmarks[0],
                    frame_index=idx,
                    timestamp_ms=float(ts_ms),
                    latency_ms=(t_inf1 - t0) * 1000.0,
                    extractor_backend=f"mediapipe_tasks_{model_name}",
                )
                _ = pose_filter.filter_pose_frame(pose_frame)
            t1 = time.perf_counter()

            if idx >= warmup:
                latencies_ms.append((t1 - t0) * 1000.0)
                infer_only_ms.append((t_inf1 - t_inf0) * 1000.0)
                if has_pose:
                    detected += 1

    mem_after = _get_memory_mb()
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)

    return {
        "model": model_name,
        "model_path": str(model_path.relative_to(ROOT)),
        "resize_width": resize_width,
        "measured_frames": len(latencies_ms),
        "detected_frames": detected,
        "detection_rate": round(detected / max(1, len(latencies_ms)), 4),
        "end_to_end_mean_ms": round(mean_ms, 2),
        "end_to_end_median_ms": round(median_ms, 2),
        "end_to_end_p95_ms": round(sorted_lat[p95_idx], 2),
        "infer_only_mean_ms": round(statistics.mean(infer_only_ms), 2),
        "effective_fps_mean": round(1000.0 / mean_ms, 2),
        "effective_fps_median": round(1000.0 / median_ms, 2),
        "passes_35ms_budget_median": median_ms < 35.0,
        "rss_before_mb": mem_before["rss_mb"],
        "rss_after_mb": mem_after["rss_mb"],
        "peak_rss_mb": mem_after["peak_rss_mb"],
    }


def main() -> None:
    frames, wh, fps = _load_sample_frames(n_frames=105)
    assert len(frames) >= 105, f"Expected >= 105 frames, got {len(frames)}"

    results = []
    for variant, fname in (
        ("lite", "pose_landmarker_lite.task"),
        ("full", "pose_landmarker_full.task"),
    ):
        m_path = MODEL_DIR / fname
        results.append(benchmark_model(f"{variant}_native", m_path, frames, warmup=5, resize_width=None))
        results.append(benchmark_model(f"{variant}_w640", m_path, frames, warmup=5, resize_width=640))

    payload = {
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "mediapipe_version": mp.__version__,
        },
        "source_video": SAMPLE_VIDEO_ENTRY,
        "native_resolution_wh": list(wh),
        "source_fps": fps,
        "runs": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Gate B probe to {OUT_JSON}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
