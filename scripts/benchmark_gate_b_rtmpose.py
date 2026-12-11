"""Four-slice CPU Gate B comparison (Pass 1 vs Pass 2); no model downloads."""

from __future__ import annotations

import ctypes
import csv
import gc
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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "dataset" / "REHAB24-6" / "videos.zip"
CSV = ROOT / "dataset" / "REHAB24-6" / "Segmentation.csv"
OUT = ROOT / "splits" / "gate_b_comparison.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core_vision import MediaPipeTasksRunner, RTMPoseOnnxRunner


class _PMC(ctypes.Structure):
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


def memory() -> float | None:
    """Return peak working set RSS in MiB on Windows."""
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PMC),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / 1048576, 2)
    except OSError:
        pass
    return None


def choose_slices() -> list[tuple[str, str, dict[str, str]]]:
    """Select 4 distinct REHAB24-6 clips (clean, transposed, extra person, low light)."""
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    with zipfile.ZipFile(ZIP) as archive:
        available = set(archive.namelist())

    def entry(row: dict[str, str], camera: int = 17) -> str:
        prefix = f"Ex{int(row['exercise_id'])}/{row['video_id']}-Camera{camera}-30fps"
        return prefix + ("-transposed.mp4" if camera == 18 else ".mp4")

    clean = next(
        r
        for r in rows
        if r["exercise_id"] == "1"
        and r["lights_on"] == "1"
        and r["extra_person_in_cam17"] == "0"
        and entry(r, 17) in available
    )
    transposed_row = next(r for r in rows if r["video_id"] == "PM_000" and r["exercise_id"] == "1")
    used_videos = {clean["video_id"], transposed_row["video_id"]}

    extra = next(
        r
        for r in rows
        if r["extra_person_in_cam17"] == "3"
        and r["video_id"] not in used_videos
        and entry(r, 17) in available
        and r["exercise_id"] == "1"
    )
    used_videos.add(extra["video_id"])

    dark = next(
        r
        for r in rows
        if r["lights_on"] == "0"
        and r["video_id"] not in used_videos
        and entry(r, 17) in available
        and r["exercise_id"] == "1"
    )

    return [
        ("clean_camera17", entry(clean, 17), clean),
        ("transposed_camera18", entry(transposed_row, 18), transposed_row),
        ("extra_person_camera17", entry(extra, 17), extra),
        ("lights_off_camera17", entry(dark, 17), dark),
    ]


def load_frames(name: str, count: int = 65) -> list[np.ndarray]:
    """Read up to `count` consecutive 30fps frames sequentially without seeking."""
    with zipfile.ZipFile(ZIP) as z:
        data = z.read(name)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as t:
        t.write(data)
        path = Path(t.name)
    frames: list[np.ndarray] = []
    try:
        cap = cv2.VideoCapture(str(path))
        while len(frames) < count:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    finally:
        path.unlink(missing_ok=True)
    return frames


def resized(frame: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Resize preserving aspect ratio so max(height, width) <= max_side."""
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame
    scale = max_side / float(longest)
    return cv2.resize(frame, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))))


def jitter(frames: list[dict[str, Any]]) -> float | None:
    """Compute frame-to-frame normalized RMS coordinate displacement."""
    if len(frames) < 2:
        return None
    arr = np.array(
        [[[kp["x_norm"], kp["y_norm"]] for kp in f["keypoints"]] for f in frames],
        dtype=float,
    )
    return round(float(np.sqrt(np.mean(np.diff(arr, axis=0) ** 2))), 6)


def summarize(
    name: str,
    frames: list[np.ndarray],
    runner_factory: Any,
    raw_factory: Any,
    model_name: str,
    warmup: int = 5,
) -> dict[str, Any]:
    """Measure per-slice latency, detection rate, and raw-vs-filtered 30fps jitter."""
    run = runner_factory()
    times: list[float] = []
    poses: list[dict[str, Any] | None] = []
    rss0 = memory()
    try:
        for i, img in enumerate(frames):
            t0 = time.perf_counter()
            pose = run.process_frame(resized(img, 640), i, (i + 1) * 1000.0 / 30.0)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                times.append(elapsed)
                poses.append(pose)
    finally:
        run.close()

    valid = [p for p in poses if p is not None]
    detected = len(valid) / max(1, len(times))
    filtered_jit = jitter(valid)

    raw_runner = raw_factory()
    raw_poses: list[dict[str, Any] | None] = []
    try:
        for i, img in enumerate(frames):
            pose = raw_runner.process_frame(resized(img, 640), i, (i + 1) * 1000.0 / 30.0)
            if i >= warmup:
                raw_poses.append(pose)
    finally:
        raw_runner.close()

    raw_jit = jitter([p for p in raw_poses if p is not None])
    mean = statistics.mean(times) if times else None
    med = statistics.median(times) if times else None
    p95 = float(np.percentile(times, 95)) if times else None
    return {
        "slice": name,
        "model": model_name,
        "warmup_frames": warmup,
        "measured_frames": len(times),
        "detected_frames": len(valid),
        "detection_rate": round(detected, 4),
        "mean_ms": round(mean, 3) if mean is not None else None,
        "median_ms": round(med, 3) if med is not None else None,
        "p95_ms": round(p95, 3) if p95 is not None else None,
        "fps": round(1000.0 / mean, 3) if mean else None,
        "rms_jitter_raw": raw_jit,
        "rms_jitter_filtered": filtered_jit,
        "peak_rss_mb": memory() or rss0,
        "rubric": {
            "median_lt_35": bool(med is not None and med < 35.0),
            "mean_lt_35": bool(mean is not None and mean < 35.0),
            "p95_lt_45": bool(p95 is not None and p95 < 45.0),
            "detection_rate_gte_095": detected >= 0.95,
        },
    }


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate slice results conservatively across all 4 benchmark clips."""
    vals = [r for r in runs if r["mean_ms"] is not None]
    if not vals:
        return {
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "fps": None,
            "detection_rate": None,
            "rms_jitter_raw": None,
            "rms_jitter_filtered": None,
            "rubric_pass": False,
        }
    ms = [r["mean_ms"] for r in vals]
    detected = statistics.mean(r["detection_rate"] for r in vals)
    mean = statistics.mean(ms)
    med = statistics.median([r["median_ms"] for r in vals])
    p95 = max(r["p95_ms"] for r in vals)
    raw_vals = [r["rms_jitter_raw"] for r in vals if r["rms_jitter_raw"] is not None]
    filt_vals = [r["rms_jitter_filtered"] for r in vals if r["rms_jitter_filtered"] is not None]
    return {
        "mean_ms": round(mean, 3),
        "median_ms": round(med, 3),
        "p95_ms": round(p95, 3),
        "fps": round(1000.0 / mean, 3),
        "detection_rate": round(detected, 4),
        "rms_jitter_raw": round(statistics.mean(raw_vals), 6) if raw_vals else None,
        "rms_jitter_filtered": round(statistics.mean(filt_vals), 6) if filt_vals else None,
        "rubric_pass": bool(med < 35.0 and mean < 35.0 and p95 < 45.0 and detected >= 0.95),
    }


def main() -> None:
    slices = choose_slices()
    models = sorted((ROOT / "models/rtmpose").glob("*.onnx")) if (ROOT / "models/rtmpose").exists() else []
    configs = [
        ("mediapipe_lite_max640_p1", "lite", 1),
        ("mediapipe_full_max640_p1", "full", 1),
        ("mediapipe_full_max640_p2", "full", 2),
    ]
    payload: dict[str, Any] = {
        "status": "MEASURED",
        "sampling_protocol": "consecutive_65_frames_from_0_drop_5_warmup_max_side_640",
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "mediapipe_version": mp.__version__,
            "onnxruntime_version": None,
            "peak_rss_mb": memory(),
        },
        "slices": [],
        "runs": {key: {"per_slice": []} for key, _, _ in configs},
        "rtmpose_status": "UNVERIFIED_STOP_CONDITION_NO_WEIGHTS" if not models else "MEASURED",
        "rtmpose_models": [str(p.relative_to(ROOT)) for p in models],
    }

    rtmpose_configs: list[tuple[str, Path, Path | None, int]] = []
    if models:
        import onnxruntime as ort

        payload["environment"]["onnxruntime_version"] = ort.__version__
        det_path = next((p for p in models if "det" in p.name.lower()), None)
        pose_t = ROOT / "models/rtmpose/pose_rtmpose_t.onnx"
        pose_s = ROOT / "models/rtmpose/pose_rtmpose_s.onnx"
        if pose_t.is_file():
            rtmpose_configs.extend([
                ("rtmpose_t_det_k1", pose_t, det_path, 1),
                ("rtmpose_t_det_k5", pose_t, det_path, 5),
            ])
        if pose_s.is_file():
            rtmpose_configs.extend([
                ("rtmpose_s_det_k1", pose_s, det_path, 1),
                ("rtmpose_s_det_k5", pose_s, det_path, 5),
            ])
        if not rtmpose_configs:
            fallback_pose = next((p for p in models if p != det_path), models[0])
            rtmpose_configs.append(("rtmpose_onnx", fallback_pose, det_path, 1))
        for rkey, _, _, _ in rtmpose_configs:
            payload["runs"][rkey] = {"per_slice": []}

    for label, video, row in slices:
        frames = load_frames(video, count=65)
        h0, w0 = frames[0].shape[:2] if frames else (0, 0)
        h1, w1 = resized(frames[0], 640).shape[:2] if frames else (0, 0)
        payload["slices"].append(
            {
                "name": label,
                "video": video,
                "native_wh": [int(w0), int(h0)],
                "resized_wh": [int(w1), int(h1)],
                "segmentation_row": {
                    "video_id": row["video_id"],
                    "person_id": row["person_id"],
                    "exercise_id": row["exercise_id"],
                    "extra_person_in_cam17": int(row["extra_person_in_cam17"]),
                    "lights_on": int(row["lights_on"]),
                },
            }
        )
        for key, variant, num_poses in configs:
            model = ROOT / f"models/mediapipe/pose_landmarker_{variant}.task"
            payload["runs"][key]["per_slice"].append(
                summarize(
                    label,
                    frames,
                    lambda m=model, v=variant, n=num_poses: MediaPipeTasksRunner(
                        m, model_variant=v, running_mode="VIDEO", num_poses=n
                    ),
                    lambda m=model, v=variant, n=num_poses: MediaPipeTasksRunner(
                        m, model_variant=v, running_mode="VIDEO", num_poses=n, enable_filter=False
                    ),
                    key,
                )
            )
        for rkey, rpose, rdet, det_k in rtmpose_configs:
            payload["runs"][rkey]["per_slice"].append(
                summarize(
                    label,
                    frames,
                    lambda p=rpose, d=rdet, k=det_k: RTMPoseOnnxRunner(p, d, detect_every_k=k),
                    lambda p=rpose, d=rdet, k=det_k: RTMPoseOnnxRunner(p, d, detect_every_k=k, enable_filter=False),
                    rkey,
                )
            )
        del frames
        gc.collect()

    for key in list(payload["runs"]):
        payload["runs"][key]["aggregate"] = aggregate(payload["runs"][key]["per_slice"])

    payload["environment"]["peak_rss_mb"] = memory()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
