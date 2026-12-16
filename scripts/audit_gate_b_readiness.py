"""Recheck locked MediaPipe configurations on four existing REHAB24-6 slices."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_gate_b_rtmpose import ZIP, choose_slices, memory
from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner
from src.core_vision.video_io import open_video_file, resize_for_pose

CONFIGS = (("full_p1", "full", 1), ("lite_p1", "lite", 1), ("full_p2", "full", 2))
TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
SAMPLE_FRAMES = tuple(range(19, 160, 15))


def timing(values):
    return {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


class LaptopCpuProbe:
    """Read machine and process CPU increments around each scored frame."""

    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._get_system_times = kernel.GetSystemTimes
        self._get_system_times.argtypes = [ctypes.POINTER(wintypes.FILETIME)] * 3
        self._get_system_times.restype = wintypes.BOOL
        self._stats = [wintypes.FILETIME() for _ in range(3)]

    def sample(self):
        if not self._get_system_times(*(ctypes.byref(value) for value in self._stats)):
            raise ctypes.WinError(ctypes.get_last_error())
        idle, kernel, user = [(value.dwHighDateTime << 32) + value.dwLowDateTime for value in self._stats]
        return process_time(), idle * 1e-7, (kernel + user) * 1e-7

    @staticmethod
    def increment(start, end):
        process, idle, capacity = [b - a for a, b in zip(start, end)]
        return {"process_cpu_ms": process * 1e3, "system_idle_ms": idle * 1e3,
                "system_capacity_ms": capacity * 1e3,
                "other_cpu_ms_estimate": max(0.0, (capacity - idle - process) * 1e3)}


def set_benchmark_priority(above_normal):
    if not above_normal:
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    current = kernel.GetCurrentProcess
    current.restype = wintypes.HANDLE
    set_priority = kernel.SetPriorityClass
    set_priority.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    set_priority.restype = wintypes.BOOL
    if not set_priority(current(), 0x00008000):  # ABOVE_NORMAL_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())


def torso_offset(frame, reference, size):
    if frame is None:
        return None
    points = {k["name"]: k for k in frame["keypoints"]}
    xy = np.asarray([[points[k]["x_norm"], points[k]["y_norm"]] for k in TORSO]) * size
    target = reference[[7, 12, 16, 21], :2]
    length = np.linalg.norm(target[:2].mean(axis=0) - target[2:].mean(axis=0))
    return float(np.linalg.norm(xy.mean(axis=0) - target.mean(axis=0)) / length) if length > 0 else None


def movement(poses):
    observed = [np.asarray([[k["x_norm"], k["y_norm"]] for k in p["keypoints"]]) if p is not None else None
                for p in poses]
    differences = [b-a for a,b in zip(observed, observed[1:]) if a is not None and b is not None]
    return float(np.sqrt(np.mean(np.square(differences)))) if differences else None


def run_slice(path, variant, num_poses, reference, filtered=True, decoder_threads=None, predecoded=False,
              cpu_probe=None):
    video = (cv2.VideoCapture(str(path)) if decoder_threads is None else
             open_video_file(path, decoder_threads=decoder_threads))
    dims = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = video.get(cv2.CAP_PROP_FPS)
    times, poses, offsets = [], [], []
    traces = []
    try:
        frames = []
        if predecoded:
            for _ in range(160):
                ok, image = video.read()
                if not ok:
                    raise ValueError("Incomplete replay video")
                frames.append(image)
            video.release()
        with MediaPipeTasksRunner(model_variant=variant, num_poses=num_poses, enable_filter=filtered) as runner:
            for i in range(160):
                t0 = perf_counter()
                ok, image = (True, frames[i]) if predecoded else video.read()
                if not ok or fps <= 0:
                    raise ValueError("Incomplete replay video")
                t1 = perf_counter()
                img = resize_for_pose(image)
                cpu_start = cpu_probe.sample() if cpu_probe else None
                t2 = perf_counter()
                pose = runner.process_frame(img, i, (i + 1) * 1000 / fps)
                t3 = perf_counter()
                cpu_end = cpu_probe.sample() if cpu_probe else None
                if i >= 10:
                    times.append(np.diff([t0, t1, t2, t3]) * 1000)
                    poses.append(pose)
                    if cpu_probe:
                        traces.append({"frame": i, "extractor_ms": (t3-t2)*1e3,
                                       "native_call_ms": pose["latency_ms"] if pose is not None else None,
                                       **cpu_probe.increment(cpu_start, cpu_end)})
                if i in SAMPLE_FRAMES and filtered:
                    offsets.append({"frame": i, "center_error_in_torso_lengths": torso_offset(pose, reference[i], dims)})
    finally:
        video.release()
    stages = np.stack(times)
    finite = [item["center_error_in_torso_lengths"] for item in offsets if item["center_error_in_torso_lengths"] is not None]
    row = {"frames": len(poses), "detected": sum(p is not None for p in poses), "rms_frame_displacement": movement(poses),
            "timing": {name: timing(series) for name, series in zip(
                ("decode", "resize", "extractor", "file_to_pose", "resize_to_pose"),
                (*stages.T, stages.sum(axis=1), stages[:, 1:].sum(axis=1)))},
            "reference": offsets, "within_half_reference_torso": sum(value <= .5 for value in finite),
            "reference_frames_with_pose": len(finite)}
    if cpu_probe:
        row["cpu_trace"] = traces
    return row


def dropout_fixture(path):
    video = cv2.VideoCapture(str(path))
    try:
        ok, frame = video.read()
        if not ok:
            raise ValueError("Missing dropout fixture frame")
    finally:
        video.release()
    image = resize_for_pose(frame)
    blank = np.zeros_like(image)
    with MediaPipeTasksRunner(model_variant="full", num_poses=1) as runner:
        if runner.process_frame(image, 0, 0) is None:
            raise ValueError("Fixture subject was not detected before dropout")
        missing = [runner.process_frame(blank, i, i * 34) is None for i in range(1, 6)]
        ignored = runner.process_frame(image, 6, 100) is None
        reacquired = next((i for i in range(6, 16) if runner.process_frame(image, i, i * 34) is not None), None)
    return {"blank_frames_without_detection": sum(missing), "blank_frames": len(missing),
            "out_of_order_frame_ignored": ignored,
            "reacquisition_frames_after_video_resumes": reacquired - 6 if reacquired is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoder-threads", type=int)
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--predecoded", action="store_true",
                        help="Match the original Gate B timing boundary: resize and extract decoded frames.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cpu-trace", action="store_true")
    parser.add_argument("--above-normal", action="store_true", help="Diagnostic priority of this process only (Windows)")
    args = parser.parse_args()
    if args.repeats < 1 or args.opencv_threads < 1:
        parser.error("repeats and opencv-threads must be positive")
    if (args.cpu_trace or args.above_normal) and sys.platform != "win32":
        parser.error("CPU tracing and process-priority diagnostics require Windows")
    set_benchmark_priority(args.above_normal)
    cpu_probe = LaptopCpuProbe() if args.cpu_trace else None
    cv2.setNumThreads(args.opencv_threads)
    configs = CONFIGS[:1] if args.full_only else CONFIGS
    rows = []
    with TemporaryDirectory(dir=ROOT / ".pytest_cache") as temp, ZipFile(ZIP) as videos, ZipFile(ZIP.with_name("2d_joints.zip")) as refs:
        for label, filename, meta in choose_slices():
            clip = Path(temp) / "clip.mp4"
            with videos.open(filename) as source, clip.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            cam = "c18" if "Camera18" in filename else "c17"
            key = f"Ex{meta['exercise_id']}/{meta['video_id']}-{cam}-30fps.npy"
            with refs.open(key) as source:
                reference = np.load(source, allow_pickle=False)
            for repeat in range(1, args.repeats + 1):
                runs = {}
                for name, variant, num_poses in configs:
                    row = run_slice(clip, variant, num_poses, reference, decoder_threads=args.decoder_threads,
                                    predecoded=args.predecoded, cpu_probe=cpu_probe)
                    if not args.full_only:
                        row["raw_rms_frame_displacement"] = run_slice(
                            clip, variant, num_poses, reference, filtered=False,
                            decoder_threads=args.decoder_threads, predecoded=args.predecoded)["rms_frame_displacement"]
                    runs[name] = row
                rows.append({"case": label, "repeat": repeat, "runs": runs,
                             "fixture": dropout_fixture(clip) if label == "clean_camera17" and repeat == 1 else None})
    report = {"scope": "Offline video replay, 10 warmup frames per slice. Sparse torso-centre agreement is not identity ground truth.",
              "reference_threshold_torso_lengths": .5, "peak_working_set_mib": memory(),
              "opencv_threads": args.opencv_threads, "decoder_threads": args.decoder_threads,
              "predecoded": args.predecoded, "cpu_trace": args.cpu_trace,
              "process_priority": "above_normal" if args.above_normal else "inherited", "slices": rows}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(f"Measured {len(rows)} slices across {len(configs)} configurations")


if __name__ == "__main__":
    main()
