"""Replay existing inputs on a laptop without recording anyone."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from collections import Counter
from time import perf_counter_ns
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_gate_b_rtmpose import ZIP, choose_slices, memory, resized
from scripts.audit_tab2_local import benchmark as profile_xray
from src.core_vision.mediapipe_coco17 import COCO17_NAMES
from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner
from src.tab1_gait.gait_preprocessor import pose_frames_to_array, preprocess_gait_sequence
from src.tab1_gait.gait_inference import GaitClassifierOnnx
from src.tab2_xray.landmark_inference import XRayLandmarkOnnx
from src.tab2_xray.runtime import analyze_upload
from src.tab3_coach import (
    AngleCalibratorOnnx, ExerciseCoach, coco17_joint_confidences_to_angles9, compute_angles_coco17,
)

NB2 = ROOT / "results/2026-12-12/nb2/PoseBalance/models/tab1_gait.onnx"
NB4 = ROOT / "results/2026-12-12/nb4/PoseBalance/models/tab3_angle_calib.onnx"
HRNET = ROOT / "results/2026-12-12/nb3/PoseBalance/models/tab2_xray_68lm.onnx"


def session(path, **kwargs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, **kwargs)


def time_summary(samples):
    return {"n": len(samples), "mean_ms": float(np.mean(samples)), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95))}


def video_replay(tab):
    gait = tab == "gait"
    stages = ("feature_prep_per_clip", "onnx_and_policy_per_clip", "file_to_result_per_clip") if gait else (
        "angles_and_confidence", "calibrator", "coach")
    samples = {key: [] for key in ("decode", "resize", "pose_and_filter", "frame_total", *stages)}
    cases = []
    if gait:
        runner = GaitClassifierOnnx(NB2, inference_session_cls=session, backbone_candidate="ST-GCN-lite")
        providers = runner.session.get_providers()
    else:
        onnx = session(NB4, providers=["CPUExecutionProvider"])
        calibrator = AngleCalibratorOnnx(NB4, session=onnx, allow_passthrough=False)
        providers = onnx.get_providers()
    scratch = ROOT / ".pytest_cache"
    scratch.mkdir(exist_ok=True)
    with ZipFile(ZIP) as archive, tempfile.TemporaryDirectory(dir=scratch) as work:
        for case, name, row in choose_slices():
            path = Path(work) / "replay.mp4"
            with archive.open(name) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target)
            with MediaPipeTasksRunner(model_variant="full", running_mode="VIDEO", num_poses=1) as pose:
                video = cv2.VideoCapture(str(path))
                fps = video.get(cv2.CAP_PROP_FPS)
                if not np.isfinite(fps) or fps <= 0:
                    video.release()
                    raise ValueError(f"Unreadable video or FPS for replay case {case}")
                if not gait:
                    exercise = int(row["exercise_id"])
                    calibrator.reset()
                    coach = ExerciseCoach(exercise)
                observations, corrections = [], []
                image_size = None
                started = perf_counter_ns()
                try:
                    for i in range(160):
                        t0 = perf_counter_ns()
                        ok, image = video.read()
                        if not ok:
                            break
                        t1 = perf_counter_ns()
                        img = resized(image, 640)
                        t2 = perf_counter_ns()
                        dims = img.shape[1], img.shape[0]
                        if image_size is None:
                            image_size = dims
                        elif dims != image_size:
                            raise ValueError(f"Frame size changed in {case}")
                        frame = pose.process_frame(img, i, (i + 1) * 1000 / fps)
                        t3 = perf_counter_ns()
                        observations.append(frame)
                        if not gait and frame is not None:
                            joints = pose_frames_to_array([frame])
                            angles = compute_angles_coco17(joints)[0]
                            confidence = coco17_joint_confidences_to_angles9(joints[0])
                            t4 = perf_counter_ns()
                            calibrated, meta = calibrator.predict_step(angles, confidence, exercise_id=exercise)
                            t5 = perf_counter_ns()
                            coaching = coach.update(calibrated)
                            t6 = perf_counter_ns()
                            corrections.append((calibrated, meta, coaching))
                            if i >= 10:
                                for key, delta in zip(stages, (t4-t3, t5-t4, t6-t5)):
                                    samples[key].append(delta / 1e6)
                        else:
                            t6 = t3
                        if i >= 10:
                            for key, delta in zip(("decode", "resize", "pose_and_filter", "frame_total"),
                                                  (t1-t0, t2-t1, t3-t2, t6-t0)):
                                samples[key].append(delta / 1e6)
                finally:
                    video.release()
                frames = [frame for frame in observations if frame is not None]
                if not frames:
                    raise ValueError(f"No pose detected for replay case {case}")
                case_result = {"case": case, "frames": len(observations), "detect_frames": len(frames), "fps": fps,
                               "image_size": image_size}
                if gait:
                    t0 = perf_counter_ns()
                    sk, pav = preprocess_gait_sequence([f or {"keypoints": []} for f in observations], image_size=image_size)
                    t1 = perf_counter_ns()
                    result = runner.predict(sk, pav)
                    t2 = perf_counter_ns()
                    for key, delta in zip(stages, (t1-t0, t2-t1, t2-started)):
                        samples[key].append(delta / 1e6)
                    case_result["classifier_policy_accepts"] = result["selective_prediction"]["accepted"]
                    if sk.shape != (3, 120, 17) or not np.isfinite(list(result["probabilities"].values())).all():
                        raise ValueError(f"Invalid gait input/probabilities for {case}")
                else:
                    for calibrated, meta, state in corrections:
                        if (meta["passthrough"] or meta["axial_rotation_predicted"] or not np.isfinite(calibrated).all()
                                or state["total_reps"] != state["correct_reps"] + state["wrong_reps"]):
                            raise ValueError(f"Invalid calibrated coaching state for {case}")
                    case_result.update(calibrated_frames=len(corrections), passthrough_frames=0,
                                       counted_reps=corrections[-1][2]["total_reps"],
                                       max_residual_deg=max(float(np.abs(meta["residual_deg"]).max())
                                                            for _, meta, _ in corrections))
                for i, frame in enumerate(observations):
                    if frame is None:
                        continue
                    keys = frame["keypoints"]
                    values = np.array([[k["x_norm"], k["y_norm"], k["confidence"]] for k in keys])
                    expected_timestamp = (i + 1) * 1000 / fps
                    if (frame["schema"] != "PoseFrameCOCO17" or tuple(k["name"] for k in keys) != COCO17_NAMES
                            or not np.isfinite(values).all() or not np.all((0 <= values[:, 2]) & (values[:, 2] <= 1))
                            or frame["frame_index"] != i or abs(frame["timestamp_ms"] - expected_timestamp) > .001):
                        raise ValueError(f"Invalid pose frame contract for {case} at {i}")
                cases.append(case_result)
    with MediaPipeTasksRunner(model_variant="full", running_mode="VIDEO", num_poses=1) as pose:
        no_pose = pose.process_frame(np.zeros((360, 640, 3), np.uint8), 0, 0.0) is None
    if not no_pose:
        raise ValueError("Expected the blank-frame fixture to produce no pose")
    return {"scope": "Offline REHAB24-6 file replay; no live webcam, web/UI or accuracy evidence",
            "model_sha256": hashlib.sha256((NB2 if gait else NB4).read_bytes()).hexdigest(),
            "providers": providers, "blank_frame_has_no_pose": no_pose,
            "warmup_frames_per_clip": 10, "cases": cases,
            "timing": {k: time_summary(v) if v else None for k, v in samples.items()}}


def xray_replay(model_path=HRNET):
    dataset = ROOT / "dataset/AASCE"
    summary = profile_xray(model_path, dataset)
    onnx = session(model_path, providers=["CPUExecutionProvider"])
    model = XRayLandmarkOnnx(model_path, session=onnx)
    holdout = set(json.loads((ROOT / "splits/aasce_group_splits.json").read_text())["holdout_filenames"])
    files = [p for p in sorted((dataset / "train").glob("*.jpg")) if p.name not in holdout]
    chosen = [files[i] for i in np.linspace(0, len(files) - 1, 12, dtype=int)]
    for path in chosen[:3]:
        analyze_upload(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), model=model)
    accepted, rejected, overall, loads = [], [], [], []
    scopes = Counter()
    for path in chosen * 2:
        start = perf_counter_ns()
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        loaded = perf_counter_ns()
        result, _ = analyze_upload(image, model=model)
        elapsed = (perf_counter_ns() - start) / 1e6
        loads.append((loaded - start) / 1e6)
        overall.append(elapsed)
        scopes[result["film_scope_status"]] += 1
        if result["film_scope_status"] == "QUALITY_REJECTED":
            rejected.append(elapsed)
        else:
            accepted.append(elapsed)
    summary["file_to_result_runtime"] = {"all": time_summary(overall),
                                         "file_load_and_decode": time_summary(loads),
                                         "quality_accepted": time_summary(accepted) if accepted else None,
                                         "quality_rejected": time_summary(rejected) if rejected else None}
    summary["file_to_result_scope_counts"] = dict(scopes)
    summary["providers"] = onnx.get_providers()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tab", choices=("gait", "xray", "coach"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, help="X-ray export to benchmark; defaults to the archived NB3 export")
    args = p.parse_args()
    if args.model is not None and args.tab != "xray":
        p.error("--model applies to the xray replay")
    cv2.setNumThreads(4)
    case = xray_replay(args.model or HRNET) if args.tab == "xray" else video_replay(args.tab)
    case.update(peak_working_set_mib=memory(), onnx_threads=4, opencv_threads=4,
                processor=platform.processor(), logical_cpus=os.cpu_count(), ort_version=ort.__version__)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(case, handle, indent=2, allow_nan=False)
    print(json.dumps(case, indent=2))


if __name__ == "__main__":
    main()
