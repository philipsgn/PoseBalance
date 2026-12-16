"""Measure Tab 1 after-capture costs on existing local REHAB24-6 clips."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_laptop_replay import NB2, session, time_summary
from scripts.audit_gate_b_readiness import set_benchmark_priority
from scripts.benchmark_gate_b_rtmpose import ZIP, choose_slices, memory, resized
from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner
from src.core_vision.video_io import open_video_file
from src.tab1_gait.clip_upload import _decode_samples, score_uploaded_clip, uniform_indices
from src.tab1_gait.gait_inference import GaitClassifierOnnx
from src.tab1_gait.gait_preprocessor import preprocess_gait_sequence


def extract(path, seconds, people):
    now = perf_counter_ns
    start = now()
    video = cv2.VideoCapture(str(path))
    frames = []
    decode_ns = pose_ns = resize_ns = 0
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid clip FPS")
        total = round(seconds * fps)
        with MediaPipeTasksRunner(model_variant="full", num_poses=people) as extractor:
            for i in range(total):
                t0 = now()
                ok, image = video.read()
                t1 = now()
                if not ok:
                    raise ValueError(f"File contains fewer than {seconds} seconds")
                frame = resized(image, 640)
                t2 = now()
                frames.append(extractor.process_frame(frame, i, i * 1000 / fps))
                t3 = now()
                decode_ns += t1 - t0
                resize_ns += t2 - t1
                pose_ns += t3 - t2
    finally:
        video.release()
    extraction = {"capture_seconds_in_source": total / fps, "frame_count": total,
                  "pose_count": sum(x is not None for x in frames), "decode_ms": decode_ns / 1e6,
                  "resize_ms": resize_ns / 1e6, "pose_ms": pose_ns / 1e6,
                  "file_open_extraction_and_cleanup_ms": (now()-start) / 1e6}
    return frames, (frame.shape[1], frame.shape[0]), extraction


def output_delta(reference, candidate):
    a, b = reference["probabilities"], candidate["probabilities"]
    ar, br = reference["selective_prediction"], candidate["selective_prediction"]
    return {"argmax_changed": max(a, key=a.get) != max(b, key=b.get) if a and b else None,
            "accepted_changed": ar["accepted"] != br["accepted"],
            "decision_changed": reference["predicted_class"] != candidate["predicted_class"],
            "reason_changed": ar.get("reason") != br.get("reason"),
            "max_probability_delta": max(abs(a[k] - b[k]) for k in a) if a and b else None}


def audit_sampling(gait, rates):
    from scripts.train_tab1_cloud import CLASSES, SEQUENCE_SPLIT_PATH, index_scoliosis1k_pkls
    from sklearn.metrics import f1_score, recall_score

    ids = json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf-8"))["VALIDATION_SET"]
    lookup = index_scoliosis1k_pkls()
    labels, dense, deltas = [], [], {rate: [] for rate in rates}
    sampled = {rate: [] for rate in rates}
    for seq in ids:
        path, label = lookup[seq]
        # Local release archives already audited for the frozen split.
        with path.open("rb") as handle:
            array = np.asarray(pickle.load(handle), dtype=np.float32)
        labels.append(CLASSES.index(label))
        reference = gait.predict(*preprocess_gait_sequence(array))
        dense.append(reference)
        for rate in rates:
            # Probe the 10 s upload budget over the full stored pose sequence.
            index = list(uniform_indices(len(array), round(10 * rate)))
            prediction = gait.predict(*preprocess_gait_sequence(array[index]))
            sampled[rate].append(prediction)
            deltas[rate].append(output_delta(reference, prediction))

    def summarize(results):
        pred = [gait.CLASSES.index(max(p["probabilities"], key=p["probabilities"].get)) for p in results]
        return {"macro_f1": float(f1_score(labels, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
                "recall": dict(zip(CLASSES, recall_score(labels, pred, labels=[0, 1, 2], average=None,
                                                         zero_division=0).tolist())),
                "accepted": sum(r["selective_prediction"]["accepted"] for r in results)}

    return {"scope": "Frozen 149-sequence validation, stored ViTPose pixels, 10 s upload frame budgets. "
                     "This tests input subsampling while retaining sequence coverage.",
            "sequences": len(ids), "class_counts": dict(zip(CLASSES, np.bincount(labels, minlength=3).tolist())),
            "dense": summarize(dense), "sampled": {
                rate: {**summarize(sampled[rate]), "argmax_changed": sum(d["argmax_changed"] for d in deltas[rate]),
                       "accepted_changed": sum(d["accepted_changed"] for d in deltas[rate]),
                       "decision_changed": sum(d["decision_changed"] for d in deltas[rate]),
                       "probability_delta": {key.removesuffix("_ms"): value for key, value in
                                             time_summary([d["max_probability_delta"] for d in deltas[rate]]).items()}}
                for rate in rates}}


def compare_upload(gait, rates, repeats, decoder_threads, prefetch, durations, depths):
    cases = {"clean_camera17": 1, "extra_person_camera17": 2,
             "lights_off_camera17": 2, "transposed_camera18": 1}
    rows = []
    with TemporaryDirectory(dir=ROOT / ".pytest_cache") as temp, ZipFile(ZIP) as archive:
        for name, source, _ in choose_slices():
            path = Path(temp) / "clip.mp4"
            with archive.open(source) as src, path.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            for seconds in durations:
                people = cases[name]
                reference, stages = score_uploaded_clip(path, gait, num_poses=people, seconds=seconds)
                rows.append({"case": name, "num_poses": people, "sample_hz": None, "repeat": 1,
                             "accepted": reference["selective_prediction"]["accepted"],
                             "probabilities": reference["probabilities"],
                             "rejection_reason": reference["selective_prediction"].get("reason"), **stages})
                for rate in rates:
                    for repeat in range(1, repeats + 1):
                        # Alternate order so one queue size does not consistently run first.
                        profiles = [(threads, depth) for threads in decoder_threads for depth in depths]
                        for threads, depth in profiles if repeat % 2 else reversed(profiles):
                            prediction, stages = score_uploaded_clip(
                                path, gait, num_poses=people, seconds=seconds, sample_hz=rate,
                                prefetch=prefetch, decoder_threads=threads, prefetch_depth=depth)
                            rows.append({"case": name, "num_poses": people, "sample_hz": rate, "repeat": repeat,
                                         "decoder_threads": threads,
                                         "prefetch_depth": depth if prefetch else None,
                                         "accepted": prediction["selective_prediction"]["accepted"],
                                         "probabilities": prediction["probabilities"],
                                         "rejection_reason": prediction["selective_prediction"].get("reason"),
                                         **stages, **output_delta(reference, prediction)})
    return rows


def profile_pose_only():
    """Measure the same 60 fresh pose calls with decoding outside the timer."""
    cases = {"clean_camera17": 1, "extra_person_camera17": 2,
             "lights_off_camera17": 2, "transposed_camera18": 1}
    rows = []
    with TemporaryDirectory(dir=ROOT / ".pytest_cache") as temp, ZipFile(ZIP) as archive:
        for name, filename, _ in choose_slices():
            path = Path(temp) / "clip.mp4"
            with archive.open(filename) as src, path.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            video = open_video_file(path, decoder_threads=2)
            try:
                total = round(10 * video.get(cv2.CAP_PROP_FPS))
                frames = list(_decode_samples(video, uniform_indices(total, 60)))
            finally:
                video.release()
            for repeat in (1, 2, 3):
                start = perf_counter_ns()
                with MediaPipeTasksRunner(model_variant="full", num_poses=cases[name]) as extractor:
                    accepted = [extractor.process_frame(image, i, pts) is not None
                                for i, pts, image, _, _ in frames]
                rows.append({"case": name, "repeat": repeat, "num_poses": cases[name],
                             "pose_count": sum(accepted), "pose_only_ms": (perf_counter_ns()-start) / 1e6})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=NB2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-hz", type=float, nargs="+")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--decoder-threads", nargs="+", type=int, default=(1,))
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--prefetch-depth", nargs="+", type=int, default=(4,))
    parser.add_argument("--above-normal", action="store_true", help="Set priority on this process only (Windows)")
    parser.add_argument("--pose-only", action="store_true", help="Time the same samples with decoding outside the timer")
    parser.add_argument("--durations", nargs="+", type=int, choices=(5, 10), default=(5, 10))
    args = parser.parse_args()
    if (args.above_normal and sys.platform != "win32") or any(depth < 1 for depth in args.prefetch_depth):
        parser.error("AboveNormal requires Windows and prefetch depths must be positive")
    set_benchmark_priority(args.above_normal)
    cv2.setNumThreads(1)
    if args.pose_only:
        result = {"scope": "MediaPipe graph setup, 60 sampled pose calls and cleanup; source predecoded and resized",
                  "process_priority": "above_normal" if args.above_normal else "inherited",
                  "cases": profile_pose_only()}
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        return
    if args.sample_hz:
        if (args.repeats < 1 or any(threads < 1 for threads in args.decoder_threads) or
                not all(np.isfinite(rate) and rate >= .2 for rate in args.sample_hz)):
            parser.error("repeats and decoder-threads must be positive; sampling rates must be finite and >= 0.2 Hz")
        with GaitClassifierOnnx(args.model, inference_session_cls=session, backbone_candidate="ST-GCN-lite") as gait:
            report = {"scope": "File-ready CPU replay using existing exercise video fixtures and preloaded ONNX. "
                               "Timing includes fresh decoder and MediaPipe instances for each clip.",
                      "onnx_threads": 4, "opencv_threads": 1, "sampled_decoder_threads": args.decoder_threads,
                      "sampled_prefetch": args.prefetch, "prefetch_depths": args.prefetch_depth,
                      "process_priority": "above_normal" if args.above_normal else "inherited",
                      "dense_decoder_threads": 1, "dense_prefetch": False,
                      "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
                      "validation": audit_sampling(gait, args.sample_hz)}
            if not args.validation_only:
                report["cases"] = compare_upload(gait, args.sample_hz, args.repeats,
                                                 args.decoder_threads, args.prefetch, args.durations,
                                                 args.prefetch_depth)
            report["peak_working_set_mib"] = memory()
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        return
    if args.validation_only:
        parser.error("--validation-only requires --sample-hz")
    cases = {"clean_camera17": 1, "extra_person_camera17": 2}
    rows = []
    with (TemporaryDirectory(dir=ROOT / ".pytest_cache") as temp, ZipFile(ZIP) as archive,
          GaitClassifierOnnx(args.model, inference_session_cls=session, backbone_candidate="ST-GCN-lite") as gait):
        for name, source, _ in choose_slices():
            if name not in cases:
                continue
            path = Path(temp) / "clip.mp4"
            with archive.open(source) as src, path.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            for seconds in (5, 10):
                start = perf_counter_ns()
                poses, size, stages = extract(path, seconds, cases[name])
                reference = gait.predict_clip(poses, image_size=size)
                cold_total = (perf_counter_ns()-start) / 1e6
                if reference["selective_prediction"].get("reason"):
                    raise ValueError(f"Invalid pose fixture for {name}")
                repeated = []
                for _ in range(20):
                    tick = perf_counter_ns()
                    reused = gait.predict_clip(poses, image_size=size)
                    repeated.append((perf_counter_ns()-tick) / 1e6)
                    if reused != reference:
                        raise ValueError("Identical captured poses changed the classifier output")
                rows.append({"case": name, "num_poses": cases[name], **stages,
                             "file_ready_to_result_ms": cold_total, "cached_poses_to_result": time_summary(repeated),
                             "identical_cached_result": True,
                             "retained_by_classifier": reference["selective_prediction"]["accepted"]})
    report = {"scope": "Existing files, 1 measurement per condition for cold path; cached poses simulate extracted live input, not webcam throughput",
              "onnx_threads": 4, "opencv_threads": 1, "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "cases": rows, "peak_working_set_mib": memory()}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Benchmarked {len(rows)} post-capture conditions")


if __name__ == "__main__":
    main()
