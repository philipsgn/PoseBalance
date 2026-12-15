"""Laptop-side parity, end-to-end frame timing, and 40-degree lockout audit."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tab3_coach.exercise_fsm import ExerciseCoach
from src.tab3_coach.ft1_checkpoint_onnx import Ft1CheckpointOnnx
from src.tab3_coach.safety_guardrails import evaluate_cobb_safety


def options(ort):
    value = ort.SessionOptions()
    value.intra_op_num_threads = 4
    value.inter_op_num_threads = 1
    value.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    value.add_session_config_entry("session.intra_op.allow_spinning", "0")
    value.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return value


def timing_summary(times):
    return {"median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)), "max_ms": float(np.max(times))}


def run(model_dir: Path, geometry_path: Path, cache_path: Path, dimensions_path: Path,
        output: Path, repeats: int = 3, frames: int = 300):
    import onnxruntime as ort

    export = json.loads((model_dir / "export_report.json").read_text(encoding="utf-8"))
    if export.get("deployment_seed") != 42 or export.get("outer_rescored") is not False:
        raise ValueError("Unexpected export identity or outer-score state")
    probe = np.load(model_dir / "parity_probe.npz", allow_pickle=False)
    session_opts = options(ort)
    residual = ort.InferenceSession(str(model_dir / "tab3_ft1_residual.onnx"), sess_options=session_opts,
                                    providers=["CPUExecutionProvider"])
    ref = np.asarray(probe["expected"], dtype=np.float32)
    got = residual.run(["residual_deg"], {"input": probe["input"]})[0]
    parity = float(np.max(np.abs(ref - got)))
    if not np.isfinite(got).all() or parity > 1e-4:
        raise ValueError(f"Laptop ONNX parity failed: {parity}")

    dimensions = json.loads(dimensions_path.read_text(encoding="utf-8"))["dimensions"]
    key = next(k for k in sorted(dimensions) if k.endswith("/c17"))
    video = key.split("/")[0]
    with ZipFile(cache_path) as archive:
        with np.load(BytesIO(archive.read(f"{video}-c17.npz")), allow_pickle=False) as item:
            poses = item["coco17"].astype(np.float32)
    if len(poses) < frames:
        raise ValueError("Selected verified Gate-B view is shorter than the timing sample")
    width_height = dimensions[key]["width_height"]

    sessions = []
    for repeat in range(repeats):
        geom = ort.InferenceSession(str(geometry_path), sess_options=options(ort),
                                    providers=["CPUExecutionProvider"])
        residual_session = ort.InferenceSession(str(model_dir / "tab3_ft1_residual.onnx"),
                                                sess_options=options(ort),
                                                providers=["CPUExecutionProvider"])
        adapter = Ft1CheckpointOnnx(geom, residual_session, 1, width_height)
        coach = ExerciseCoach(1, cobb_deg=39.999)
        for pose in poses[:60]:
            _, calibrated = adapter.step(pose)
            coach.update(calibrated)
        adapter.reset()
        model_times = np.empty(frames, dtype=np.float64)
        frame_times = np.empty(frames, dtype=np.float64)
        for i in range(frames):
            start = time.perf_counter_ns()
            _, calibrated = adapter.step(poses[i])
            model_times[i] = (time.perf_counter_ns() - start) / 1e6
            coach.update(calibrated)
            frame_times[i] = (time.perf_counter_ns() - start) / 1e6
        sessions.append({"repeat": repeat + 1, "frames": frames,
                         "calibrator_geometry_plus_residual": timing_summary(model_times),
                         "COCO17_to_FSM_stage": timing_summary(frame_times)})

    boundary = {}
    for degree in (24.999, 25.0, 39.999, 40.0):
        state = evaluate_cobb_safety(degree)
        boundary[str(degree)] = state
    locked_coach = ExerciseCoach(6, cobb_deg=40.0)
    pattern = np.asarray([[165, 165, 40, 40, 165, 165, k, k, 15]
                          for k in (170, 125, 88, 130, 170)], dtype=np.float32)
    for angles in pattern:
        locked_result = locked_coach.update(angles)
    if not locked_result["exercise_locked"] or locked_result["total_reps"] != 0:
        raise ValueError("40-degree Cobb lockout did not block exercise coaching")
    if not boundary["40.0"]["exercise_locked"] or boundary["39.999"]["exercise_locked"]:
        raise ValueError("Cobb safety boundary drifted")

    report = {"status": "PASS", "model": "FT-1 fixed three-checkpoint policy + full-cohort Residual MLP seed 42",
              "ort_version": ort.__version__, "cpu_threads": 4,
              "parity_max_abs_deg": parity, "parity_limit_deg": 1e-4,
              "frame_path": "Gate-B COCO-17 -> geometry ONNX -> causal residual ONNX -> ExerciseCoach FSM",
              "latency_repeats": sessions,
              "latency_gate": {"calibrator_geometry_plus_residual_p95_ms_lt": 2.0,
                               "webcam_pass1_full_gate_measured_here": False},
              "latency_all_repeats_pass": all(
                  x["calibrator_geometry_plus_residual"]["p95_ms"] < 2.0 for x in sessions),
              "safety_boundaries": boundary, "locked_coach_total_reps": locked_result["total_reps"],
              "outer_rescored": False, "webcam_ui_included": False}
    report["status"] = "PASS" if report["latency_all_repeats_pass"] else "FAIL"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] != "PASS":
        raise SystemExit(2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--dimensions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    run(args.model_dir, args.geometry, args.cache, args.dimensions, args.output,
        repeats=args.repeats, frames=args.frames)
