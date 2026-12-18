"""Laptop-side parity, end-to-end frame timing, and 40-degree lockout audit."""
from __future__ import annotations

import argparse
from io import BytesIO
import gc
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


def options(ort, cpu_threads: int):
    value = ort.SessionOptions()
    value.intra_op_num_threads = int(cpu_threads)
    value.inter_op_num_threads = 1
    value.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    value.add_session_config_entry("session.intra_op.allow_spinning", "0")
    value.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return value


def timing_summary(times):
    return {"median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)), "max_ms": float(np.max(times))}


def run(model_dir: Path, geometry_path: Path, cache_path: Path, dimensions_path: Path,
        output: Path, repeats: int = 3, frames: int = 300,
        thread_counts=(1, 2, 4), warmup_frames: int = 60):
    import onnxruntime as ort

    export = json.loads((model_dir / "export_report.json").read_text(encoding="utf-8"))
    if export.get("deployment_seed") != 42 or export.get("outer_rescored") is not False:
        raise ValueError("Unexpected export identity or outer-score state")
    probe = np.load(model_dir / "parity_probe.npz", allow_pickle=False)
    residual = ort.InferenceSession(str(model_dir / "tab3_ft1_residual.onnx"), sess_options=options(ort, 1),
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
    if len(poses) < max(frames, warmup_frames):
        raise ValueError("Selected verified Gate-B view is shorter than the timing sample")
    width_height = dimensions[key]["width_height"]

    sessions = []
    config_sessions = {int(count): [] for count in thread_counts}
    # Rotate thread counts by repeat to avoid confounding one count with a fixed
    # early/late position during laptop warm-up or thermal drift.
    run_order = []
    for repeat in range(repeats):
        offset = repeat % len(thread_counts)
        order = list(thread_counts[offset:]) + list(thread_counts[:offset])
        run_order.extend((repeat + 1, count) for count in order)
    for repeat, cpu_threads in run_order:
        gc.collect()
        geom = ort.InferenceSession(str(geometry_path), sess_options=options(ort, cpu_threads),
                                    providers=["CPUExecutionProvider"])
        residual_session = ort.InferenceSession(str(model_dir / "tab3_ft1_residual.onnx"),
                                                sess_options=options(ort, cpu_threads),
                                                providers=["CPUExecutionProvider"])
        adapter = Ft1CheckpointOnnx(geom, residual_session, 1, width_height)
        coach = ExerciseCoach(1, cobb_deg=39.999)
        for pose in poses[:warmup_frames]:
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
        sample = {"repeat": repeat, "cpu_threads": int(cpu_threads), "warmup_frames": warmup_frames,
                  "frames": frames,
                  "calibrator_geometry_plus_residual": timing_summary(model_times),
                  "COCO17_to_FSM_stage": timing_summary(frame_times)}
        config_sessions[int(cpu_threads)].append(sample)
        sessions.append(sample)
        del adapter, coach, geom, residual_session
        gc.collect()

    boundary = {}
    for degree in (19.999, 20.0, 39.999, 40.0):
        state = evaluate_cobb_safety(degree)
        boundary[str(degree)] = state
    pattern = np.asarray([[165, 165, 40, 40, 165, 165, k, k, 15]
                          for k in (170, 125, 88, 130, 170)], dtype=np.float32)
    advisory_coach = ExerciseCoach(6, cobb_deg=40.0)
    for angles in pattern:
        advisory_result = advisory_coach.update(angles)
    if advisory_result["exercise_locked"] or advisory_result["safety_tier"] != "SPECIALIST_REFERRAL_ADVISORY":
        raise ValueError("Cobb >= 20 must use neutral SPECIALIST_REFERRAL_ADVISORY without exercise_locked")
    blocked_coach = ExerciseCoach(6, film_scope_status="CHEST_INCOMPLETE")
    for angles in pattern:
        blocked_result = blocked_coach.update(angles)
    if not blocked_result["forward_blocked"] or blocked_result["total_reps"] != 0:
        raise ValueError("CHEST_INCOMPLETE film scope gate did not block exercise coaching")
    if (boundary["19.999"]["acknowledgement_required"] or not boundary["20.0"]["acknowledgement_required"]
            or boundary["40.0"]["exercise_locked"]
            or boundary["40.0"]["safety_tier"] != "SPECIALIST_REFERRAL_ADVISORY"):
        raise ValueError("Cobb safety boundary drifted")

    config_summary = {}
    for cpu_threads, rows in config_sessions.items():
        p95 = [row["calibrator_geometry_plus_residual"]["p95_ms"] for row in rows]
        config_summary[str(cpu_threads)] = {
            "repeat_p95_ms": p95,
            "all_repeats_pass_lt_2ms": len(rows) == repeats and all(value < 2.0 for value in p95),
            "max_repeat_p95_ms": max(p95),
        }
    passing = [int(key) for key, value in config_summary.items() if value["all_repeats_pass_lt_2ms"]]
    selected_threads = min(passing, key=lambda count: config_summary[str(count)]["max_repeat_p95_ms"]) if passing else None
    report = {"status": "PASS", "model": "FT-1 fixed three-checkpoint policy + full-cohort Residual MLP seed 42",
              "ort_version": ort.__version__, "cpu_threads_tested": list(map(int, thread_counts)),
              "parity_max_abs_deg": parity, "parity_limit_deg": 1e-4,
              "frame_path": "Gate-B COCO-17 -> geometry ONNX -> causal residual ONNX -> ExerciseCoach FSM",
              "warmup_frames_per_session": warmup_frames, "frames_per_session": frames,
              "latency_repeats": sessions, "thread_comparison": config_summary,
              "selected_threads_meeting_all_three_runs": selected_threads,
              "latency_gate": {"calibrator_geometry_plus_residual_p95_ms_lt": 2.0,
                               "webcam_pass1_full_gate_measured_here": False},
              "latency_all_repeats_pass": selected_threads is not None,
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
    parser.add_argument("--warmup-frames", type=int, default=60)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    run(args.model_dir, args.geometry, args.cache, args.dimensions, args.output,
        repeats=args.repeats, frames=args.frames, thread_counts=tuple(args.threads),
        warmup_frames=args.warmup_frames)
