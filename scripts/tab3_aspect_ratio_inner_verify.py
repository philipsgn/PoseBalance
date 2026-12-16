"""Audit integrated FT-1 shift, held-inner scores and laptop ONNX execution."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_aspect_ratio_outer import CACHE, FROZEN, RESULTS, digest, inference, load_protocol
from scripts.tab3_aspect_ratio_validation import angle_inputs
from scripts.tab3_lunge_validation import f1_summary, fit_jobs, validate_plan
from scripts.tab3_multiview_validation import paired_inner_rows, summarize_inner_comparison
from scripts.train_tab3_cloud import SPLITS, build_model
from src.tab3_coach.angles_2d import ANGLE_NAMES
from src.tab3_coach.calibrator import build_calibrator_window, coco17_joint_confidences_to_angles9

ROOT_DAY = RESULTS.parent
PRIOR = ROOT_DAY/"ft1_rep_balance"
BASELINE = ROOT/"results/2026-12-12/nb4/PoseBalance/models/tab3_angle_calib.onnx"
METHODS = ("raw", "parent", "pixel_only", "augmented")
ALPHA = np.asarray([0.5] * 8 + [0.0], np.float32)


def load_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"]), ort.__version__


def plan_inputs():
    _, inner = load_protocol()
    plan = json.loads((PRIOR/"oracle_checkpoint_inner_plan.json").read_text(encoding="utf-8-sig"))
    ids = validate_plan({**plan, "distinct_inner_fits_cap": 18, "test_scored": False},
                        SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    return plan, ids, inner


def prepare_probes(inner, inputs_dir):
    session, _ = load_session(RESULTS/"locked_geometry.onnx")
    items = defaultdict(list)
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        items[row["video"], row["camera"]].append(row)
    drift, target_drift, probes = defaultdict(list), defaultdict(list), {}
    all_only_views = []
    for camera in ("c17", "c18"):
        reps = [r for (v, c), rows in items.items() if c == camera for r in rows]
        if len(reps) != 1072 or sum(r["mocap_erroneous"] for r in reps) != 15:
            raise ValueError("Frozen inner rep count or mask changed")
    with ZipFile(CACHE) as cache:
        for (video, camera), rows in sorted(items.items()):
            dimensions = inner["dimensions"][f"{video}/{camera}"]["width_height"]
            with np.load(BytesIO(cache.read(f"{video}-{camera}.npz")), allow_pickle=False) as data:
                pose = data["coco17"].astype(np.float32)
                raw = data["angles9"]
                valid = data["valid_mask"].astype(bool)
            _, pixel = angle_inputs(pose, dimensions)
            clean = np.zeros(len(raw), bool)
            excluded = clean.copy()
            for row in rows:
                section = slice(row["lo"], row["hi"])
                if int(valid[section].sum()) != row["archived_valid_frames"]:
                    raise ValueError("Frozen frame counts changed")
                (excluded if row["mocap_erroneous"] else clean)[section] = True
            clean &= valid & ~excluded
            drift[camera].append(pixel[clean] - raw[clean])
            target_drift[camera].append(int(clean.sum()))
            # First valid anchor and four clean anchors spaced over the recording.
            available = np.flatnonzero(clean)
            if not len(available):
                all_only_views.append(f"{video}/{camera}")
                available = np.flatnonzero(valid)
            anchors = np.unique(np.r_[available[0], available[np.linspace(0, len(available)-1, 5, dtype=int)]])
            exercise = rows[0]["exercise_id"]
            records = []
            for idx in anchors:
                lo = max(0, idx - 20)
                p = pose[lo:idx+1]
                conf = np.stack([coco17_joint_confidences_to_angles9(point) for point in p])
                conf[~valid[lo:idx+1]] = 0
                wh = np.tile(np.asarray(dimensions, dtype=np.float32), (len(p), 1))
                ort_angles = inference(session, p, wh)
                reference = build_calibrator_window(pixel[lo:idx+1], conf, exercise)[0]
                deployed = build_calibrator_window(ort_angles, conf, exercise)[0]
                records.append((reference, deployed, pixel[idx], ort_angles[-1], p[-1], wh[-1]))
            probes[f"{video}/{camera}"] = tuple(np.stack(values) for values in zip(*records))
    inputs_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for camera, blocks in drift.items():
        delta = np.concatenate(blocks)
        assert len(delta) == sum(target_drift[camera])
        report[camera] = {"clean_frames": len(delta), "mean_abs_deg": float(np.abs(delta).mean()),
                          "p95_abs_deg": float(np.percentile(np.abs(delta), 95)),
                          "window_feature_mean_abs": float(np.abs(delta).mean()/180),
                          "by_angle": {name: {"bias_deg": float(delta[:, i].mean()),
                                              "mae_deg": float(np.abs(delta[:, i]).mean())}
                                       for i, name in enumerate(ANGLE_NAMES)}}
    packed = {f"{view}:{idx}": arr for view, items in probes.items() for idx, arr in enumerate(items)}
    np.savez_compressed(inputs_dir/"probes.npz", **packed)
    (inputs_dir/"shift.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (inputs_dir/"probe_coverage.json").write_text(json.dumps({"all_only_numeric_probe_views": all_only_views}, indent=2), encoding="utf-8")
    return probes


def read_probes(out):
    with np.load(out/"probes.npz", allow_pickle=False) as packed:
        return {key[:-2]: tuple(packed[f"{key[:-2]}:{idx}"] for idx in range(6))
                for key in packed.files if key.endswith(":0")}


def batches(probes, views):
    return tuple(np.concatenate(parts) for parts in zip(*(probes[view] for view in views)))


def benchmark(geometry, mlp, input_name, samples):
    reference, _, _, _, poses, wh = samples
    delays = []
    for i in range(100 + 1000):
        k = i % len(poses)
        pose, dimensions = poses[k:k+1], wh[k:k+1]
        # Preload the causal history, then time the current frame and rebuilding the model input.
        history = reference[k, :, :9] * np.float32(180)
        confidence = reference[k, :, 9:18].copy()
        exercise = int(np.argmax(reference[k, -1, 18:])) + 1
        start = perf_counter_ns()
        angle = inference(geometry, pose, dimensions)[0]
        history[-1] = angle
        confidence[-1] = coco17_joint_confidences_to_angles9(pose[0])
        features = build_calibrator_window(history, confidence, exercise)
        residual = mlp.run(None, {input_name: features})[0][0]
        np.clip(angle + ALPHA * residual, 0, 180)
        if i >= 100:
            delays.append((perf_counter_ns() - start) / 1e6)
    return {"samples": len(delays), "median_ms": float(np.median(delays)),
            "p95_ms": float(np.percentile(delays, 95)), "mean_ms": float(np.mean(delays))}


def predict(session, feats):
    return session.run(None, {session.get_inputs()[0].name: feats})[0]


def frozen_probe(out, probes):
    geometry, ort = load_session(RESULTS/"locked_geometry.onnx")
    mlp, _ = load_session(BASELINE)
    samples = batches(probes, sorted(probes))
    py, deployed, a, b, *_ = samples
    r1 = predict(mlp, py)
    r2 = predict(mlp, deployed)
    parity = float(np.max(np.abs(np.clip(a + ALPHA*r1, 0, 180) - np.clip(b + ALPHA*r2, 0, 180))))
    latency = benchmark(geometry, mlp, mlp.get_inputs()[0].name, samples)
    result = {"status": "RUNTIME_DIAGNOSTIC_ONLY_ALL_SUBJECT_NB4_MODEL", "f1": None,
              "runtime": ort, "logical_cpus": os.cpu_count(), "threads": 4,
              "probe_windows": len(a), "session_spinning": False, "numpy_geometry_vs_onnx_geometry_same_mlp_max_abs_deg": parity,
              "base_model_sha256": digest(BASELINE), "latency_prebuilt_history": latency,
              "outer_test_scored": False}
    (out/"baseline_runtime_probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def export_inner(trained, out, ids, probes):
    import torch
    import inspect

    model_dir = out/"onnx"
    model_dir.mkdir()
    for job, _, src, dst, seed, fit, held in fit_jobs(ids):
        file = trained/"checkpoints"/f"{job}.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        if (state["job"], state["src"], state["dst"], state["seed"], state["fit_ids"], state["validation_ids"]) != (
                job, src, dst, seed, fit, held):
            raise ValueError(f"Wrong checkpoint: {job}")
        model = build_model("residual_mlp").eval()
        model.load_state_dict(state["state_dict"])
        reference = batches(probes, [f"{v}/{dst}" for v in held])[0]
        kwargs = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.set_num_threads(4)
        with torch.inference_mode():
            expected = model(torch.from_numpy(reference)).numpy()
        torch.onnx.export(model, torch.from_numpy(reference[:1]), str(model_dir/f"{job}.onnx"),
                          input_names=["input"], output_names=["residual_deg"], opset_version=17,
                          dynamic_axes={"input": {0: "batch"}, "residual_deg": {0: "batch"}}, **kwargs)
        model.eval()
        np.save(model_dir/f"{job}.npy", expected, allow_pickle=False)


def compare_inner(trained, out, plan, ids, inner, probes):
    rows = paired_inner_rows(trained, ROOT_DAY/"lunge_inner/kaggle_output/lunge_inner", ids)
    budget = json.loads((PRIOR/"expected_balance_budget.json").read_text(encoding="utf-8"))
    training = [json.loads(line) for line in (trained/"budget.jsonl").read_text().splitlines()]
    jobs = list(fit_jobs(ids))
    if len(training) != 18 or len(jobs) != 18:
        raise ValueError("Expected exactly 18 checkpoint records")
    for entry, job in zip(training, jobs):
        expected = budget[job[0]]
        file = trained/"checkpoints"/f"{job[0]}.pt"
        if (entry["job"] != job[0] or any(entry[k] != expected[k] for k in ("samples", "steps"))
                or digest(file) != entry["checkpoint_sha256"]):
            raise ValueError(f"Fit budget or checkpoint mismatch: {job[0]}")
    results = summarize_inner_comparison(rows, plan, METHODS)
    for direction, b in [("pooled", results["pooled"]), *results["by_direction"].items()]:
        ref = inner["pooled"] if direction == "pooled" else inner["by_direction"][direction]
        for scope in ("all", "clean"):
            for method, saved in (("raw", "raw"), ("parent", "parent"), ("pixel_only", "augmented")):
                if b[scope][method] != ref[scope][saved]:
                    raise ValueError(f"Archived control mismatch: {direction}/{scope}/{method}")
    geometry, ort = load_session(RESULTS/"locked_geometry.onnx")
    parity, speeds = {}, {}
    for job, _, _, dst, _, _, held in jobs:
        session, _ = load_session(out/"onnx"/f"{job}.onnx")
        samples = batches(probes, [f"{v}/{dst}" for v in held])
        ref, candidate, a, b, *_ = samples
        expected = np.load(out/"onnx"/f"{job}.npy", allow_pickle=False)
        residual = predict(session, ref)
        combined = predict(session, candidate)
        parity[job] = {"windows": len(expected), "residual_max_abs_deg": float(np.abs(residual - expected).max()),
                       "integrated_max_abs_deg": float(np.max(np.abs(np.clip(a + ALPHA*expected, 0, 180)
                                                                  - np.clip(b + ALPHA*combined, 0, 180))))}
        speeds[job] = benchmark(geometry, session, session.get_inputs()[0].name, samples)
    results.update(split_sha256=plan["split_sha256"], ort=ort, threads=4, parity=parity, latency=speeds,
                   by_exercise={f"{src}_to_{dst}": {e: f1_summary(
                       [r for r in rows if r["camera"] == dst and r["exercise_id"] == i], METHODS)
                       for i,e in enumerate(("Arm Abduction","Arm V-W","Elevated Push-ups","Leg Abduction","Leg Lunge","Squats"), 1)}
                       for src,dst in (("c17","c18"),("c18","c17"))})
    (out/"integrated_report.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "export", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trained", type=Path)
    args = parser.parse_args()
    plan, ids, inner = plan_inputs()
    if args.mode == "probe":
        probes = prepare_probes(inner, args.out)
        frozen_probe(args.out, probes)
        print("Saved shift and historical ONNX runtime probe; no trained inner F1 was scored")
    elif args.trained is None:
        parser.error("export and report require --trained")
    else:
        probes = read_probes(args.out)
        if args.mode == "export":
            export_inner(args.trained, args.out, ids, probes)
        else:
            compare_inner(args.trained, args.out, plan, ids, inner, probes)


if __name__ == "__main__":
    main()





