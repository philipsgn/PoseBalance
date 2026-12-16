"""Export fixed FT-1 outer checkpoints and score one paired ORT evaluation."""
from __future__ import annotations

import argparse
from io import BytesIO
import inspect
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_tab3_checkpoint_runtime import LOCAL, cache_frames, window_inputs
from scripts.tab3_aspect_ratio_inner_verify import batches, benchmark, load_session, read_probes
from scripts.tab3_aspect_ratio_outer import CACHE, FROZEN, RESULTS, load_protocol, prepare_folds
from scripts.tab3_lunge_validation import f1_summary
from scripts.tab3_ft1_outer_fit import digest, jobs_for_lock, read_lock
from scripts.train_tab3_cloud import build_model
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness
from src.tab3_coach.ft1_checkpoint_onnx import Ft1CheckpointOnnx

DIRECTIONS = ("c17_to_c18", "c18_to_c17")
SEEDS = (42, 123, 777)
METHODS = ("raw", "pixel_only", "integrated_mlp", "checkpoint_fallback")


def read_trained(lock_path, folder, jobs):
    expected = {j[0] for j in jobs}
    if {p.stem for p in (folder/"checkpoints").glob("*.pt")} != expected:
        raise ValueError("Expected exactly 60 fitted outer checkpoints")
    ledger = [json.loads(line) for line in (folder/"fit_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(ledger) != len(jobs):
        raise ValueError("Outer fit ledger is incomplete")
    baseline_budget = json.loads((lock_path.parent/"expected_fit_budget.json").read_text(encoding="utf-8"))
    for job, row in zip(jobs, ledger):
        name, seed, index, direction, src, dst, subject, fit_ids, held_ids = job
        key = ("job","seed","index","direction","src","dst","held_subject","fit_ids","held_ids")
        expected_values = (name, seed, index, direction, src, dst, subject, fit_ids, held_ids)
        n = row["eligible_source_frames"]
        if (tuple(row[k] for k in key) != expected_values or row["samples"] != 12*n
                or row["steps"] != 12*((n+511)//512) or row["lock_sha256"] != digest(lock_path, lf=True)
                or row["checkpoint_sha256"] != digest(folder/"checkpoints"/f"{name}.pt")
                or any(row[k] != v for k,v in baseline_budget[name].items())):
            raise ValueError(f"Outer fit ledger mismatch for {name}")
    return ledger


def export(folder, onnx_dir, jobs, ledger, probes):
    import torch

    onnx_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    settings = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    for row, job in zip(ledger, jobs):
        name, _, _, _, src, _, _, fit_ids, _ = job
        ck = torch.load(folder/"checkpoints"/f"{name}.pt", map_location="cpu", weights_only=True)
        if any(ck[k] != v for k, v in row.items() if k not in
               ("samples", "steps", "eligible_source_frames", "checkpoint_sha256")):
            raise ValueError(f"Checkpoint identity mismatch for {name}")
        model = build_model("residual_mlp").eval()
        model.load_state_dict(ck["state_dict"])
        window = batches(probes, [f"{v}/{src}" for v in fit_ids])[0]
        with torch.inference_mode():
            reference = model(torch.from_numpy(window)).numpy()
        torch.onnx.export(model, torch.from_numpy(window[:1]), str(onnx_dir/f"{name}.onnx"),
                          input_names=["input"], output_names=["residual_deg"], opset_version=17,
                          dynamic_axes={"input": {0: "batch"}, "residual_deg": {0: "batch"}}, **settings)
        np.save(onnx_dir/f"{name}.npy", reference, allow_pickle=False)


def preflight(onnx_dir, jobs, probes):
    geometry, ort_version = load_session(RESULTS/"locked_geometry.onnx")
    details = {}
    for name, _, _, _, src, _, _, fit_ids, _ in jobs:
        onnx_path = onnx_dir/f"{name}.onnx"
        session, _ = load_session(onnx_path)
        samples = batches(probes, [f"{v}/{src}" for v in fit_ids])
        _, ort_window, pixel, ort_pixel, *_ = samples
        raw_res = np.load(onnx_dir/f"{name}.npy", allow_pickle=False)
        reference = np.clip(pixel + np.asarray([0.5]*8+[0.0], np.float32)*raw_res, 0, 180)
        actual = Ft1CheckpointOnnx(geometry, session, 1, (1, 1)).calibrated_angles(ort_pixel, ort_window)
        if not np.isfinite(actual).all() or actual.shape != reference.shape:
            raise ValueError(f"Invalid ONNX output {name}")
        details[name] = {"onnx_sha256": digest(onnx_path),
                         "parity_max_abs_deg": float(np.max(np.abs(reference-actual))),
                         "latency": benchmark(geometry, session, session.get_inputs()[0].name, samples)}
    return {"tools": {"ort": ort_version, "cpu_threads": 4}, "source_training_probes": details,
            "parity_pass": max(x["parity_max_abs_deg"] for x in details.values()) <= 1e-4,
            "latency_p95_pass": max(x["latency"]["p95_ms"] for x in details.values()) < 2}


def prepare_replay(folds, jobs, dimensions):
    paired = {}
    frozen = {(r["video"], r["camera"], r["lo"], r["hi"]): r for r in
              map(json.loads, FROZEN.read_text(encoding="utf-8").splitlines())}
    with ZipFile(CACHE) as cache:
        for (name, _, _, items), job in zip(folds, jobs, strict=True):
            if name != job[0]:
                raise ValueError("NB4 archive order differs from frozen fold order")
            for rec, _ in items:
                view = video, cam = rec["video_id"], rec["camera"]
                end = len(rec["raw"])
                if view not in paired:
                    pose, mask = cache_frames(cache, video, cam, 0, end)
                    paired[view] = (pose, mask, dimensions[f"{video}/{cam}"]["width_height"])
                    with np.load(BytesIO(cache.read(f"{video}-{cam}.npz")), allow_pickle=False) as original:
                        if not np.array_equal(original["angles9"][:end], rec["raw"]):
                            raise ValueError(f"Raw archived angles differ from NB1 for {view}")
                if not np.array_equal(paired[view][1], rec["valid"]):
                    raise ValueError(f"Archived frame mask differs for {view}")
                for rep in rec["reps"]:
                    key = (*view, rep["lo"], rep["hi"])
                    previous = frozen[key]
                    if (not any(rec["valid"][rep["lo"]:rep["hi"]])
                            or any(rep[k] != previous[k] for k in ("mocap_erroneous", "correctness", "subtype", "exercise_id"))):
                        raise ValueError(f"Frozen rep metadata differs: {key}")
    if len(paired) != 130 or len(frozen) != 2144:
        raise ValueError("Incomplete locked benchmark")
    return paired, set(frozen)


def score(onnx_dir, folds, prepared, start_marker, output, validation, lock_path):
    geometry, _ = load_session(RESULTS/"locked_geometry.onnx")
    cache_views, frozen = prepared
    all_rows = []
    cached_windows = {}
    with start_marker.open("x", encoding="utf-8") as f:
        json.dump({"lock_sha256": digest(lock_path, lf=True), "scored_once_started": True}, f)
    for name, seed, direction, items in folds:
        file = onnx_dir/f"{name}.onnx"
        if digest(file) != validation["source_training_probes"][name]["onnx_sha256"]:
            raise ValueError("ONNX artifact changed after preflight")
        session, _ = load_session(file)
        for rec, _ in items:
            view = rec["video_id"], rec["camera"]
            pose, valid, width_height = cache_views[view]
            runtime = Ft1CheckpointOnnx(geometry, session, rec["reps"][0]["exercise_id"], width_height)
            if view not in cached_windows:
                pixel = runtime.pixel_angles(pose)
                windows, usable = window_inputs(pose, valid, pixel, runtime.exercise)
                if not np.array_equal(usable, valid):
                    raise ValueError(f"Runtime mask mismatch for {view}")
                cached_windows[view] = (pixel, windows)
            pixel, windows = cached_windows[view]
            integrated = np.concatenate([runtime.calibrated_angles(pixel[i:i+512], windows[i:i+512])
                                         for i in range(0, len(pixel), 512)])
            for rep in rec["reps"]:
                cut = slice(rep["lo"], rep["hi"])
                use = valid[cut]
                evaluate = lambda a: evaluate_rep_correctness(runtime.exercise, a[cut][use], rep["subtype"])["correct"]
                chosen = runtime.score_rep(pixel[cut], integrated[cut], rep["subtype"], valid=use)
                all_rows.append({"seed": seed, "direction": direction, "camera": view[1],
                                 "person": rec["person_id"], "video": view[0], **rep, "raw": evaluate(rec["raw"]),
                                 "pixel_only": evaluate(pixel), "integrated_mlp": evaluate(integrated),
                                 "checkpoint_fallback": chosen["correct"]})
    bins = {}
    for direction in (*DIRECTIONS, "pooled"):
        rows = [r for r in all_rows if direction == "pooled" or r["direction"] == direction]
        summary = f1_summary(rows, METHODS)
        count = 2144 if direction == "pooled" else 1072
        clean = 2114 if direction == "pooled" else 1057
        if summary["all"]["counts"] != [count]*3 or summary["clean"]["counts"] != [clean]*3:
            raise ValueError("Outer all/clean support mismatch")
        bins[direction] = summary
    overlap = {(r["video"], r["camera"], r["lo"], r["hi"]) for r in all_rows}
    if len(all_rows) != 6432 or overlap != frozen:
        raise ValueError("Unexpected outer rep inventory")
    count_by_seed = [{(r["video"], r["camera"], r["lo"], r["hi"]) for r in all_rows if r["seed"] == s}
                     for s in SEEDS]
    if any(keys != frozen for keys in count_by_seed):
        raise ValueError("Incomplete rep identities by seed")
    directional_gate = {key: bins[key]["clean"]["checkpoint_fallback"]["mean"] >
                        max(0.4983, bins[key]["clean"]["raw"]["mean"]) for key in DIRECTIONS}
    with (output/"outer_predictions.jsonl").open("x", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    with (output/"outer_report.json").open("x", encoding="utf-8") as f:
        json.dump({"outer_scored_once": True, "independent_holdout": False,
                   "shared_inner_rep_views": len(overlap), "directional_f1_pass": directional_gate,
                   "checks": validation, "results": bins}, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "score", "check-plan"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lock = read_lock(args.lock)
    split, inner = load_protocol()
    if digest(CACHE) != lock["cache_zip_sha256_local"] or digest(RESULTS/"locked_geometry.onnx") != lock["geometry_onnx_sha256"]:
        raise ValueError("Frozen local cache/geometry hash changed")
    _, jobs = jobs_for_lock()
    if args.mode == "check-plan":
        folds = prepare_folds(split)
        _, inventory = prepare_replay(folds, jobs, inner["dimensions"])
        print(f"Verified 60 locked folds and {len(inventory)} rep-view identities; no rep was scored")
        return
    if args.trained is None:
        parser.error("--trained is required for export and score")
    ledger = read_trained(args.lock, args.trained, jobs)
    onnx_dir = args.out/"onnx"
    if args.mode == "export":
        args.out.mkdir(parents=True, exist_ok=True)
        export(args.trained, onnx_dir, jobs, ledger, read_probes(LOCAL))
        return
    marker = args.lock.parent/"one_shot_started.json"
    if marker.exists():
        raise SystemExit("One-shot outer score already started")
    folds = prepare_folds(split)
    prepared = prepare_replay(folds, jobs, inner["dimensions"])
    validation = preflight(onnx_dir, jobs, read_probes(LOCAL))
    score(onnx_dir, folds, prepared, marker, args.out, validation, args.lock)


if __name__ == "__main__":
    main()


