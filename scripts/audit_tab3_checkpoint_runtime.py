"""Check the opt-in FT-1 runtime on the frozen inner ledger and laptop."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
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

from scripts.tab3_aspect_ratio_inner_verify import (
    CACHE, FROZEN, RESULTS, ROOT_DAY, batches, digest, load_session, plan_inputs, read_probes,
)
from scripts.tab3_lunge_validation import fit_jobs
from scripts.tab3_multiview_validation import paired_inner_rows
from scripts.train_tab3_cloud import build_causal_examples
from src.tab3_coach.calibrator import WINDOW_SIZE
from src.tab3_coach.ft1_checkpoint_onnx import Ft1CheckpointOnnx, PIXEL_CHECKPOINTS

OUTPUT = ROOT_DAY/"ft1_aspect_inner"
LOCAL = OUTPUT/"local"
TRAINED = OUTPUT/"kaggle_output/ft1_aspect_inner"


def load_inputs():
    plan, ids, inner = plan_inputs()
    rows = paired_inner_rows(TRAINED, ROOT_DAY/"lunge_inner/kaggle_output/lunge_inner", ids)
    policy = json.loads((LOCAL/"checkpoint_fallback_plan.json").read_text(encoding="utf-8"))
    if (policy["outer_test_scored"] or policy["split_sha256"] != plan["split_sha256"]
            or {int(e): v["index"] for e, v in policy["checkpoints"].items()} != PIXEL_CHECKPOINTS
            or digest(TRAINED/"budget.jsonl") != policy["budget_ledger_sha256"]):
        raise ValueError("FT-1 policy or input identity differs from the frozen replay")
    with (LOCAL/"checkpoint_fallback_flips.csv").open(encoding="utf-8", newline="") as fp:
        expected = {(r["job"], r["video"], int(r["lo"]), int(r["hi"])): int(r["checkpoint_fallback"])
                    for r in csv.DictReader(fp)}
    frozen = {(r["video"], r["camera"], r["lo"], r["hi"]): r for r in
              map(json.loads, FROZEN.read_text(encoding="utf-8").splitlines())}
    if len(frozen) != 2144 or len(rows) != 6432:
        raise ValueError("Frozen inner support changed")
    for cam in ("c17", "c18"):
        for seed in (42, 123, 777):
            block = [r for r in rows if r["camera"] == cam and r["seed"] == seed]
            if len(block) != 1072 or sum(r["mocap_erroneous"] for r in block) != 15:
                raise ValueError("Inner rep coverage or error mask changed")
    return ids, inner, rows, expected, frozen


def window_inputs(pose, mask, pixel, exercise):
    from src.tab3_coach.angles_2d import COCO17_TRIPLETS

    confidence = np.stack([pose[:, joints, 2].min(axis=1)
                           for joints in (*COCO17_TRIPLETS, (5, 6, 11, 12))], axis=1)
    confidence[~mask] = 0
    active = (confidence > 0).any(axis=1)
    windows, _, _ = build_causal_examples([(pixel, confidence, pixel, 0.0, exercise)])
    return windows, active


def cache_frames(cache, video, camera, start, end):
    with np.load(BytesIO(cache.read(f"{video}-{camera}.npz")), allow_pickle=False) as data:
        return data["coco17"][start:end].astype(np.float32), data["valid_mask"][start:end].astype(bool)


def expected_label(row, reference):
    return reference.get((row["job"], row["video"], row["lo"], row["hi"]), row["augmented"])


def score_all(geometry, sessions, inner, rows, reference, frozen):
    views = defaultdict(list)
    for row in rows:
        views[row["video"], row["camera"]].append(row)
    counts = defaultdict(int)
    with ZipFile(CACHE) as cache:
        for (video, cam), block in sorted(views.items()):
            end = max(r["hi"] for r in block)
            pose, mask = cache_frames(cache, video, cam, 0, end)
            exercise = block[0]["exercise_id"]
            dim = inner["dimensions"][f"{video}/{cam}"]["width_height"]
            pixel = Ft1CheckpointOnnx(geometry, sessions[block[0]["job"]], exercise, dim).pixel_angles(pose)
            windows, active = window_inputs(pose, mask, pixel, exercise)
            by_job = defaultdict(list)
            for row in block:
                by_job[row["job"]].append(row)
            for job, job_rows in by_job.items():
                runtime = Ft1CheckpointOnnx(geometry, sessions[job], exercise, dim)
                integrated = np.concatenate([runtime.calibrated_angles(pixel[i:i+512], windows[i:i+512])
                                             for i in range(0, end, 512)])
                for row in job_rows:
                    lo, hi = row["lo"], row["hi"]
                    cut = slice(lo, hi)
                    old = frozen[video, cam, lo, hi]
                    if (int(active[cut].sum()) != old["archived_valid_frames"]
                            or any(row[k] != old[k] for k in ("correctness", "mocap_erroneous", "subtype"))):
                        raise ValueError("Frozen rep metadata differs")
                    result = runtime.score_rep(pixel[cut], integrated[cut], row["subtype"], valid=active[cut])
                    if result is None or result["correct"] != expected_label(row, reference):
                        raise ValueError(f"FT-1 label mismatch: {job}/{video}/{lo}")
                    counts["all"] += 1
                    counts["clean"] += not row["mocap_erroneous"]
    return dict(counts)


def numeric_parity(geometry, sessions, ids):
    probes = read_probes(LOCAL)
    result = {}
    for job, _, _, dst, _, _, held in fit_jobs(ids):
        _, deployed_windows, ref_pixel, ort_pixel, *_ = batches(probes, [f"{v}/{dst}" for v in held])
        target = np.load(LOCAL/"onnx"/f"{job}.npy", allow_pickle=False)
        reference = np.clip(ref_pixel + target * np.asarray([0.5] * 8 + [0.0], dtype=np.float32), 0, 180)
        runtime = Ft1CheckpointOnnx(geometry, sessions[job], 1, (1, 1))
        actual = runtime.calibrated_angles(ort_pixel, deployed_windows)
        result[job] = {"windows": len(actual), "max_abs_deg": float(np.max(np.abs(reference - actual)))}
    return result


def stats(samples):
    return {"count": len(samples), "median_ms": float(np.median(samples)), "mean_ms": float(np.mean(samples)),
            "p95_ms": float(np.percentile(samples, 95)), "max_ms": max(samples)}


def timed_reps(geometry, sessions, inner, rows, reference):
    by_job = defaultdict(list)
    for row in rows:
        if not row["mocap_erroneous"]:
            by_job[row["job"]].append(row)
    all_frame_ms, all_finalize_ms, job_stats = [], [], {}
    max_step_gap = 0.0
    with ZipFile(CACHE) as cache:
        for job, block in sorted(by_job.items()):
            job_ms = []
            for exercise in range(1, 7):
                candidates = sorted((r for r in block if r["exercise_id"] == exercise),
                                    key=lambda r: (r["hi"]-r["lo"], r["video"], r["lo"]))
                if not candidates:
                    raise ValueError(f"No clean timing reference: {job}/{exercise}")
                r = candidates[len(candidates)//2]
                cam, video = r["camera"], r["video"]
                dim = inner["dimensions"][f"{video}/{cam}"]["width_height"]
                runtime = Ft1CheckpointOnnx(geometry, sessions[job], exercise, dim)
                start = max(0, r["lo"] - WINDOW_SIZE + 1)
                pose, mask = cache_frames(cache, video, cam, start, r["hi"])
                skip = r["lo"] - start
                # Pre-run the same representative frames to warm up ORT, then reset causal state.
                for point, is_valid in zip(pose[:24], mask[:24]):
                    runtime.step(point, valid=is_valid)
                runtime.reset()
                raw = np.empty((len(pose), 9), np.float32)
                corrected = np.empty_like(raw)
                batch_pixel = runtime.pixel_angles(pose)
                batch_windows, active = window_inputs(pose, mask, batch_pixel, exercise)
                for i, (point, is_valid) in enumerate(zip(pose, mask)):
                    begin = perf_counter_ns()
                    raw[i], corrected[i] = runtime.step(point, valid=is_valid)
                    if i == len(pose) - 1:
                        final_begin = perf_counter_ns()
                        result = runtime.score_rep(raw[skip:], corrected[skip:], r["subtype"], valid=active[skip:])
                        final_end = perf_counter_ns()
                        all_finalize_ms.append((final_end-final_begin)/1e6)
                    elapsed = (perf_counter_ns()-begin)/1e6
                    if i >= skip:
                        job_ms.append(elapsed)
                if result is None or result["correct"] != expected_label(r, reference):
                    raise ValueError(f"Streaming label differs: {job}/{video}/{r['lo']}")
                batch = runtime.calibrated_angles(batch_pixel, batch_windows)
                max_step_gap = max(max_step_gap, float(np.max(np.abs(batch[skip:]-corrected[skip:]))))
            job_stats[job] = stats(job_ms)
            all_frame_ms.extend(job_ms)
    return {"frame": stats(all_frame_ms), "rep_finalization": stats(all_finalize_ms),
            "stream_vs_batch_max_abs_deg": max_step_gap, "by_job": job_stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "bench"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids, inner, rows, reference, frozen = load_inputs()
    geometry, ort = load_session(RESULTS/"locked_geometry.onnx")
    sessions = {job: load_session(LOCAL/"onnx"/f"{job}.onnx")[0]
                for job, _, _, _, _, _, _ in fit_jobs(ids)}
    report = {"ort": ort, "logical_cpus": os.cpu_count(), "intra_op_threads": 4, "outer_test_scored": False}
    if args.mode == "verify":
        report["label_matches"] = score_all(geometry, sessions, inner, rows, reference, frozen)
        report["parity_by_job"] = numeric_parity(geometry, sessions, ids)
        report["parity_max_abs_deg"] = max(v["max_abs_deg"] for v in report["parity_by_job"].values())
    else:
        report.update(timed_reps(geometry, sessions, inner, rows, reference))
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k not in {"parity_by_job","by_job"}}, indent=2))


if __name__ == "__main__":
    main()


