"""Train the existing Residual MLP on matched pixel-metric inner folds."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile
from io import BytesIO

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_aspect_ratio_validation import angle_inputs
from scripts.tab3_lunge_validation import BATCH, EPOCHS, fit_jobs, validate_plan
from scripts.tab3_multiview_validation import score_rep
from scripts.train_tab3_cloud import (
    SPLITS, _load_source_bundle, _predict_residual, build_causal_examples,
    release_cuda, train_one, validate_fold,
)
from src.tab3_coach.calibrator import coco17_joint_confidences_to_angles9
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness


def pose_cache_read(cache, view):
    video, camera = view
    if isinstance(cache, ZipFile):
        return np.load(BytesIO(cache.read(f"{video}-{camera}.npz")), allow_pickle=False)
    return np.load(cache/f"{video}-{camera}.npz", allow_pickle=False)


def prepare_recording(rec, cache, dimensions):
    key = rec["video_id"], rec["camera"]
    count = len(rec["raw"])
    with pose_cache_read(cache, key) as entry:
        pose = entry["coco17"][:count].astype(np.float32)
        mask = entry["valid_mask"][:count].astype(bool)
        if not np.array_equal(entry["angles9"][:count], rec["raw"]):
            raise ValueError(f"Raw cache mismatch: {key}")
    confidence = np.stack([coco17_joint_confidences_to_angles9(p) for p in pose])
    confidence[~mask] = 0
    if not np.array_equal((confidence > 0).any(axis=1), rec["valid"]):
        raise ValueError(f"Frame validity change: {key}")
    _, pixel = angle_inputs(pose, dimensions)
    exercise = rec["reps"][0]["exercise_id"]
    windows, target, weight = build_causal_examples([(pixel, confidence, rec["gt3d"], rec["lw"], exercise)])
    if not np.array_equal(weight, rec["lw"]):
        raise ValueError(f"Changed loss mask: {key}")
    return pose, confidence, pixel, windows, target


def check_recordings(bundle, ids):
    assert set(bundle) == {(v, c) for v in ids for c in ("c17", "c18")}
    for camera in ("c17", "c18"):
        views = [r for key, r in bundle.items() if key[1] == camera]
        counts = Counter()
        for rec in views:
            if rec["person_id"] != ids[rec["video_id"]]:
                raise ValueError("Participant does not match split")
            for rep in rec["reps"]:
                counts[rep["mocap_erroneous"]] += 1
                if rep["mocap_erroneous"] and rec["lw"][rep["lo"]:rep["hi"]].any():
                    raise ValueError("Invalid MoCap entered training")
        if counts != {0: 1057, 1: 15}:
            raise ValueError(f"Split or 15-rep mask changed for {camera}")


def run_training(data, cache, dims, ids, budget, output):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Use the private T4 notebook")
    bundle = _load_source_bundle("gate_b", data, cache, with_training_windows=False)
    check_recordings(bundle, ids)
    for key, rec in bundle.items():
        _, _, rec["pixel"], rec["win"], rec["tgt"] = prepare_recording(rec, cache, dims["/".join(key)]["width_height"])
    output.mkdir(parents=True, exist_ok=False)
    (output/"checkpoints").mkdir()
    with (output/"validation_rows.jsonl").open("x", encoding="utf-8") as predictions, (
            output/"fit_ledger.jsonl").open("x", encoding="utf-8") as ledger, (
            output/"budget.jsonl").open("x", encoding="utf-8") as training:
        for number, (job, group, src, dst, seed, fit_ids, val_ids) in enumerate(fit_jobs(ids), 1):
            print(f"[{number}/18] {job}", flush=True)
            fit = [bundle[v, src] for v in fit_ids]
            held = [bundle[v, dst] for v in val_ids]
            validate_fold(fit, held)
            arrays = [np.concatenate([r[k] for r in fit]) for k in ("win", "tgt", "lw")]
            stats = {}
            model = train_one("residual_mlp", *arrays, EPOCHS, BATCH, seed, training_stats=stats)
            del arrays
            if any(stats[k] != budget[job][k] for k in ("steps", "samples")):
                raise ValueError(f"Changed training budget for {job}")
            checkpoint = output/"checkpoints"/f"{job}.pt"
            torch.save({"job": job, "src": src, "dst": dst, "seed": seed,
                        "fit_ids": fit_ids, "validation_ids": val_ids,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, checkpoint)
            count = 0
            for rec in held:
                residual = _predict_residual(model, rec["win"])
                for rep in rec["reps"]:
                    frame = np.flatnonzero(rec["valid"][rep["lo"]:rep["hi"]]) + rep["lo"]
                    if not len(frame):
                        raise ValueError(f"Unexpected abstention for {job}")
                    pixel = rec["pixel"][frame]
                    raw = evaluate_rep_correctness(rep["exercise_id"], rec["raw"][frame], rep["subtype"])["correct"]
                    labels = score_rep(pixel, residual[frame], rep)
                    predictions.write(json.dumps({"job": job, "seed": seed, "person": rec["person_id"],
                                                  "video": rec["video_id"], "camera": dst, **rep,
                                                  "raw": raw, "pixel_only": labels["raw"],
                                                  "augmented": labels["augmented"]}) + "\n")
                    count += 1
            ledger.write(json.dumps({"job": job, "seed": seed, "src": src, "dst": dst, "fit_ids": fit_ids,
                                     "validation_ids": val_ids, "rep_count": count, "held_group": group}) + "\n")
            training.write(json.dumps({"job": job, **stats, "checkpoint_sha256":
                                       sha256(checkpoint.read_bytes()).hexdigest()}) + "\n")
            predictions.flush()
            ledger.flush()
            training.flush()
            del model
            release_cuda()
    print("Completed 18 inner fits; no outer scoring", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "dimensions", "budget", "data", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    dims = json.loads(args.dimensions.read_text(encoding="utf-8"))["dimensions"]
    budget = json.loads(args.budget.read_text(encoding="utf-8"))
    split = SPLITS.read_bytes().replace(b"\r\n", b"\n")
    if plan["outer_test_scored"] or plan["new_gpu_fits"] != 0:
        raise ValueError("Expected the frozen inner split reference")
    ids = validate_plan({**plan, "distinct_inner_fits_cap": 18, "test_scored": False}, split)
    run_training(args.data, args.cache, dims, ids, budget, args.out)


if __name__ == "__main__":
    main()

