"""Run the fixed FT-1 nested validation or verify the resulting predictions."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_tab3_cloud import (
    SEEDS, SPLITS, _load_source_bundle, _predict_residual, release_cuda, train_one, validate_fold,
)
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness

GROUPS = (("1", "4", "7", "10"), ("2", "5", "8"), ("3", "6", "9"))
DIRECTIONS = (("c17", "c18"), ("c18", "c17"))
METHODS = ("raw", "parent", "raw_knee")
EPOCHS, BATCH = 12, 512


def validate_plan(plan, split_bytes):
    if (plan["groups"] != [list(g) for g in GROUPS] or plan["seeds"] != list(SEEDS)
            or plan["directions"] != [list(d) for d in DIRECTIONS]
            or plan["distinct_inner_fits_cap"] != 18 or plan["test_scored"]
            or plan["split_sha256"] != sha256(split_bytes).hexdigest()):
        raise ValueError("Unexpected frozen Leg Lunge study plan")
    split = json.loads(split_bytes)
    recordings = {r["video_id"]: str(r["person_id"]) for r in split["recordings"]}
    subjects = set(recordings.values())
    if subjects != set().union(*map(set, GROUPS)):
        raise ValueError("Unexpected frozen subject roster")
    mapping = {r["outer_test_subject"]: r for r in plan["outer_fold_mapping"]}
    for fold in split["loso_folds"]:
        outer = str(fold["test_subject"])
        group = next(set(g) for g in GROUPS if outer in g)
        entry = mapping[outer]
        if (set(entry["inner_fit_subjects"]) != subjects - group
                or set(entry["inner_validation_subjects"]) != group - {outer}
                or set(fold["test_recordings"]) != {v for v, p in recordings.items() if p == outer}
                or set(fold["train_recordings"]) != {v for v, p in recordings.items() if p != outer}):
            raise ValueError(f"Unexpected inner split for outer subject {outer}")
    return recordings


def rep_predictions(raw, residual, rep):
    parent = np.clip(raw + 0.5 * residual, 0, 180)
    parent[:, 8] = raw[:, 8]
    exercise, subtype = rep["exercise_id"], rep["subtype"]
    base = evaluate_rep_correctness(exercise, raw, subtype)["correct"]
    calibrated = evaluate_rep_correctness(exercise, parent, subtype)["correct"]
    knee = (evaluate_rep_correctness(exercise, parent, subtype, lunge_extension_knees=raw[:, 6:8])["correct"]
            if int(exercise) == 5 else calibrated)
    return dict(zip(METHODS, (base, calibrated, knee)))


def fit_jobs(recordings):
    for group_index, group in enumerate(GROUPS, 1):
        for src, dst in DIRECTIONS:
            for seed in SEEDS:
                yield (f"g{group_index}_{src}_to_{dst}_s{seed}", group, src, dst, seed,
                       sorted(v for v, p in recordings.items() if p not in group),
                       sorted(v for v, p in recordings.items() if p in group))


def train_inner(bundle, recordings, out, *, make_transform=None, predict_rep=rep_predictions, reweighter=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Use a private Kaggle GPU session for the 18 inner fits")
    expected_views = {(v, cam) for v in recordings for cam in ("c17", "c18")}
    if set(bundle) != expected_views or any(r["person_id"] != recordings[v] for (v, _), r in bundle.items()):
        raise ValueError("Unexpected Gate B views or subject identity")
    for cam in ("c17", "c18"):
        views = [r for (_, camera), r in bundle.items() if camera == cam]
        reps = [rep for r in views for rep in r["reps"]]
        if (len(reps), sum(rep["mocap_erroneous"] for rep in reps)) != (1072, 15):
            raise ValueError(f"Rep coverage/mask changed for {cam}")
        if any(r["lw"][rep["lo"]:rep["hi"]].any() for r in views for rep in r["reps"] if rep["mocap_erroneous"]):
            raise ValueError("Bad MoCap interval entered training loss")
    with (out / "validation_rows.jsonl").open("x", encoding="utf-8") as predictions, (
            out / "fit_ledger.jsonl").open("x", encoding="utf-8") as ledger:
        for number, (job, group, src, dst, seed, fit_ids, validation_ids) in enumerate(fit_jobs(recordings), 1):
            print(f"[{number}/18] {job}", flush=True)
            train = [bundle[v, src] for v in fit_ids]
            validation = [bundle[v, dst] for v in validation_ids]
            validate_fold(train, validation)
            x, y, w = (np.concatenate([r[key] for r in train]) for key in ("win", "tgt", "lw"))
            transform = make_transform(job, train, seed) if make_transform is not None else None
            training_stats = None
            if reweighter is not None:
                new_weights = reweighter.weights(train)
                if new_weights.shape != w.shape or not np.array_equal(new_weights > 0, w > 0):
                    raise ValueError(f"Frame eligibility changed in {job}")
                w = new_weights
                training_stats = {}
            model = train_one("residual_mlp", x, y, w, EPOCHS, BATCH, seed,
                              batch_transform=transform, training_stats=training_stats)
            if reweighter is not None:
                reweighter.save_stats(job, train, training_stats)
            if transform is not None:
                transform.save_stats(job)
            del x, y, w
            rep_count = 0
            for rec in validation:
                delta = _predict_residual(model, rec["win"])
                if delta.shape != rec["raw"].shape or not np.isfinite(delta).all():
                    raise ValueError(f"Invalid residual in {job}")
                for rep in rec["reps"]:
                    lo, hi = rep["lo"], rep["hi"]
                    keep = rec["valid"][lo:hi]
                    if not keep.any():
                        raise ValueError(f"Unexpected abstention in {job}")
                    labels = predict_rep(rec["raw"][lo:hi][keep], delta[lo:hi][keep], rep)
                    predictions.write(json.dumps({"job": job, "seed": seed, "person": rec["person_id"],
                                                  "video": rec["video_id"], "camera": dst, **rep, **labels}) + "\n")
                    rep_count += 1
            predictions.flush()
            ledger.write(json.dumps({"job": job, "seed": seed, "src": src, "dst": dst,
                                     "fit_ids": fit_ids, "validation_ids": validation_ids,
                                     "rep_count": rep_count, "held_group": group}) + "\n")
            ledger.flush()
            del model
            release_cuda()


def f1_summary(rows, methods_to_score=METHODS):
    from sklearn.metrics import f1_score
    if not rows:
        raise ValueError("Missing independently grouped validation predictions")
    report = {}
    for scope in ("all", "clean"):
        subsets = [[r for r in rows if r["seed"] == seed and (scope == "all" or not r["mocap_erroneous"])]
                   for seed in SEEDS]
        methods = {}
        for method in methods_to_score:
            values = [f1_score([r["correctness"] for r in rset], [r[method] for r in rset],
                               labels=[0,1], average="macro", zero_division=0) for rset in subsets]
            methods[method] = {"mean": float(np.mean(values)), "seed_sd": float(np.std(values, ddof=1)),
                               "per_seed": values}
        report[scope] = {"counts": [len(rset) for rset in subsets], **methods}
    return report


def read_inner_rows(out, recordings):
    rows = [json.loads(line) for line in (out/"validation_rows.jsonl").read_text(encoding="utf-8").splitlines()]
    ledger = [json.loads(line) for line in (out/"fit_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = list(fit_jobs(recordings))
    if len(ledger) != len(jobs) or len(jobs) != 18:
        raise ValueError("Expected 18 completed fits")
    for entry, (job, group, src, dst, seed, fit_ids, val_ids) in zip(ledger, jobs):
        block = [r for r in rows if r["job"] == job]
        unique = {(r["video"], r["lo"], r["hi"]) for r in block}
        if (entry != {"job": job, "seed": seed, "src": src, "dst": dst, "fit_ids": fit_ids,
                      "validation_ids": val_ids, "rep_count": len(block), "held_group": list(group)}
                or len(unique) != len(block) or {r["video"] for r in block} != set(val_ids)
                or any(r["person"] != recordings[r["video"]] or r["camera"] != dst or r["seed"] != seed for r in block)):
            raise ValueError(f"Unexpected validation coverage in {job}")
    if len(rows) != 6432:
        raise ValueError("Expected 10 subjects with 1072 rep-views per direction per seed")
    return rows


def report_inner(out, recordings, plan):
    rows = read_inner_rows(out, recordings)
    per_direction = {}
    for src, dst in DIRECTIONS:
        block = [r for r in rows if r["camera"] == dst]
        per_direction[f"{src}_to_{dst}"] = {
            "all_exercises": f1_summary(block),
            "leg_lunge": f1_summary([r for r in block if r["exercise_id"] == 5]),
        }
    pooled = f1_summary(rows)
    if pooled["all"]["counts"] != [2144] * 3 or pooled["clean"]["counts"] != [2114] * 3:
        raise ValueError("Pooled repetition counts or error mask changed")
    outer_selection = {}
    for entry in plan["outer_fold_mapping"]:
        outer = entry["outer_test_subject"]
        validation = set(entry["inner_validation_subjects"])
        group = next(g for g in GROUPS if outer in g)
        number = GROUPS.index(group) + 1
        block = [r for r in rows if r["job"].startswith(f"g{number}_") and r["person"] in validation]
        if {r["person"] for r in block} != validation or outer in validation:
            raise ValueError("Outer subject in its validation set or coverage missing")
        metrics = f1_summary(block)
        beats = all(v["raw_knee"]["mean"] > max(v["raw"]["mean"], v["parent"]["mean"])
                    for v in metrics.values())
        outer_selection[outer] = {"validation_subjects": sorted(validation), "scores": metrics,
                                  "candidate_beats_both": beats}
    return {"fit_count": 18, "outer_test_scored": False, "split_sha256": plan["split_sha256"],
            "seeds": list(SEEDS), "epochs": EPOCHS, "batch_size": BATCH,
            "pooled": pooled, "by_direction": per_direction, "outer_fold_validation_only": outer_selection}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "report"))
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--cache-dir", type=Path)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    recordings = validate_plan(plan, SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    if args.mode == "fit":
        if args.data_root is None or args.cache_dir is None:
            p.error("fit requires --data-root and --cache-dir")
        args.out.mkdir(parents=True, exist_ok=False)
        train_inner(_load_source_bundle("gate_b", args.data_root, args.cache_dir), recordings, args.out)
    result = report_inner(args.out, recordings, plan)
    (args.out/"validation_report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Verified {result['fit_count']} inner fits; outer test was not scored", flush=True)


if __name__ == "__main__":
    main()
