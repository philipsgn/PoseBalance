"""Fixed training-only yaw augmentation and paired FT-1 validation report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import (
    BATCH, DIRECTIONS, EPOCHS, GROUPS, fit_jobs, f1_summary, read_inner_rows, train_inner, validate_plan,
)
from scripts.train_tab3_cloud import SPLITS, WINDOW_SIZE, _load_source_bundle
from src.tab3_coach.angles_2d import REHAB24_TRIPLETS, compute_angles_rehab2d
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness

YAWS = (-60, -30, 30, 60)
ANGLES = 9
EPS = 1e-8
METHODS = ("raw", "parent", "augmented")
SEGMENTS = tuple({pair for a, b, c in REHAB24_TRIPLETS for pair in ((a, b), (b, c))})


def project_views(xyz, clean):
    """Return projected angles and valid causal endpoints for each fixed yaw."""
    xyz = xyz[:, :, :3].astype(np.float64, copy=False)
    n = len(xyz)
    if xyz.ndim != 3 or xyz.shape[1] < 24 or clean.shape != (n,):
        raise ValueError("Unexpected 3D joint or clean-mask shape")
    angles = np.zeros((n, len(YAWS), ANGLES), dtype=np.float32)
    eligible = np.zeros((n, len(YAWS)), dtype=bool)
    finite = np.isfinite(xyz).all(axis=(1, 2))
    good = clean & finite
    anchor = xyz[np.flatnonzero(good)[:30]]
    if len(anchor) < 30:
        return angles, eligible
    shoulder = np.median((anchor[:, 7] - anchor[:, 12])[:, [0, 2]], axis=0)
    norm = np.linalg.norm(shoulder)
    if norm <= EPS:
        return angles, eligible
    shoulder /= norm
    for i, deg in enumerate(YAWS):
        theta = np.deg2rad(deg)
        axis = np.array(((np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta)))) @ shoulder
        p = np.stack((xyz[..., [0, 2]] @ axis, -xyz[..., 1]), axis=-1)
        stable = good.copy()
        for a, b in SEGMENTS:
            stable &= np.linalg.norm(p[:, a] - p[:, b], axis=-1) > EPS
        trunk = (p[:, 7] + p[:, 12] - p[:, 16] - p[:, 21]) * 0.5
        stable &= np.linalg.norm(trunk, axis=-1) > EPS
        angles[stable, i] = compute_angles_rehab2d(p[stable])
        if n >= WINDOW_SIZE:
            eligible[WINDOW_SIZE - 1 :, i] = np.lib.stride_tricks.sliding_window_view(stable, WINDOW_SIZE).all(axis=1)
    return angles, eligible


class BatchYawReplacement:
    def __init__(self, projected, eligible, target, seed, ledger):
        self.projected = projected
        self.eligible = eligible
        self.target = target
        self.rng = np.random.default_rng(seed)
        self.ledger = ledger
        self.steps = self.samples = self.replaced = 0
        self.yaw_counts = np.zeros(len(YAWS), dtype=int)

    def __call__(self, ids, x, y):
        self.steps += 1
        self.samples += len(ids)
        options = np.flatnonzero(self.eligible[ids].any(axis=1))
        count = min(len(ids) // 4, len(options))
        if not count:
            return
        selected = self.rng.choice(options, count, replace=False)
        frames = ids[selected]
        scores = self.rng.random((count, len(YAWS)))
        scores[~self.eligible[frames]] = -1
        yaw = scores.argmax(axis=1)
        history = frames[:, None] - np.arange(WINDOW_SIZE - 1, -1, -1)
        x[selected, :, :ANGLES] = self.projected[history, yaw[:, None]] / np.float32(180)
        y[selected] = self.target[frames] - self.projected[frames, yaw]
        self.replaced += count
        self.yaw_counts += np.bincount(yaw, minlength=len(YAWS))

    def save_stats(self, job):
        if not self.replaced:
            raise ValueError(f"No eligible augmentation in {job}")
        entry = {"job": job, "steps": self.steps, "samples": self.samples,
                 "replaced": self.replaced, "yaw_counts": self.yaw_counts.tolist()}
        self.ledger.write(json.dumps(entry) + "\n")
        self.ledger.flush()


def score_rep(raw, residual, rep):
    adjusted = np.clip(raw + 0.5 * residual, 0, 180)
    adjusted[:, 8] = raw[:, 8]
    exercise, subtype = rep["exercise_id"], rep["subtype"]
    return {
        "raw": evaluate_rep_correctness(exercise, raw, subtype)["correct"],
        "augmented": evaluate_rep_correctness(exercise, adjusted, subtype)["correct"],
    }


def fit(data, cache, out, recordings, *, project_recording=None):
    bundle = _load_source_bundle("gate_b", data, cache)
    out.mkdir(parents=True, exist_ok=False)
    projection_cache = {}
    with ZipFile(data / "3d_joints.zip") as archive, (out/"augmentation_ledger.jsonl").open("x", encoding="utf-8") as ledger:
        def factory(job, train, seed):
            pieces = []
            for rec in train:
                video, cam = rec["video_id"], rec["camera"]
                key = video, cam
                if key not in projection_cache:
                    exercise = rec["reps"][0]["exercise_id"]
                    with archive.open(f"Ex{exercise}/{video}-30fps.npy") as stream:
                        xyz = np.load(stream, allow_pickle=False)[:len(rec["raw"])]
                    projection_cache[key] = (project_views(xyz, rec["lw"] > 0) if project_recording is None
                                             else project_recording(xyz, rec))
                pieces.append(projection_cache[key])
            projected, eligible = (np.concatenate(part) for part in zip(*pieces))
            return BatchYawReplacement(projected, eligible, np.concatenate([r["gt3d"] for r in train]), seed, ledger)

        train_inner(bundle, recordings, out, make_transform=factory, predict_rep=score_rep)
    print("Finished 18 augmentation fits; outer test was not scored", flush=True)


def attach_control(rows, controls, recordings, *, source_key, output_key):
    original = read_inner_rows(controls, recordings)
    identity = ("job", "seed", "person", "video", "camera", "lo", "hi", "exercise_id",
                "subtype", "correctness", "mocap_erroneous", "raw")
    key = lambda row: tuple(row[k] for k in identity)
    control = {key(r): r[source_key] for r in original}
    if len(control) != len(rows) or {key(r) for r in rows} != control.keys():
        raise ValueError("Archived control and augmentation validation rows differ")
    for r in rows:
        r[output_key] = control[key(r)]


def paired_inner_rows(out, controls, recordings):
    rows = read_inner_rows(out, recordings)
    attach_control(rows, controls, recordings, source_key="parent", output_key="parent")
    return rows


def compare(out, controls, recordings, plan, *, yaw_controls=None):
    rows = paired_inner_rows(out, controls, recordings)
    methods = METHODS
    if yaw_controls is not None:
        attach_control(rows, yaw_controls, recordings, source_key="augmented", output_key="yaw_only")
        methods = ("raw", "parent", "yaw_only", "augmented")
    ledger = [json.loads(line) for line in (out/"augmentation_ledger.jsonl").read_text().splitlines()]
    jobs = list(fit_jobs(recordings))
    if len(ledger) != 18:
        raise ValueError("Expected 18 augmentation ledger entries")
    for entry, job in zip(ledger, jobs):
        steps = EPOCHS * ((entry["samples"] // EPOCHS + BATCH - 1) // BATCH)
        if (entry["job"] != job[0] or entry["samples"] % EPOCHS or entry["steps"] != steps
                or not 0 < entry["replaced"] <= entry["samples"] // 4
                or sum(entry["yaw_counts"]) != entry["replaced"]):
            raise ValueError(f"Augmentation budget mismatch for {entry['job']}")
    report = summarize_inner_comparison(rows, plan, methods)
    report["augmentation"] = ledger
    return report


def summarize_inner_comparison(rows, plan, methods):
    pooled = f1_summary(rows, methods)
    if pooled["all"]["counts"] != [2144] * 3 or pooled["clean"]["counts"] != [2114] * 3:
        raise ValueError("Unexpected all/clean coverage")
    directions = {f"{src}_to_{dst}": f1_summary([r for r in rows if r["camera"] == dst], methods)
                  for src, dst in DIRECTIONS}
    outer_selection = {}
    for mapping in plan["outer_fold_mapping"]:
        outer = mapping["outer_test_subject"]
        subjects = set(mapping["inner_validation_subjects"])
        number = next(i for i, g in enumerate(GROUPS, 1) if outer in g)
        block = [r for r in rows if r["job"].startswith(f"g{number}_") and r["person"] in subjects]
        if {r["person"] for r in block} != subjects or outer in subjects:
            raise ValueError("Outer test subject in selection")
        metrics = f1_summary(block, methods)
        passed = all(m["augmented"]["mean"] > max(m["raw"]["mean"], m["parent"]["mean"]) for m in metrics.values())
        outer_selection[outer] = {"validation_subjects": sorted(subjects),
                                  "candidate_beats_both": passed, "scores": metrics}
        if "yaw_only" in methods:
            outer_selection[outer]["candidate_beats_all_three"] = passed and all(
                m["augmented"]["mean"] > m["yaw_only"]["mean"] for m in metrics.values()
            )
    return {"outer_test_scored": False, "fit_count": 18, "pooled": pooled, "by_direction": directions,
            "outer_fold_validation_only": outer_selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "report"))
    for name in ("plan", "out", "data", "cache", "controls"):
        parser.add_argument(f"--{name}", type=Path, required=name in {"plan", "out"})
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    if (plan["projection"]["yaw_degrees_relative_to_heading"] != list(YAWS)
            or plan["projection"]["pitch_degrees"] != 0 or plan["projection"]["roll_degrees"] != 0
            or plan["training"]["epochs"] != EPOCHS or plan["training"]["batch_size"] != BATCH):
        raise ValueError("Augmentation settings changed")
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": plan["training"]["new_fit_cap"],
                                "test_scored": False}, SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    if args.mode == "fit":
        if args.data is None or args.cache is None:
            parser.error("fit requires --data and --cache")
        fit(args.data, args.cache, args.out, recordings)
    else:
        if args.controls is None:
            parser.error("report requires --controls")
        report = compare(args.out, args.controls, recordings, plan)
        (args.out/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("Compared 18 paired validation fits; outer test was not scored", flush=True)


if __name__ == "__main__":
    main()
