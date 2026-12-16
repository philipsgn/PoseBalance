"""Preregistered FT-1 frame-weighting fit and paired inner validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import BATCH, EPOCHS, fit_jobs, train_inner, validate_plan
from scripts.tab3_multiview_validation import attach_control, paired_inner_rows, score_rep, summarize_inner_comparison
from scripts.train_tab3_cloud import SPLITS, _load_source_bundle

RADIUS = 2
MULTIPLIER = 2


def event_indices(exercise, angles, subtype):
    le, re, ls, rs, lh, rh, lk, rk = angles[:, :8].T
    elbows = (le + re) / 2
    def nearest_quantile(values, q):
        return int(np.abs(values - np.quantile(values, q)).argmin())
    if exercise == 1:
        active_elbow = re if "right" in subtype else le if "left" in subtype else np.maximum(le, re)
        active_shoulder = rs if "right" in subtype else ls if "left" in subtype else np.maximum(ls, rs)
        return nearest_quantile(active_elbow, .5), active_shoulder.argmax()
    if exercise == 2:
        return elbows.argmin(), elbows.argmax(), (ls + rs).argmax(), nearest_quantile(np.abs(ls - rs), .5)
    if exercise == 3:
        return elbows.argmin(), elbows.argmax(), np.minimum(lh, rh).argmin(), np.minimum(lk, rk).argmin()
    if exercise == 4:
        return np.minimum(lh, rh).argmin(), np.minimum(lk, rk).argmin()
    if exercise == 5:
        return np.minimum(lk, rk).argmin(), np.maximum(lk, rk).argmax()
    if exercise == 6:
        return (lk + rk).argmin(), nearest_quantile(np.abs(lk - rk), .9)
    raise ValueError(f"Unsupported exercise {exercise}")


def event_weights(recording):
    original = recording["lw"]
    selected = np.zeros(len(original), dtype=bool)
    for rep in recording["reps"]:
        if rep["mocap_erroneous"]:
            continue
        lo, hi = rep["lo"], rep["hi"]
        frames = np.flatnonzero(original[lo:hi] > 0) + lo
        if not len(frames):
            continue
        events = event_indices(int(rep["exercise_id"]), recording["gt3d"][frames], rep["subtype"].lower())
        for frame in frames[list(events)]:
            selected[max(lo, frame - RADIUS):min(hi, frame + RADIUS + 1)] = True
    return np.where(selected, original * MULTIPLIER, original)


class EventReweighter:
    def __init__(self, ledger):
        self.ledger = ledger
        self.cache = {}

    def weights(self, train):
        buffers = []
        for r in train:
            key = r["video_id"], r["camera"]
            if key not in self.cache:
                self.cache[key] = event_weights(r)
            buffers.append(self.cache[key])
        return np.concatenate(buffers)

    def save_stats(self, job, train, stats):
        doubled = sum(int(np.count_nonzero(self.cache[r["video_id"], r["camera"]] > r["lw"])) for r in train)
        if not doubled:
            raise ValueError(f"No eligible event frames in {job}")
        sources = sorted(f'{r["video_id"]}/{r["camera"]}' for r in train)
        self.ledger.write(json.dumps({"job": job, "doubled_frames": doubled, "sources": sources, **stats}) + "\n")
        self.ledger.flush()


def compare(out, parent, yaw, offset, budget, recordings, plan):
    rows = paired_inner_rows(out, parent, recordings)
    attach_control(rows, yaw, recordings, source_key="augmented", output_key="yaw_only")
    attach_control(rows, offset, recordings, source_key="augmented", output_key="source_offset")
    ledger = [json.loads(line) for line in (out/"weight_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = list(fit_jobs(recordings))
    if len(ledger) != 18 or len(jobs) != 18:
        raise ValueError("Expected exactly 18 event-weighted fits")
    for entry, (job, _, src, _, _, train_ids, _) in zip(ledger, jobs):
        if (entry["job"] != job or entry["sources"] != sorted(f"{v}/{src}" for v in train_ids)
                or any(entry[k] != budget[job][k] for k in ("samples", "steps"))
                or not 0 < entry["doubled_frames"] <= entry["samples"] // EPOCHS):
            raise ValueError(f"Event-weight budget or source mismatch in {job}")
    result = summarize_inner_comparison(rows, plan, ("raw", "parent", "yaw_only", "source_offset", "augmented"))
    for entry in result["outer_fold_validation_only"].values():
        entry["candidate_beats_all_four"] = all(
            m["augmented"]["mean"] > max(m[method]["mean"] for method in ("raw", "parent", "yaw_only", "source_offset"))
            for m in entry["scores"].values()
        )
    result["event_weight_fits"] = ledger
    result["split_sha256"] = plan["split_sha256"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "report"))
    for arg in ("plan", "out", "data", "cache", "parent", "yaw", "offset", "budget", "report"):
        p.add_argument(f"--{arg}", type=Path, required=arg in {"plan", "out"})
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    settings = plan["training"]
    if (settings["epochs"] != EPOCHS or settings["batch_size"] != BATCH or settings["augmentation"]
            or settings["model"] != "Residual MLP" or plan["outer_test_scored"]
            or plan["events"]["window_frames_each_side"] != RADIUS):
        raise ValueError("Event-weight study settings changed")
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": settings["new_gpu_fits_cap"], "test_scored": False},
                               SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    if args.mode == "fit":
        if args.data is None or args.cache is None:
            p.error("fit requires --data and --cache")
        bundle = _load_source_bundle("gate_b", args.data, args.cache)
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out/"weight_ledger.jsonl").open("x", encoding="utf-8") as ledger:
            train_inner(bundle, recordings, args.out, predict_rep=score_rep, reweighter=EventReweighter(ledger))
        print("Finished 18 limb-event fits; outer test was not scored", flush=True)
    else:
        if any(getattr(args, k) is None for k in ("parent", "yaw", "offset", "budget", "report")):
            p.error("report requires --parent, --yaw, --offset, --budget and --report")
        budget = json.loads(args.budget.read_text(encoding="utf-8"))
        summary = compare(args.out, args.parent, args.yaw, args.offset, budget, recordings, plan)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(f"Verified 18 paired inner fits against four controls: {args.report}", flush=True)


if __name__ == "__main__":
    main()
