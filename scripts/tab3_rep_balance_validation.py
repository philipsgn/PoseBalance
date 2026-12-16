"""FT-1 duration-balanced source-only MSE and paired inner validation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import BATCH, EPOCHS, fit_jobs, train_inner, validate_plan
from scripts.tab3_multiview_validation import paired_inner_rows, score_rep, summarize_inner_comparison
from scripts.train_tab3_cloud import SPLITS, _load_source_bundle

CAP = (0.5, 2.0)


def balance_recordings(train):
    """Cap per-rep factors and preserve total loss weight within each exercise."""
    by_exercise = defaultdict(list)
    weights = [None] * len(train)
    for index, rec in enumerate(train):
        exercises = {int(rep["exercise_id"]) for rep in rec["reps"]}
        if len(exercises) != 1:
            raise ValueError("Expected one exercise per recording")
        by_exercise[exercises.pop()].append((index, rec))
    audit = {}
    for exercise, recordings in by_exercise.items():
        intervals = []
        for index, rec in recordings:
            active = rec["lw"] > 0
            for rep in rec["reps"]:
                lo, hi = rep["lo"], rep["hi"]
                count = int(active[lo:hi].sum())
                if rep["mocap_erroneous"]:
                    if count:
                        raise ValueError("Erroneous rep entered source training")
                    continue
                if count:
                    intervals.append((index, lo, hi, count))
        if not intervals:
            raise ValueError(f"No clean eligible repetitions for exercise {exercise}")
        median = float(np.median([r[3] for r in intervals]))
        sums = {index: np.zeros(len(rec["lw"]), dtype=np.float64) for index, rec in recordings}
        counts = {index: np.zeros(len(rec["lw"]), dtype=np.int32) for index, rec in recordings}
        clipped = 0
        for index, lo, hi, n in intervals:
            ratio = median / n
            clipped += int(not CAP[0] <= ratio <= CAP[1])
            sums[index][lo:hi] += np.clip(ratio, *CAP)
            counts[index][lo:hi] += 1
        original_mass = adjusted_mass = 0.0
        for index, rec in recordings:
            original = rec["lw"]
            active = original > 0
            if np.any(counts[index][active] == 0):
                raise ValueError("Eligible source frame lacks a clean repetition")
            factor = np.divide(sums[index], counts[index], out=np.ones_like(sums[index]), where=counts[index] > 0)
            weights[index] = original * factor
            original_mass += float(original.sum(dtype=np.float64))
            adjusted_mass += float(weights[index].sum(dtype=np.float64))
        normalization = original_mass / adjusted_mass
        nonzero = []
        for index, rec in recordings:
            weights[index] = (weights[index] * normalization).astype(np.float32)
            active = rec["lw"] > 0
            if not np.array_equal(weights[index] > 0, active):
                raise ValueError("Repetition balancing changed the frozen mask")
            nonzero.append(weights[index][active])
        nonzero = np.concatenate(nonzero)
        final_mass = float(nonzero.sum(dtype=np.float64))
        if not np.isclose(final_mass, original_mass, rtol=1e-7, atol=1e-6):
            raise ValueError("Exercise weight mass changed")
        audit[str(exercise)] = {
            "eligible_reps": len(intervals), "median_valid_frames": median,
            "clipped_reps": clipped, "clipped_fraction": clipped / len(intervals),
            "eligible_frames": int(nonzero.size), "mass_before": original_mass, "mass_after": final_mass,
            "weight_range": [float(nonzero.min()), float(nonzero.max())],
        }
    return np.concatenate(weights), audit


class RepBalanceReweighter:
    def __init__(self, ledger):
        self.ledger = ledger
        self.cache = {}
        self.audit = None

    def weights(self, train):
        key = tuple((r["video_id"], r["camera"]) for r in train)
        if key not in self.cache:
            self.cache[key] = balance_recordings(train)
        weights, self.audit = self.cache[key]
        return weights

    def save_stats(self, job, train, stats):
        sources = sorted(f'{r["video_id"]}/{r["camera"]}' for r in train)
        self.ledger.write(json.dumps({"job": job, "sources": sources, "exercises": self.audit, **stats}) + "\n")
        self.ledger.flush()


def compare(out, parent, budget, recordings, plan):
    rows = paired_inner_rows(out, parent, recordings)
    ledger = [json.loads(line) for line in (out/"weight_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = list(fit_jobs(recordings))
    if len(ledger) != 18 or len(jobs) != 18:
        raise ValueError("Expected exactly 18 repetition-balanced fits")
    for entry, (job, _, src, _, _, train_ids, _) in zip(ledger, jobs):
        exercise_audit = entry["exercises"]
        if (entry["job"] != job or entry["sources"] != sorted(f"{v}/{src}" for v in train_ids)
                or any(entry[k] != budget[job][k] for k in ("samples", "steps"))
                or set(exercise_audit) != set("123456")
                or EPOCHS * sum(r["eligible_frames"] for r in exercise_audit.values()) != entry["samples"]
                or any(not np.isclose(r["mass_before"], r["mass_after"], rtol=1e-7, atol=1e-6)
                       for r in exercise_audit.values())):
            raise ValueError(f"Repetition-balance budget or source mismatch in {job}")
    result = summarize_inner_comparison(rows, plan, ("raw", "parent", "augmented"))
    result["rep_balance_fits"] = ledger
    result["split_sha256"] = plan["split_sha256"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "report"))
    for arg in ("plan", "out", "data", "cache", "parent", "budget", "report"):
        p.add_argument(f"--{arg}", type=Path, required=arg in {"plan", "out"})
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    settings = plan["training"]
    if (settings["epochs"] != EPOCHS or settings["batch_size"] != BATCH or settings["augmentation"]
            or settings["model"] != "Residual MLP" or plan["outer_test_scored"]):
        raise ValueError("Repetition-balance study settings changed")
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": plan["new_gpu_fits_cap"], "test_scored": False},
                               SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    if args.mode == "fit":
        if args.data is None or args.cache is None:
            p.error("fit requires --data and --cache")
        bundle = _load_source_bundle("gate_b", args.data, args.cache)
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out/"weight_ledger.jsonl").open("x", encoding="utf-8") as ledger:
            train_inner(bundle, recordings, args.out, predict_rep=score_rep, reweighter=RepBalanceReweighter(ledger))
        print("Finished 18 repetition-balanced fits; outer test was not scored", flush=True)
    else:
        if any(getattr(args, k) is None for k in ("parent", "budget", "report")):
            p.error("report requires --parent, --budget and --report")
        budget = json.loads(args.budget.read_text(encoding="utf-8"))
        summary = compare(args.out, args.parent, budget, recordings, plan)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(f"Verified 18 paired inner fits against raw and parent: {args.report}", flush=True)


if __name__ == "__main__":
    main()
