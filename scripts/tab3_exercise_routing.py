"""Cross-fit a single raw/augmentation route per exercise on archived inner rows."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import DIRECTIONS, GROUPS, SEEDS, f1_summary, validate_plan
from scripts.tab3_multiview_validation import paired_inner_rows
from scripts.train_tab3_cloud import SPLITS
from src.tab3_coach.angles_2d import EXERCISE_META

METHODS = ("raw", "parent", "routed")


def route_for_exercise(rows):
    for _, camera in DIRECTIONS:
        block = [r for r in rows if r["camera"] == camera]
        if any({r["correctness"] for r in block if r["seed"] == seed and not r["mocap_erroneous"]} != {0, 1}
               for seed in SEEDS):
            return "raw"
        metrics = f1_summary(block, ("raw", "augmented"))
        if any(m["augmented"]["mean"] <= m["raw"]["mean"] for m in metrics.values()):
            return "raw"
    return "augmented"


def cross_fit(rows, plan, *, select=route_for_exercise, methods=METHODS):
    pooled_rows = []
    outer_results = {}
    for mapping in plan["outer_fold_mapping"]:
        outer = mapping["outer_test_subject"]
        allowed = set(mapping["inner_validation_subjects"])
        if outer in allowed:
            raise ValueError("Outer test subject allowed in routing")
        number = next(i for i, group in enumerate(GROUPS, 1) if outer in group)
        block = [r for r in rows if r["job"].startswith(f"g{number}_") and r["person"] in allowed]
        if {r["person"] for r in block} != allowed:
            raise ValueError(f"Missing inner validation data for outer subject {outer}")
        fold_rows, fold_routes = [], {}
        for person in sorted(allowed, key=int):
            selection = [r for r in block if r["person"] != person]
            if {r["person"] for r in selection} != allowed - {person}:
                raise ValueError("Routing selection contains incorrect subjects")
            routes = {exercise: select([r for r in selection if r["exercise_id"] == exercise])
                      for exercise in EXERCISE_META}
            fold_routes[person] = {"selection_subjects": sorted(allowed - {person}, key=int), "routes": routes}
            fold_rows.extend({**r, "routed": r[routes[r["exercise_id"]]]} for r in block if r["person"] == person)
        metrics = f1_summary(fold_rows, methods)
        passed = all(v["routed"]["mean"] > max(v["raw"]["mean"], v["parent"]["mean"]) for v in metrics.values())
        outer_results[outer] = {"routes_by_inner_subject": fold_routes, "scores": metrics, "candidate_beats_both": passed}
        pooled_rows.extend(fold_rows)
    return pooled_rows, outer_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "augmentation", "controls", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": plan["training"]["new_fit_cap"],
                                "test_scored": False}, SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    rows = paired_inner_rows(args.augmentation, args.controls, recordings)
    # Check the frozen source coverage before the same row is reused across validation subsets.
    for _, camera in DIRECTIONS:
        for seed in SEEDS:
            block = [r for r in rows if r["camera"] == camera and r["seed"] == seed]
            if (len(block), sum(r["mocap_erroneous"] for r in block)) != (1072, 15):
                raise ValueError("Archived rep coverage or 15-rep mask changed")
    pooled_rows, outer = cross_fit(rows, plan)
    route_counts = Counter(route for fold in outer.values() for item in fold["routes_by_inner_subject"].values()
                           for route in item["routes"].values())
    result = {
        "outer_test_scored": False, "new_gpu_fits": 0, "split_sha256": plan["split_sha256"],
        "pooling": "paired rep occurrences across overlapping inner subsets; repeats are not independent",
        "route_counts": dict(route_counts), "changed_rep_occurrences": sum(r["routed"] != r["raw"] for r in pooled_rows),
        "pooled": f1_summary(pooled_rows, METHODS),
        "by_direction": {f"{src}_to_{dst}": f1_summary([r for r in pooled_rows if r["camera"] == dst], METHODS)
                         for src, dst in DIRECTIONS},
        "outer_fold_validation_only": outer,
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Scored {len(outer)} cross-fitted inner subsets on CPU: {args.output}", flush=True)


if __name__ == "__main__":
    main()
