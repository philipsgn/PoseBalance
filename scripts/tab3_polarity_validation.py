"""Zero-fit one-way label correction on paired archived FT-1 inner predictions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_exercise_routing import cross_fit
from scripts.tab3_lunge_validation import DIRECTIONS, SEEDS, f1_summary, validate_plan
from scripts.tab3_multiview_validation import attach_control, paired_inner_rows
from scripts.train_tab3_cloud import SPLITS

METHODS = ("raw", "parent", "yaw_only", "offset", "routed")
OPTIONS = ("promote_only", "demote_only")


def allow_one_way(raw, offset):
    return {"promote_only": max(raw, offset), "demote_only": min(raw, offset)}


def score_key(metrics, method):
    return tuple(metrics[scope][method]["mean"] for scope in ("clean", "all"))


def select_polarity(rows):
    directional = []
    for _, camera in DIRECTIONS:
        block = [r for r in rows if r["camera"] == camera]
        if any({r["correctness"] for r in block if r["seed"] == seed and not r["mocap_erroneous"]} != {0, 1}
               for seed in SEEDS):
            return "raw"
        directional.append(f1_summary(block, ("raw", *OPTIONS)))
    pooled = f1_summary(rows, ("raw", *OPTIONS))
    eligible = []
    for option in OPTIONS:
        if (all(v[option]["mean"] > v["raw"]["mean"] for v in pooled.values())
                and all(v[option]["mean"] >= v["raw"]["mean"] for direction in directional for v in direction.values())):
            eligible.append((score_key(pooled, option), option))
    eligible.sort(reverse=True)
    if not eligible or (len(eligible) > 1 and eligible[0][0] == eligible[1][0]):
        return "raw"
    return eligible[0][1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "offset", "parent", "yaw", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    if plan["new_gpu_fits"] != 0 or plan["outer_test_scored"] or set(plan["policies"]) != {"raw", *OPTIONS}:
        raise ValueError("Frozen polarity plan changed")
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": 18, "test_scored": False},
                               SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    rows = paired_inner_rows(args.offset, args.parent, recordings)
    attach_control(rows, args.yaw, recordings, source_key="augmented", output_key="yaw_only")
    for row in rows:
        row["offset"] = row["augmented"]
        row.update(allow_one_way(row["raw"], row["offset"]))
    for _, camera in DIRECTIONS:
        for seed in SEEDS:
            block = [r for r in rows if r["camera"] == camera and r["seed"] == seed]
            if (len(block), sum(r["mocap_erroneous"] for r in block)) != (1072, 15):
                raise ValueError("Archived rep coverage or 15-rep mask changed")
    pooled, folds = cross_fit(rows, plan, select=select_polarity, methods=METHODS)
    for fold in folds.values():
        fold["candidate_beats_all_four"] = all(
            v["routed"]["mean"] > max(v[m]["mean"] for m in METHODS if m != "routed")
            for v in fold["scores"].values()
        )
    counts = Counter(route for fold in folds.values() for inner in fold["routes_by_inner_subject"].values()
                     for route in inner["routes"].values())
    by_direction = {}
    for src, dst in DIRECTIONS:
        block = [r for r in pooled if r["camera"] == dst]
        by_direction[f"{src}_to_{dst}"] = {"scores": f1_summary(block, METHODS), "changes": {
            scope: sum(r["routed"] != r["raw"] and (scope == "all" or not r["mocap_erroneous"]) for r in block)
            for scope in ("all", "clean")
        }}
    result = {"outer_test_scored": False, "new_gpu_fits": 0, "split_sha256": plan["split_sha256"],
              "pooling": "paired rep occurrences across overlapping inner subsets",
              "route_counts": dict(counts), "pooled": f1_summary(pooled, METHODS), "by_direction": by_direction,
              "outer_fold_validation_only": folds}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Compared four paired controls on {len(folds)} cross-fitted inner subsets: {args.output}", flush=True)


if __name__ == "__main__":
    main()
