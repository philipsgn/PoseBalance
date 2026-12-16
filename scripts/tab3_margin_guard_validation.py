"""Cross-fit a global raw-angle margin guard on frozen FT-1 inner predictions."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import DIRECTIONS, GROUPS, SEEDS, f1_summary, validate_plan
from scripts.tab3_multiview_validation import attach_control, paired_inner_rows
from scripts.train_tab3_cloud import SPLITS
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness

GUARDS = {"guard_3": 3.0, "guard_6": 6.0}
CONTROLS = ("raw", "parent", "yaw_only", "source_offset", "augmented")
METHODS = (*CONTROLS, "routed")
EXPECTED_CHOICES = ["raw for every rep", "use limb-event label only if abs(raw margin) > 3 degrees",
                    "use limb-event label only if abs(raw margin) > 6 degrees"]


def raw_margin(exercise, angles, subtype):
    """Signed distance to the weakest raw rep check, using the frozen FSM rules."""
    le, re, ls, rs, lh, rh, lk, rk, tr = np.asarray(angles, dtype=np.float32).T
    subtype = subtype.lower()
    if exercise == 1:
        if "right" in subtype:
            elbow, shoulder = re, rs
        elif "left" in subtype:
            elbow, shoulder = le, ls
        else:
            elbow, shoulder = np.maximum(le, re), np.maximum(ls, rs)
        return min(np.percentile(elbow, 50) - 148, shoulder.max() - 118, 16 - tr.max())
    if exercise == 2:
        elbows = 0.5 * (le + re)
        return min(95 - elbows.min(), elbows.max() - 142, (0.5 * (ls + rs)).max() - 135,
                   22 - np.median(np.abs(ls - rs)), 15 - tr.max())
    if exercise == 3:
        elbows = 0.5 * (le + re)
        return min(72 - elbows.min(), elbows.max() - 148,
                   min(lh.min(), rh.min(), lk.min(), rk.min()) - 145)
    if exercise == 4:
        return min(148 - np.minimum(lh, rh).min(), np.minimum(lk, rk).min() - 138, 22 - tr.max())
    if exercise == 5:
        return min(102 - np.minimum(lk, rk).min(), np.maximum(lk, rk).max() - 145, 22 - tr.max())
    if exercise == 6:
        knee = (0.5 * (lk + rk)).min()
        return min(knee - 58, 105 - knee, 22 - np.percentile(np.abs(lk - rk), 90), 46 - tr.max())
    raise ValueError(f"Unrecognized exercise {exercise}")


def attach_margins(rows, cache_zip):
    views, measured = {}, {}
    with ZipFile(cache_zip) as archive:
        for row in rows:
            view = row["video"], row["camera"]
            if view not in views:
                with np.load(BytesIO(archive.read(f"{view[0]}-{view[1]}.npz")), allow_pickle=False) as packed:
                    angles, mask = packed["angles9"], packed["valid_mask"]
                if angles.shape != (len(mask), 9) or not np.isin(mask, [0, 1]).all():
                    raise ValueError(f"Invalid Gate B cache for {view}")
                views[view] = angles, mask.astype(bool)
            lo, hi = row["lo"], row["hi"]
            exercise, subtype = row["exercise_id"], row["subtype"]
            identity = (*view, lo, hi, exercise, subtype)
            if identity not in measured:
                angles, valid = views[view]
                if not 0 <= lo < hi <= len(angles):
                    raise ValueError(f"Invalid rep bounds for {identity}")
                rep = angles[lo:hi][valid[lo:hi]]
                if not len(rep) or not np.isfinite(rep).all():
                    raise ValueError(f"Invalid raw angles for {identity}")
                label = evaluate_rep_correctness(exercise, rep, subtype)["correct"]
                margin = float(raw_margin(exercise, rep, subtype))
                if margin != 0 and int(margin > 0) != label:
                    raise ValueError(f"Raw margin disagrees with frozen FSM for {identity}")
                measured[identity] = label, abs(margin)
            label, magnitude = measured[identity]
            if row["raw"] != label:
                raise ValueError(f"Archived raw label mismatch for {identity}")
            for key, cutoff in GUARDS.items():
                row[key] = row["augmented"] if magnitude > cutoff else row["raw"]
    return len(views), len(measured)


def select_guard(rows):
    methods = ("raw", *GUARDS)
    directional = []
    for _, camera in DIRECTIONS:
        block = [r for r in rows if r["camera"] == camera]
        if any({r["correctness"] for r in block if r["seed"] == seed and not r["mocap_erroneous"]} != {0, 1}
               for seed in SEEDS):
            return "raw"
        directional.append(f1_summary(block, methods))
    pooled = f1_summary(rows, methods)
    eligible = []
    for option in GUARDS:
        if (all(v[option]["mean"] > v["raw"]["mean"] for v in pooled.values())
                and all(v[option]["mean"] >= v["raw"]["mean"] for d in directional for v in d.values())):
            eligible.append(((pooled["clean"][option]["mean"], pooled["all"][option]["mean"]), option))
    eligible.sort(reverse=True)
    if not eligible or (len(eligible) == 2 and eligible[0][0] == eligible[1][0]):
        return "raw"
    return eligible[0][1]


def cross_fit_guard(rows, plan):
    pooled, folds = [], {}
    for mapping in plan["outer_fold_mapping"]:
        outer = mapping["outer_test_subject"]
        peers = set(mapping["inner_validation_subjects"])
        number = next(i for i, group in enumerate(GROUPS, 1) if outer in group)
        block = [r for r in rows if r["job"].startswith(f"g{number}_") and r["person"] in peers]
        if outer in peers or {r["person"] for r in block} != peers:
            raise ValueError(f"Unexpected inner subjects in subset {outer}")
        decisions, held_rows = {}, []
        for held in sorted(peers, key=int):
            selectors = peers - {held}
            selection = [r for r in block if r["person"] in selectors]
            if {r["person"] for r in selection} != selectors:
                raise ValueError("Selection subjects do not match the frozen inner mapping")
            choice = select_guard(selection)
            decisions[held] = {"selection_subjects": sorted(selectors, key=int), "choice": choice}
            held_rows.extend({**r, "routed": r[choice]} for r in block if r["person"] == held)
        scores = f1_summary(held_rows, METHODS)
        folds[outer] = {"by_inner_subject": decisions, "scores": scores,
                        "candidate_beats_both": all(v["routed"]["mean"] > max(v[m]["mean"] for m in ("raw", "parent"))
                                                    for v in scores.values()),
                        "candidate_beats_all_five": all(v["routed"]["mean"] > max(v[m]["mean"] for m in CONTROLS)
                                                        for v in scores.values())}
        pooled.extend(held_rows)
    return pooled, folds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "limb-event", "parent", "yaw", "offset", "cache-zip", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    if plan["new_gpu_fits"] or plan["outer_test_scored"] or plan["choices"] != EXPECTED_CHOICES:
        raise ValueError("Frozen margin-guard plan changed")
    recs = validate_plan({**plan, "distinct_inner_fits_cap": 18, "test_scored": False},
                         SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    rows = paired_inner_rows(args.limb_event, args.parent, recs)
    attach_control(rows, args.yaw, recs, source_key="augmented", output_key="yaw_only")
    attach_control(rows, args.offset, recs, source_key="augmented", output_key="source_offset")
    for _, camera in DIRECTIONS:
        for seed in SEEDS:
            scoped = [r for r in rows if r["camera"] == camera and r["seed"] == seed]
            if (len(scoped), sum(r["mocap_erroneous"] for r in scoped)) != (1072, 15):
                raise ValueError("Frozen rep count or 15-rep clean mask changed")
    view_count, rep_count = attach_margins(rows, args.cache_zip)
    if (view_count, rep_count) != (130, 2144):
        raise ValueError("Frozen Gate B view/rep coverage changed")
    pooled, folds = cross_fit_guard(rows, plan)
    choices = Counter(v["choice"] for f in folds.values() for v in f["by_inner_subject"].values())
    directions = {}
    for src, dst in DIRECTIONS:
        block = [r for r in pooled if r["camera"] == dst]
        directions[f"{src}_to_{dst}"] = {"scores": f1_summary(block, METHODS), "changed_vs_raw": {
            scope: sum(r["routed"] != r["raw"] and (scope == "all" or not r["mocap_erroneous"]) for r in block)
            for scope in ("all", "clean")
        }}
    result = {"outer_test_scored": False, "new_gpu_fits": 0, "split_sha256": plan["split_sha256"],
              "paired_source_rows": len(rows), "gate_b_views_verified": view_count, "rep_views_verified": rep_count,
              "pooling": "matched rep occurrences across overlapping inner subsets", "choices": dict(choices),
              "pooled": f1_summary(pooled, METHODS), "by_direction": directions,
              "outer_fold_validation_only": folds}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Verified raw labels for {rep_count} rep-views; scored {len(folds)} inner subsets: {args.output}")


if __name__ == "__main__":
    main()
