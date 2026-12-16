"""Paired FT-1 inner-only input substitution with the frozen repetition FSM."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import DIRECTIONS, SEEDS, read_inner_rows, validate_plan
from scripts.train_tab3_cloud import SPLITS, load_rehab24
from src.tab3_coach.angles_2d import EXERCISE_META, REHAB24_TRIPLETS, compute_angles_rehab2d, compute_angles_rehab3d
from src.tab3_coach.exercise_fsm import CHECKPOINT_LABELS, evaluate_rep_correctness


def common_frames(lo, hi, valid, oracle, mocap=None):
    """Bound the shared indexed interval; MoCap is absent for erroneous reps."""
    n = min(hi, len(valid), len(oracle), len(mocap) if mocap is not None else hi)
    frames = np.arange(lo, max(lo, n), dtype=np.int64)
    keep = valid[frames] & oracle[frames]
    if mocap is not None:
        keep &= mocap[frames]
    return frames[keep]


def usable_pose(points):
    valid = np.isfinite(points).all(axis=(1, 2))
    for a, b, c in REHAB24_TRIPLETS:
        valid &= np.linalg.norm(points[:, a] - points[:, b], axis=1) * np.linalg.norm(
            points[:, c] - points[:, b], axis=1) > 1e-8
    trunk = (points[:, 7] + points[:, 12] - points[:, 16] - points[:, 21]) * 0.5
    return valid & (np.linalg.norm(trunk, axis=1) > 1e-8)


def evaluate(exercise, subtype, angles):
    if not len(angles):
        return None
    value = evaluate_rep_correctness(exercise, angles, subtype)
    return {"label": value["correct"], "checks": value["metrics"]["checkpoints_passed"]}


def score_views(archived, data, cache_path):
    annotations = {(r["video_id"], max(0, r["first_frame"])): r for r in load_rehab24(data)}
    by_rep = defaultdict(list)
    for row in archived:
        by_rep[row["video"], row["camera"], row["lo"]].append(row)
    by_view = defaultdict(list)
    for key, seeds in by_rep.items():
        by_view[key[:2]].append(seeds)
    result = []
    with ZipFile(cache_path) as cache, ZipFile(data/"2d_joints.zip") as oracle_zip, ZipFile(data/"3d_joints.zip") as mocap_zip:
        for (video, camera), view_reps in sorted(by_view.items()):
            with np.load(BytesIO(cache.read(f"{video}-{camera}.npz")), allow_pickle=False) as source:
                raw, mask = source["angles9"], source["valid_mask"]
            if raw.shape != (len(mask), 9) or not np.isin(mask, [0, 1]).all():
                raise ValueError(f"Invalid Gate B view {video}/{camera}")
            valid = mask.astype(bool) & np.isfinite(raw).all(axis=1)
            exercise = view_reps[0][0]["exercise_id"]
            with oracle_zip.open(f"Ex{exercise}/{video}-{camera}-30fps.npy") as f:
                oracle = np.load(f, allow_pickle=False)[:, :, :2]
            with mocap_zip.open(f"Ex{exercise}/{video}-30fps.npy") as f:
                mocap = np.load(f, allow_pickle=False)[:, :, :3]
            oracle_valid, mocap_valid = usable_pose(oracle), usable_pose(mocap)
            for seeds in view_reps:
                row = seeds[0]
                lo, hi = row["lo"], row["hi"]
                subtype, bad = row["subtype"], bool(row["mocap_erroneous"])
                meta = ("job", "seed", "augmented")
                signature = {k: v for k, v in row.items() if k not in meta}
                source = annotations[video, lo]
                if ({r["seed"] for r in seeds} != set(SEEDS) or len(seeds) != len(SEEDS)
                        or any({k: v for k, v in r.items() if k not in meta} != signature for r in seeds)
                        or any(row[k] != source[k] for k in ("exercise_id", "mocap_erroneous", "correctness"))
                        or row["person"] != str(source["person_id"]) or subtype != source["exercise_subtype"]
                        or not 0 <= lo < hi <= min(len(raw), len(mocap))
                        or hi > source["last_frame"] + 1):
                    raise ValueError(f"Archive/annotation mismatch for {video}/{camera}/{lo}")
                original = evaluate(exercise, subtype, raw[lo:hi][valid[lo:hi]])
                if original is None or original["label"] != row["raw"]:
                    raise ValueError(f"Raw baseline differs from archived label for {video}/{camera}/{lo}")
                common = common_frames(lo, hi, valid, oracle_valid, None if bad else mocap_valid)
                result.append({
                    **signature, "rep": source["repetition_number"],
                    "archived_gate_b": original, "archived_valid_frames": int(valid[lo:hi].sum()),
                    "matched_frames": len(common),
                    "gate_b": evaluate(exercise, subtype, raw[common]),
                    "oracle_2d": evaluate(exercise, subtype, compute_angles_rehab2d(oracle[common])) if len(common) else None,
                    "mocap": evaluate(exercise, subtype, compute_angles_rehab3d(mocap[common])) if len(common) and not bad else None,
                    "rep_balance_by_seed": {str(r["seed"]): r["augmented"] for r in seeds},
                })
    return result


def transition_counts(rows, first, second, field, index=None):
    counts = Counter()
    for row in rows:
        a, b = row[first][field], row[second][field]
        if index is not None:
            a, b = a[index], b[index]
        counts[f"{int(a)}_to_{int(b)}"] += 1
    return {k: counts[k] for k in ("0_to_0", "0_to_1", "1_to_0", "1_to_1")}


def summarize(rows, *, exercise=None):
    from sklearn.metrics import f1_score
    output = {}
    for scope in ("all", "clean"):
        original = [r for r in rows if scope == "all" or not r["mocap_erroneous"]]
        paired = [r for r in original if r["gate_b"] is not None]
        methods = ("gate_b", "oracle_2d") if scope == "all" else ("gate_b", "oracle_2d", "mocap")
        comparisons = [("gate_b", "oracle_2d")]
        if scope == "clean":
            comparisons += [("gate_b", "mocap"), ("oracle_2d", "mocap")]
        truth = [r["correctness"] for r in paired]
        positives = [r for r in paired if r["correctness"] == 1]
        report = {
            "archive_reps": len(original), "paired_reps": len(paired), "abstained": len(original) - len(paired),
            "reps_with_frames_removed": sum(r["matched_frames"] < r["archived_valid_frames"] for r in original),
            "raw_labels_changed_on_common_support": sum(r["gate_b"]["label"] != r["raw"] for r in paired),
            "macro_f1": {m: float(f1_score(truth, [r[m]["label"] for r in paired], labels=[0, 1],
                                          average="macro", zero_division=0)) for m in methods},
            "confusion": {m: dict(Counter(f"{r['correctness']}:{r[m]['label']}" for r in paired)) for m in methods},
            "rep_label_transitions": {f"{a}_to_{b}": transition_counts(paired, a, b, "label") for a,b in comparisons},
        }
        if exercise is not None:
            report["checkpoints"] = [{
                "name": ("Knee extension (FSM check 2)" if exercise == 5 and index == 1 else name),
                "failed_on_correct_reps": {m: sum(not r[m]["checks"][index] for r in positives) for m in methods},
                "paired_transitions_on_correct_reps": {
                    f"{a}_to_{b}": transition_counts(positives, a, b, "checks", index) for a,b in comparisons
                },
                "paired_transitions_all_reps_in_scope": {
                    f"{a}_to_{b}": transition_counts(paired, a, b, "checks", index) for a,b in comparisons
                },
            } for index, name in enumerate(CHECKPOINT_LABELS[exercise])]
        output[scope] = report
    return output


def build_report(rows, plan):
    directions = {}
    for src, dst in DIRECTIONS:
        block = [r for r in rows if r["camera"] == dst]
        if len(block) != 1072 or sum(r["mocap_erroneous"] for r in block) != 15:
            raise ValueError("Frozen 1,072 rep scope or 15-rep mask changed")
        harms = Counter()
        for r in block:
            if r["mocap_erroneous"] or r["raw"] != r["correctness"] or r["gate_b"] is None:
                continue
            failures = sum(p != r["correctness"] for p in r["rep_balance_by_seed"].values())
            harms[f"oracle_correct={int(r['oracle_2d']['label'] == r['correctness'])},"
                  f"mocap_correct={int(r['mocap']['label'] == r['correctness'])}"] += failures
        directions[f"{src}_to_{dst}"] = {
            "overall": summarize(block), "exercises": {
                str(i): {"name": meta["name"], **summarize([r for r in block if r["exercise_id"] == i], exercise=i)}
                for i, meta in EXERCISE_META.items()
            }, "rep_balance_harm_occurrences_by_reference_correctness": dict(harms),
        }
    outer = {}
    for mapping in plan["outer_fold_mapping"]:
        subject = mapping["outer_test_subject"]
        peers = set(mapping["inner_validation_subjects"])
        scope = [r for r in rows if r["person"] in peers]
        if subject in peers or {r["person"] for r in scope} != peers:
            raise ValueError("Frozen inner subset membership changed")
        outer[subject] = {
            "inner_subjects": sorted(peers, key=int), "pooled": summarize(scope),
            "by_direction": {f"{src}_to_{dst}": summarize([r for r in scope if r["camera"] == dst])
                             for src, dst in DIRECTIONS},
        }
    return {"outer_test_scored": False, "new_gpu_fits": 0, "split_sha256": plan["split_sha256"],
            "pooling": "one row per archived rep-view; inner subsets overlap and are not independent",
            "pooled": summarize(rows), "by_direction": directions, "outer_fold_validation_only": outer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "archive", "data", "cache", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    if plan["new_gpu_fits"] or plan["outer_test_scored"]:
        raise ValueError("Expected an inner-only CPU audit")
    ids = validate_plan({**plan, "distinct_inner_fits_cap": 18, "test_scored": False},
                        SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    archive = read_inner_rows(args.archive, ids)
    rows = score_views(archive, args.data, args.cache)
    output = build_report(rows, plan)
    with (args.out/"oracle_checkpoint_report.json").open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    with (args.out/"oracle_checkpoint_rep_rows.jsonl").open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    print(f"Scored {len(rows)} unique matched inner rep-views on CPU; outer test was not scored")


if __name__ == "__main__":
    main()
