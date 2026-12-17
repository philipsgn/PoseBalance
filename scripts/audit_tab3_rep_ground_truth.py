"""CPU-only deployed FT-1 replay. No fitting or held-out generalization claim."""
import json
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_tab3_ft1_cross_cadence as cadence
from scripts.train_tab3_cloud import _load_source_bundle
from src.tab3_coach.web_runtime import Ft1WebCoachAdapter

OUT = ROOT / "results/2026-12-17/phase7_sprint0/tab3_rep_gt_130views.json"
MODES = ("raw", "quality_filtered")
COUNTS = ("total_reps", "correct_reps", "wrong_reps")


def replay(sessions, ex, dims, poses, mask, indices):
    adapter = Ft1WebCoachAdapter(*sessions, ex, dimensions=dims, pad_mode="edge")
    events = []
    start = None
    for i in indices:
        before = adapter.coach.correct_reps
        _, _, out = adapter.update(poses[i], valid=bool(mask[i]))
        if len(adapter._rep_pixel) == 1:
            start = i
        if out["total_reps"] > len(events):
            if start is None or out["total_reps"] != len(events) + 1:
                raise RuntimeError("Untracked FSM transition")
            events.append(dict(lo=start, hi=i+1, correctness=int(out["correct_reps"] > before)))
            start = None
    if sum(e["correctness"] for e in events) != adapter.coach.correct_reps:
        raise RuntimeError("Form counters diverged")
    return events


def match(reps, events):
    # Maximize total temporal IoU without using correctness or MoCap status.
    if not events:
        return
    iou = np.zeros((len(events), len(reps)))
    for i, e in enumerate(events):
        for j, r in enumerate(reps):
            overlap = max(0, min(e["hi"], r["hi"]) - max(e["lo"], r["lo"]))
            iou[i, j] = overlap / (max(e["hi"], r["hi"]) - min(e["lo"], r["lo"]))
        if iou[i].max() > 0:
            e["masked"] = bool(reps[int(iou[i].argmax())]["mocap_erroneous"])
    for i, j in zip(*linear_sum_assignment(-iou)):
        if iou[i, j] > 0:
            events[i].update(gt_index=int(j), iou=float(iou[i, j]))


def counts(rows):
    correct = sum(r["correctness"] for r in rows)
    return dict(total_reps=len(rows), correct_reps=correct, wrong_reps=len(rows)-correct)


def summarize(rows, clean):
    result = {"views": len(rows)}
    totals = {}
    for mode in MODES:
        differences, pairs, gt, pred = [], [], [], []
        for row in rows:
            refs = row["gt"]
            eligible = [r for r in refs if not clean or not r["mocap_erroneous"]]
            events = [e for e in row[mode] if not clean or not e.get("masked")]
            gt.extend(eligible)
            pred.extend(events)
            differences.append(len(events)-len(eligible))
            for e in events:
                if "gt_index" in e:
                    ref = refs[e["gt_index"]]
                    if not clean or not ref["mocap_erroneous"]:
                        pairs.append((ref["correctness"], e["correctness"]))
        d = np.asarray(differences)
        confusion = np.zeros((2, 2), dtype=int)
        for truth, observed in pairs:
            confusion[truth, observed] += 1
        totals[mode] = counts(pred)
        result[mode] = dict(GT_reps=len(gt), Pred_reps=len(pred), gt_form=counts(gt),
                            **totals[mode], MAE=float(np.abs(d).mean()), RMSE=float(np.sqrt((d*d).mean())),
                            bias=float(d.mean()), exact_match_rate=float((d == 0).mean()),
                            within_1_rep_rate=float((np.abs(d) <= 1).mean()),
                            matched=len(pairs), confusion_gt_pred_wrong_correct=confusion.tolist(),
                            matched_accuracy=float(confusion.trace()/len(pairs)) if pairs else None)
    result["filtered_minus_raw"] = {k: totals[MODES[1]][k]-totals[MODES[0]][k] for k in COUNTS}
    result["changed_views"] = sum(counts([e for e in r["raw"] if not clean or not e.get("masked")])
                                  != counts([e for e in r["quality_filtered"] if not clean or not e.get("masked")])
                                  for r in rows)
    result["skipped_frames"] = sum(r["skipped_frames"] for r in rows)
    return result


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dims = json.loads(cadence.DEFAULT_DIMS.read_text(encoding="utf8"))["dimensions"]
    sessions = tuple(map(cadence._make_1thread_session, (cadence.DEFAULT_GEOM, cadence.DEFAULT_RESID)))
    groups = {"native_30fps": [], "paced_34ms": [], "paced_55ms": []}
    masked = Counter()
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        with ZipFile(cadence.DEFAULT_CACHE) as archive:
            for key in dims:
                name = key.replace("/", "-") + ".npz"
                if Path(name).name != name:
                    raise ValueError(name)
                (Path(tmp)/name).write_bytes(archive.read(name))
        bundle = _load_source_bundle("gate_b", cache_dir=tmp, with_training_windows=False)
        if len(bundle) != 130 or set(dims) != {"/".join(k) for k in bundle}:
            raise ValueError("View mismatch")
        for n, (key, info) in enumerate(sorted(dims.items()), 1):
            vid, cam = key.split("/")
            rec = bundle[vid, cam]
            refs = rec["reps"]
            ex = refs[0]["exercise_id"]
            for r in refs:
                if r["mocap_erroneous"]:
                    masked[cam] += 1
                    if rec["lw"][r["lo"]:r["hi"]].any():
                        raise ValueError("Invalid mask")
            with np.load(Path(tmp)/f"{vid}-{cam}.npz", allow_pickle=False) as data:
                poses, valid = data["coco17"].astype(np.float32), data["valid_mask"].astype(bool)
            for (name, rows), period in zip(groups.items(), (None, 34, 55)):
                ids = cadence._sample_indices(len(poses), period)
                keep = [i for i in ids if valid[i]]
                raw = replay(sessions, ex, info["width_height"], poses, valid, ids)
                match(refs, raw)
                filtered = raw
                if len(keep) != len(ids):
                    filtered = replay(sessions, ex, info["width_height"], poses, valid, keep)
                    match(refs, filtered)
                rows.append(dict(view=key, exercise=ex, gt=refs, raw=raw, quality_filtered=filtered,
                                 skipped_frames=len(ids)-len(keep)))
            if n % 10 == 0:
                print(n, "views", flush=True)
    if masked != {"c17": 15, "c18": 15} or any(
        sum(len(r["gt"]) for r in groups["native_30fps"] if r["view"].endswith(cam)) != 1072
        for cam in masked
    ):
        raise ValueError("Invalid reference coverage")
    report = {"masked": dict(masked), "threads": 1, "pad_mode": "edge",
              "protocol": "Deployment replay, not held-out. Same input reused when all sampled frames valid. "
                          "Clean drops events whose highest positive IoU reference is masked. "
                          "Form pairs maximize summed IoU one-to-one, positive overlaps only. "
                          "Unmatched predictions count toward count error. Rates per view.",
              "cadences": {}, "views": groups}
    for name, rows in groups.items():
        subsets = {"overall": rows, **{f"Ex{i}": [r for r in rows if r["exercise"] == i] for i in range(1, 7)}}
        report["cadences"][name] = {scope: {k: summarize(v, scope == "clean") for k, v in subsets.items()}
                                    for scope in ("all", "clean")}
    OUT.write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
