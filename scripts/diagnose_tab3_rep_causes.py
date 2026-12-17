"""Phase 7b: paired deployment replay, not a held-out model evaluation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_tab3_ft1_cross_cadence as cad
from scripts.audit_tab3_rep_ground_truth import OUT as BASELINE, match
from scripts.train_tab3_cloud import _load_source_bundle
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness
from src.tab3_coach.ft1_checkpoint_onnx import score_ft1_rep
from src.tab3_coach.web_runtime import WebExerciseCoach, WebFt1CheckpointOnnx

OUT = BASELINE.with_name("tab3_rep_root_cause_p0.json")
MO, PX, FT = STREAMS = ("mocap_3d_gt", "pixel_2d_raw", "ft1_integrated")
PERIODS = {"native_30fps": None, "paced_34ms": 34, "paced_55ms": 55}
# Diagnostic mirrors of the frozen predicates, never passed to the coach.
LIMITS = {1: (70, 110, 50), 2: (100, 145, 100), 3: (120, 90, 150),
          4: (158, 145, 162), 5: (140, 110, 155), 6: (140, 110, 155)}


def metric(ex, a):
    if ex == 1:
        return a[:, 2:4].max(1)
    if ex in (2, 3):
        return a[:, :2].mean(1)
    return a[:, 4:6].min(1) if ex == 4 else a[:, 6:8].min(1)


def trace(ex, angles, pixel, ids, stream):
    coach = WebExerciseCoach(ex)
    events, states = [], []
    start = None
    for i, a in enumerate(angles):
        out = coach.update(a)
        states.append(coach.state)
        if coach._active and len(coach._rep_frames) == 1:
            start = i
        if out["total_reps"] > len(events):
            if start is None:
                raise RuntimeError("Missing event start")
            checks = coach._last_checks
            if stream == FT:
                checks = score_ft1_rep(ex, pixel[start:i+1], angles[start:i+1])["metrics"]["checkpoints_passed"]
            values = metric(ex, angles[start:i+1])
            peak = values.argmax() if ex in (1, 2) else values.argmin()
            events.append(dict(lo=int(ids[start]), hi=int(ids[i])+1, peak_frame=int(ids[start+peak]),
                               peak_deg=float(values[peak]), samples=i-start+1, checks=list(map(bool, checks)),
                               correctness=int(all(checks))))
            start = None
    return events, states


def miss_detail(ex, values, states, i, j):
    x = values[i:j]
    if not len(x):
        return {"reason": "no_valid_frames"}
    enter, peak, ret = LIMITS[ex]
    start = np.flatnonzero(x > enter if ex == 1 else x < enter)
    peaks = np.flatnonzero(x > peak if ex in (1, 2) else x < peak)
    after = x[start[0]+1:] if len(start) else x[:0]
    returned = after < ret if ex in (1, 2) else after > ret
    if not len(start):
        reason = "never_entered_eccentric"
    elif ex == 2 and not len(peaks):
        reason = "never_reached_peak"
    elif not returned.any():
        reason = "never_returned_below_ret" if ex in (1, 2) else "never_returned_above_ret"
    else:
        reason = "timing_or_assignment"
    return dict(reason=reason, state_before=states[i-1] if i else "IDLE", state_end=states[j-1],
                min_deg=float(x.min()), max_deg=float(x.max()), never_reached_peak=not len(peaks),
                entry_margin=float(x.max()-enter if ex == 1 else enter-x.min()),
                peak_margin=float(x.max()-peak if ex in (1, 2) else peak-x.min()),
                return_margin=(float(ret-after.min() if ex in (1, 2) else after.max()-ret)
                               if len(after) else None))


def extra_detail(event, clean, paired):
    # Only call a split when both extrema fall inside the very same reference.
    for k, r in clean.items():
        if r["lo"] <= event["peak_frame"] < r["hi"]:
            other = paired.get(k)
            if other and r["lo"] <= other["peak_frame"] < r["hi"]:
                return "split_of_single_gt_rep", k
            return "boundary_or_assignment", k
    if any(e["lo"] < event["hi"] and event["lo"] < e["hi"] for e in clean.values()):
        return "outside_gt_transition", None
    if event["hi"] <= min(r["lo"] for r in clean.values()) or event["lo"] >= max(r["hi"] for r in clean.values()):
        return "outside_gt_transition", None
    return "unannotated_extra_rep", None  # candidate only, cannot verify from timestamps


def analyze(ex, refs, ids, angles, pixel, stream, baseline):
    events, states = trace(ex, angles, pixel, ids, stream)
    match(refs, events)
    if stream == FT:
        keys = ("lo", "hi", "correctness", "gt_index", "masked")
        signature = lambda seq: [tuple(e.get(k) for k in keys) for e in seq]
        if signature(events) != signature(baseline):
            raise ValueError("FT-1 event parity failed")
    clean = {i: r for i, r in enumerate(refs) if not r["mocap_erroneous"]}
    pred = [e for e in events if not e.get("masked")]
    paired = {e["gt_index"]: e for e in pred if e.get("gt_index") in clean}
    values = metric(ex, angles)
    misses, extras, fixed = [], [], {}
    for k, r in clean.items():
        i, j = np.searchsorted(ids, [r["lo"], r["hi"]])
        if k not in paired:
            misses.append(dict(gt_index=k, lo=r["lo"], hi=r["hi"], **miss_detail(ex, values, states, i, j)))
        if j > i:
            score = (score_ft1_rep(ex, pixel[i:j], angles[i:j]) if stream == FT
                     else evaluate_rep_correctness(ex, angles[i:j]))
            fixed[k] = list(map(bool, score["metrics"]["checkpoints_passed"]))
    for event in pred:
        if event.get("gt_index") not in clean:
            reason, k = extra_detail(event, clean, paired)
            extras.append(dict(**event, reason=reason, split_gt=k))
    return dict(gt=len(clean), pred=len(pred), misses=misses, extras=extras,
                matched=paired, fixed=fixed)


def form(pairs):
    # GT labels are rep-level only. A failed check on a correct rep is a
    # veto, not proof of which anatomical criterion the annotator used.
    total = len(pairs)
    good = sum(y for y, _ in pairs)
    fp = sum(not y and all(c) for y, c in pairs)
    fn = sum(y and not all(c) for y, c in pairs)
    checks = {}
    for i in range(3):
        checks[f"C{i+1}"] = dict(
            veto_gt_correct=sum(y and not c[i] for y, c in pairs),
            sole_veto_gt_correct=sum(y and not c[i] and sum(c) == 2 for y, c in pairs),
            pass_gt_wrong=sum(not y and c[i] for y, c in pairs))
    return dict(n=total, gt_correct=good, false_correct=fp, false_wrong=fn,
                accuracy=(total-fp-fn)/total if total else None, checkpoints=checks)


def summarize(rows, stream):
    parts = [r["streams"][stream] for r in rows]
    diff = np.array([p["pred"]-p["gt"] for p in parts])
    gt = sum(p["gt"] for p in parts)
    missed = [m for p in parts for m in p["misses"]]
    extras = [e for p in parts for e in p["extras"]]
    quantiles = {}
    for key in ("min_deg", "max_deg", "entry_margin", "peak_margin", "return_margin"):
        nums = [m[key] for m in missed if m.get(key) is not None]
        if nums:
            quantiles[key] = dict(n=len(nums), p10_median_p90=np.percentile(nums, [10, 50, 90]).tolist())
    scores = {}
    for mode in ("matched", "fixed"):
        pairs = [(r["labels"][k], v["checks"] if mode == "matched" else v)
                 for r, p in zip(rows, parts) for k, v in p[mode].items()]
        scores[mode] = form(pairs)
    return dict(views=len(rows), GT=gt, Pred=int(gt+diff.sum()), bias=float(diff.mean()),
                MAE=float(abs(diff).mean()), exact_match_rate=float((diff == 0).mean()),
                iou_match_rate=(gt-len(missed))/gt if gt else None,
                misses=len(missed), extras=len(extras), miss_reasons=Counter(m["reason"] for m in missed),
                never_reached_peak=sum(m.get("never_reached_peak", False) for m in missed),
                missed_extrema=quantiles, extra_reasons=Counter(e["reason"] for e in extras), form=scores)


def compare(rows):
    result = {s: summarize(rows, s) for s in STREAMS}
    transitions = {}
    for left, right in [(MO, PX), (PX, FT), (MO, FT)]:
        lost = recovered = 0
        flips = np.zeros(3, dtype=int)
        for r in rows:
            a, b = r["streams"][left], r["streams"][right]
            lost += len(a["matched"].keys()-b["matched"].keys())
            recovered += len(b["matched"].keys()-a["matched"].keys())
            for k in a["fixed"].keys() & b["fixed"].keys():
                flips += np.not_equal(a["fixed"][k], b["fixed"][k])
        transitions[left+"->"+right] = dict(lost=lost, recovered=recovered, fixed_checkpoint_flips=flips.tolist())
    result["paired"] = transitions
    return result


def aggregate(rows):
    result = {"overall": compare(rows)}
    for ex in range(1, 7):
        subset = [r for r in rows if r["exercise"] == ex]
        result[f"Ex{ex}"] = dict(overall=compare(subset), thresholds=LIMITS[ex])
        for key in ("camera", "person_id"):
            result[f"Ex{ex}"][key] = {v: compare([r for r in subset if r[key] == v])
                                    for v in sorted({r[key] for r in subset})}
    return result


def write_report(report):
    """Add cohort rollups using only event evidence, without repeating ORT."""
    for name, rows in report["views"].items():
        people = sorted({r["person_id"] for r in rows}, key=int)
        if len(people) != 10 or len({r["view"] for r in rows}) != 130:
            raise ValueError("Cohort drift")
        summary = report["cadences"][name]
        summary["by_person"] = {
            p: compare([r for r in rows if r["person_id"] == p]) for p in people
        }
        for ex in range(1, 7):
            group = summary[f"Ex{ex}"]
            group["not_recorded"] = sorted(set(people) - group["person_id"].keys())
            for stream in STREAMS:
                stats = group["overall"][stream]
                if stats["Pred"] - stats["GT"] != stats["extras"] - stats["misses"]:
                    raise ValueError("Unreconciled counts")
    # Reviewer notes apply only to the analyzed run. Do not attach them to
    # alternative inputs or future experiments.
    notes = {
        "scope": "Descriptive hypotheses on the frozen Sprint 0 artifact, not clinical causation. "
                 "MoCap still shares frame filtering and timing. Pixel includes estimation error. "
                 "No detector can verify unlabeled activity from timestamps alone.",
        "Ex5": ["FSM_THRESHOLD", "FT1_RESIDUAL"],
        "Ex4": ["2D_VIEW_GEOMETRY", "FSM_THRESHOLD"],
        "Ex2": ["ANNOTATION_OR_TIMING"],
        "next_cpu_only": "Validate an Ex5 return-only trace following the knee with the lowest "
                         "angle so far in the rep, retaining the strict 155 degree predicate. "
                         "No runtime change or promotion.",
    }
    if report["baseline_sha256"] == "fb8df158cef883c42fe30cc5a8a910e83cab5ff24a6e7f68ffb966fe4ee129ec":
        report["interpretation_34ms"] = notes
    OUT.write_text(json.dumps(report, allow_nan=False), encoding="utf8")


def main():
    base = json.loads(BASELINE.read_text(encoding="utf8"))
    dims = json.loads(cad.DEFAULT_DIMS.read_text(encoding="utf8"))["dimensions"]
    sessions = tuple(map(cad._make_1thread_session, (cad.DEFAULT_GEOM, cad.DEFAULT_RESID)))
    views = {name: [] for name in PERIODS}
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        with ZipFile(cad.DEFAULT_CACHE) as archive:
            for key in dims:
                name = key.replace("/", "-")+".npz"
                if Path(name).name != name:
                    raise ValueError(name)
                (Path(tmp)/name).write_bytes(archive.read(name))
        bundle = _load_source_bundle("gate_b", cache_dir=tmp, with_training_windows=False)
        if len(bundle) != 130 or len(dims) != 130:
            raise ValueError("Incomplete inputs")
        for n, (key, info) in enumerate(sorted(dims.items())):
            vid, cam = key.split("/")
            rec = bundle[vid, cam]
            refs = rec["reps"]
            ex = refs[0]["exercise_id"]
            with np.load(Path(tmp)/f"{vid}-{cam}.npz", allow_pickle=False) as data:
                poses, valid = data["coco17"].astype(np.float32), data["valid_mask"].astype(bool)
            runner = WebFt1CheckpointOnnx(*sessions, ex, info["width_height"], pad_mode="edge")
            px = runner.pixel_angles(poses)
            conf = np.stack([cad.coco17_joint_confidences_to_angles9(p) for p in poses])
            if len(rec["gt3d"]) != len(poses):
                raise ValueError("Unaligned stream lengths")
            for name, period in PERIODS.items():
                ref = base["views"][name][n]
                if ref["view"] != key or ref["gt"] != refs:
                    raise ValueError("GT drift")
                ids = np.asarray(cad._sample_indices(len(poses), period))
                ids = ids[valid[ids]]
                pixel = px[ids]
                windows = cad._build_windows_batched(pixel, conf[ids], ex, pad_mode="edge")
                integrated = runner.calibrated_angles(pixel, windows)
                streams = {}
                for stream, angles in zip(STREAMS, (rec["gt3d"][ids], pixel, integrated)):
                    streams[stream] = analyze(ex, refs, ids, angles, pixel, stream, ref["quality_filtered"])
                views[name].append(dict(view=key, camera=cam, exercise=ex, person_id=rec["person_id"],
                                        labels=[r["correctness"] for r in refs], streams=streams))
            if (n+1) % 10 == 0:
                print(n+1, "views", flush=True)
    report = dict(baseline_sha256=sha256(BASELINE.read_bytes()).hexdigest(), ft1_event_parity=True,
                  masked=base["masked"], threads=1, pad_mode="edge", views=views,
                  cadences={name: aggregate(rows) for name, rows in views.items()},
                  protocol="Same valid frames; score clean after continuous replay. [lo,hi) frame intervals. "
                           "Positive one-to-one temporal IoU matches / clean GT. Bias is per view. "
                           "Margins in degrees, positive passes. PEAK optional except Ex2. "
                           "Ex2 split requires two peaks inside one GT. Unannotated events are hypotheses. "
                           "Fixed = common GT intervals, no subtype as in runtime. No individual checkpoint GT.")
    write_report(report)


if __name__ == "__main__":
    main()
