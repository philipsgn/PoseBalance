"""Read-only CPU ablations. Never imported by the WebApp."""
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
from scripts import diagnose_tab3_rep_causes as p0
from scripts.audit_tab3_rep_ground_truth import match
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness
from src.tab3_coach.ft1_checkpoint_onnx import score_ft1_rep
from src.tab3_coach.web_runtime import WebExerciseCoach, WebFt1CheckpointOnnx

OUT = ROOT / "results/2026-12-17/phase7c/fsm_ablation_130views.json"
B0, ENTRY, DEEPEST, W, BOTH = "B0", "E7c-1a", "E7c-1b", "E7c-2a", "Combined"
TARGET = {ENTRY: 5, DEEPEST: 5, W: 2}
FT, PX = p0.FT, p0.PX


class Trial:
    """Offline paired buffers, with a single shared choice of retained frame."""
    def __init__(self, variant, stream=FT, *, cobb_deg=None, film_scope_status="FULL_SPINE_OK"):
        self.variant, self.stream = variant, stream
        self.ex = TARGET[variant]
        self.safety = dict(cobb_deg=cobb_deg, film_scope_status=film_scope_status)
        self.reset()

    def reset(self):
        self.coach = WebExerciseCoach(self.ex, **self.safety)
        self._clear()
        self.events = []

    def _clear(self):
        self._rep_pixel, self._rep_integrated = [], []
        self.start = self.active_knee = self.min_w_frame = None
        self.rep_min_knee = float("inf")

    def step(self, idx, pixel, a):
        coach = self.coach
        if coach.safety["exercise_locked"] or coach.safety["forward_blocked"]:
            return
        if self.ex == 2:
            elbow = float(a[:2].mean())
            # A failed rise breaks the contiguous W run. Keep the in-flight
            # buffers until PEAK or discard them at the next W, never look ahead.
            if elbow >= 100:
                self.min_w_frame = None
            before = coach.total_reps
            coach.update(a)
            closed = coach.total_reps > before
            if coach._active and coach.state == "ECCENTRIC" and elbow < 100:
                if self.min_w_frame is None or elbow < self.min_w_frame[0]:
                    self.min_w_frame = (elbow, idx, pixel.copy(), a.copy())
                _, self.start, p, integrated = self.min_w_frame
                coach._rep_frames = [integrated]
                self._rep_pixel = [p]
                self._rep_integrated = [integrated]
                return
            if not closed and not coach._active:
                return
        else:
            # Only the return predicate changes. Score the original angles,
            # including the closing frame, without injecting a synthetic knee.
            side = 6 + int(np.argmin(a[6:8]))
            low = float(a[side])
            if not coach._active and low < 140:
                self.active_knee = side
                self.rep_min_knee = low
            if self.variant == DEEPEST and low < self.rep_min_knee and coach._active:
                self.active_knee, self.rep_min_knee = side, low
            closed = coach._active and a[self.active_knee] > 155
            if not closed:
                coach.update(a)
                if not coach._active:
                    return
            else:
                coach._active = False
                coach.state = "CONCENTRIC"
                coach._rep_frames.clear()
                coach.total_reps += 1
        if self.start is None:
            self.start = idx
        self._rep_pixel.append(pixel)
        self._rep_integrated.append(a)
        if closed:
            result = (score_ft1_rep(self.ex, self._rep_pixel, self._rep_integrated)
                      if self.stream == FT else evaluate_rep_correctness(self.ex, self._rep_integrated))
            checks = list(map(bool, result["metrics"]["checkpoints_passed"]))
            self.events.append(dict(lo=int(self.start), hi=int(idx)+1, checks=checks,
                                    correctness=int(all(checks))))
            coach._last_checks = checks
            coach.correct_reps = sum(e["correctness"] for e in self.events)
            coach.wrong_reps = coach.total_reps - coach.correct_reps
            self._clear()


def clean_events(events, refs):
    match(refs, events)
    return [e for e in events if not e.get("masked")]


def measure(events, refs):
    paired = {e["gt_index"]: e for e in events if "gt_index" in e
              and not refs[e["gt_index"]]["mocap_erroneous"]}
    n = sum(not r["mocap_erroneous"] for r in refs)
    return dict(GT=n, predicted=len(events), missed=n-len(paired), extra=len(events)-len(paired),
                matched=len(paired), correct_labels=sum(e["correctness"] == refs[k]["correctness"]
                                                       for k, e in paired.items()))


def diagnostic(ex, events, refs, ids, a, other):
    """Failure mechanisms may overlap. Compare identical sampled intervals."""
    counts = Counter()
    index = 1 if ex == 6 else 0
    elbow = a[:, :2].mean(1)
    alternate = other[:, :2].mean(1)
    for e in events:
        k = e.get("gt_index")
        if k is None or refs[k]["mocap_erroneous"]:
            continue
        counts["matched"] += 1
        if e["checks"][index]:
            continue
        counts["failed"] += 1
        veto = refs[k]["correctness"] == 1 and sum(e["checks"]) == 2
        counts["sole_veto"] += int(veto)
        lo, hi = np.searchsorted(ids, [e["lo"], e["hi"]])
        left, right = np.searchsorted(ids, [refs[k]["lo"], refs[k]["hi"]])
        if ex == 2:
            trace = elbow[lo:hi]
            first = lo
            while first > 0 and elbow[first-1] < 100:
                first -= 1
            end = hi
            while end < len(ids) and elbow[end] < 100:
                end += 1
            counts["lost_pre_peak_W"] += int(elbow[lo] >= 95 and np.any(elbow[first:lo] < 95))
            counts["closed_before_deeper_W"] += int(trace[-1] >= 95 and np.any(elbow[hi:end] < 95))
            counts["close_ge95"] += int(trace[-1] >= 95)
            counts["max_le142"] += int(trace.max() <= 142)
            counts["other_stream_passes_same_interval"] += int(
                alternate[lo:hi].min() < 95 and alternate[lo:hi].max() > 142)
        elif veto and left < right:
            fixed = evaluate_rep_correctness(ex, a[left:right])["metrics"]["checkpoints_passed"]
            counts["boundary_recovered" if fixed[index] else "persists_fixed_interval"] += 1
    return counts


def collect():
    cad = p0.cad
    prior = json.loads(p0.OUT.read_text(encoding="utf8"))
    base = json.loads(p0.BASELINE.read_text(encoding="utf8"))
    dims = json.loads(cad.DEFAULT_DIMS.read_text(encoding="utf8"))["dimensions"]
    sessions = tuple(map(cad._make_1thread_session, (cad.DEFAULT_GEOM, cad.DEFAULT_RESID)))
    rows = []
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        with ZipFile(cad.DEFAULT_CACHE) as archive:
            for key in dims:
                name = key.replace("/", "-")+".npz"
                if Path(name).name != name:
                    raise ValueError(name)
                (Path(tmp)/name).write_bytes(archive.read(name))
        bundle = p0._load_source_bundle("gate_b", cache_dir=tmp, with_training_windows=False)
        if len(bundle) != 130 or len(dims) != 130 or base["masked"] != {"c17": 15, "c18": 15}:
            raise ValueError("Coverage drift")
        for n, (key, info) in enumerate(sorted(dims.items())):
            vid, camera = key.split("/")
            rec = bundle[vid, camera]
            refs = rec["reps"]
            ex = refs[0]["exercise_id"]
            with np.load(Path(tmp)/f"{vid}-{camera}.npz", allow_pickle=False) as data:
                poses, valid = data["coco17"].astype(np.float32), data["valid_mask"].astype(bool)
            runner = WebFt1CheckpointOnnx(*sessions, ex, info["width_height"], pad_mode="edge")
            px = runner.pixel_angles(poses)
            conf = np.stack([cad.coco17_joint_confidences_to_angles9(p) for p in poses])
            for name, period in p0.PERIODS.items():
                ref = base["views"][name][n]
                if ref["view"] != key or ref["gt"] != refs:
                    raise ValueError("Reference drift")
                ids = np.asarray(cad._sample_indices(len(poses), period))
                ids = ids[valid[ids]]
                pixel = px[ids]
                windows = cad._build_windows_batched(pixel, conf[ids], ex, pad_mode="edge")
                integrated = runner.calibrated_angles(pixel, windows)
                for stream, a in zip(p0.STREAMS, (rec["gt3d"][ids], pixel, integrated)):
                    events, _ = p0.trace(ex, a, pixel, ids, stream)
                    events = clean_events(events, refs)
                    b = measure(events, refs)
                    old = prior["views"][name][n]["streams"][stream]
                    if (len(events) != old["pred"] or
                            {str(e["gt_index"]): e for e in events if "gt_index" in e
                             and not refs[e["gt_index"]]["mocap_erroneous"]} != old["matched"]):
                        raise ValueError(f"B0 parity failed: {key} {name} {stream}")
                    if stream == FT:
                        old_ft = [e for e in ref["quality_filtered"] if not e.get("masked")]
                        if any([e[k] for e in events] != [e[k] for e in old_ft]
                               for k in ("lo", "hi", "correctness")):
                            raise ValueError("FT-1 boundary drift")
                    metrics = {B0: b}
                    for variant, target in TARGET.items():
                        if ex == target:
                            trial = Trial(variant, stream)
                            for idx, p, frame in zip(ids, pixel, a):
                                trial.step(idx, p, frame)
                            metrics[variant] = measure(clean_events(trial.events, refs), refs)
                    diag = diagnostic(ex, events, refs, ids, a, integrated if stream == PX else pixel
                                      ) if ex in (2, 3, 6) else {}
                    rows.append(dict(view=key, recording=vid, camera=camera, person=rec["person_id"],
                                     ex=ex, cadence=name, stream=stream, metrics=metrics, diagnostic=diag))
            if (n+1) % 10 == 0:
                print(n+1, "views", flush=True)
    return rows


def metrics(rows, variant):
    selected = [r["metrics"].get(variant, r["metrics"][B0]) for r in rows]
    total = {key: sum(m[key] for m in selected) for key in selected[0]}
    diff = np.asarray([m["predicted"]-m["GT"] for m in selected])
    return dict(**total, MAE=float(abs(diff).mean()), RMSE=float(np.sqrt((diff**2).mean())),
                bias=float(diff.mean()), exact_pct=100*float((diff == 0).mean()),
                within_1_pct=100*float((abs(diff) <= 1).mean()),
                form_pct=100*total["correct_labels"]/total["matched"] if total["matched"] else None)


def table(rows):
    output = {}
    for v in (B0, ENTRY, DEEPEST, W, BOTH):
        score = metrics(rows, v)
        if v != B0:
            score["delta_vs_B0"] = {k: value-output[B0][k] if value is not None and output[B0][k] is not None
                                    else None for k, value in score.items()}
        output[v] = score
    return output


def summarize(rows):
    result = {"overall": table(rows)}
    for key in ("person", "camera", "recording"):
        result[key] = {k: table([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
    for ex in range(1, 7):
        subset = [r for r in rows if r["ex"] == ex]
        section = {"overall": table(subset)}
        for key in ("person", "camera"):
            section[key] = {k: table([r for r in subset if r[key] == k])
                            for k in sorted({r[key] for r in subset})}
        section["leave_one_out"] = {k: table([r for r in subset if r["person"] != k])
                                    for k in section["person"]}
        if ex in (2, 3, 6):
            diag = Counter()
            for row in subset:
                diag.update(row["diagnostic"])
            if ex == 2:
                for k in ("lost_pre_peak_W", "closed_before_deeper_W", "close_ge95", "max_le142",
                          "other_stream_passes_same_interval"):
                    diag.setdefault(k, 0)
                diag["pct_of_C1_failures"] = {
                    k: 100*value/diag["failed"] if diag["failed"] else None
                    for k, value in diag.items() if k not in ("failed", "matched", "sole_veto")}
            section["B0_diagnostic"] = diag
        result[f"Ex{ex}"] = section
    return result


def gate(summaries, variant, ex):
    checks = {}
    for name, cadence in summaries.items():
        block = cadence[f"Ex{ex}"]
        delta = block["overall"][variant]["delta_vs_B0"]
        improved = [k for k, v in block["person"].items() if v[variant]["MAE"] < v[B0]["MAE"]]
        checks[name] = dict(improved_people=improved, participants=len(block["person"]),
                            majority_and_MAE=delta["MAE"] < 0 and len(improved)*2 > len(block["person"]),
                            form_held=delta["form_pct"] >= 0, extras_held=delta["extra"] <= 0,
                            controls_held=all(cadence[f"Ex{i}"]["overall"][variant]["delta_vs_B0"][m] == 0
                                              for i in (1, 3, 4, 6) for m in ("MAE", "form_pct")))
    passed = sum(c["majority_and_MAE"] for c in checks.values()) >= 2 and all(
        c["form_held"] and c["extras_held"] and c["controls_held"] for c in checks.values())
    return dict(cadences=checks, decision="REQUIRES_REGRESSION_PASS" if passed else "HOLD")


def finalize(rows):
    if len(rows) != 130*3*3:
        raise ValueError("Missing replay rows")
    def rank(v):
        target = [metrics([r for r in rows if r["stream"] == FT and r["ex"] == 5
                           and r["cadence"] == name], v) for name in p0.PERIODS]
        return sum(d["MAE"] for d in target), -sum(d["form_pct"] for d in target)
    knee = min((ENTRY, DEEPEST), key=rank)
    # Each exercise starts a new coach. Independent branches compose exactly.
    for r in rows:
        m = r["metrics"]
        m[BOTH] = m.get(knee, m.get(W, m[B0]))
    results = {}
    for stream in p0.STREAMS:
        results[stream] = {}
        for name in p0.PERIODS:
            subset = [r for r in rows if r["stream"] == stream and r["cadence"] == name]
            if len({r["view"] for r in subset}) != 130 or sum(r["metrics"][B0]["GT"] for r in subset) != 2114:
                raise ValueError("Clean GT drift")
            results[stream][name] = summarize(subset)
    gates = {v: gate(results[FT], v, ex) for v, ex in TARGET.items()}
    gates[BOTH] = dict(components=[knee, W], decision="HOLD" if any(
        gates[v]["decision"] == "HOLD" for v in (knee, W)) else "REQUIRES_REGRESSION_PASS")
    report = dict(protocol="Deployment refit replay, not subject-disjoint. Leave-one-out deletes a person "
                  "from summaries only. Rates in percent. Positive temporal IoU one-to-one, matched clean "
                  "form only. PM is a recording. No new fit. Count and form gates evaluated on FT-1. "
                  "Unchanged exercises reuse B0; combined uses lowest mean Ex5 MAE, then highest form. "
                  "E7c-2b flags overlap. W checks contiguous frames before opening and after return. "
                  "Alternate stream on same interval is pixel for FT-1, FT-1 for pixel and MoCap. "
                  "Ex3/6 fixed windows recheck the single veto on a GT-correct matched rep.",
                  p0_sha256=sha256(p0.OUT.read_bytes()).hexdigest(), mask_per_camera=15,
                  baseline_parity=True, subject_generalization="UNVERIFIED", runtime=B0,
                  gates=gates, results=results, views=rows)
    OUT.write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True, parents=True)
    finalize(collect())
