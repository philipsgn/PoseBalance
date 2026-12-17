"""CPU-only Ex2 C1 counterfactuals with immutable B0 event boundaries."""
from collections import deque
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
from scripts.evaluate_tab3_phase7c_fsm_ablation import clean_events
from src.tab3_coach.ft1_checkpoint_onnx import PIXEL_CHECKPOINTS
from src.tab3_coach.web_runtime import WebFt1CheckpointOnnx

B0, DWELL, WIN = MODES = ("B0", "E7c-2c-dwell", "E7c-2c-win")
OUT = ROOT / "results/2026-12-17/phase7c/ex2_decoupled_w_ablation.json"


class WMinimum:
    """One scalar for dwell, bounded history for win. Never stores a pose."""
    def __init__(self, period=None, windowed=False):
        self.window = deque(maxlen=round(1000 / period) if period else 30) if windowed else None
        self.reset()

    def reset(self):
        self._ex2_w_min_elbow = None
        self.in_w = False
        if self.window is not None:
            self.window.clear()

    def feed(self, metric, state, *, locked=False, exercise=2):
        # state is the frozen coach state AFTER this frame.
        if locked or exercise != 2 or state in ("IDLE", "CONCENTRIC"):
            self.reset()
        elif state == "ECCENTRIC" and metric < 100:
            if not self.in_w:
                self.reset()  # first W frame after an aborted rise
            self.in_w = True
            if self.window is None:
                old = self._ex2_w_min_elbow
                self._ex2_w_min_elbow = metric if old is None else min(old, metric)
            else:
                self.window.append(metric)
                self._ex2_w_min_elbow = min(self.window)
        else:
            self.in_w = False

    def evaluate(self, checks, rep_elbows):
        minimum = float(min(rep_elbows))
        if self._ex2_w_min_elbow is not None:
            minimum = min(minimum, self._ex2_w_min_elbow)
        return [bool(minimum < 95 and max(rep_elbows) > 142), *checks[1:]]


def replay(ex, angles, pixel, ids, stream, period):
    # One immutable FSM trace for every variant. Read the stored W minimum
    # immediately before a closing frame clears it, including that frame in C1.
    events, states = p0.trace(ex, angles, pixel, ids, stream)
    if ex != 2:
        return {m: [e.copy() for e in events] for m in MODES}
    variants = {B0: events, DWELL: [], WIN: []}
    trackers = {m: WMinimum(period, m == WIN) for m in (DWELL, WIN)}
    values = angles[:, :2].mean(axis=1)
    closing = {e["hi"]-1: e for e in events}
    for i, (idx, value, state) in enumerate(zip(ids, values, states)):
        event = closing.get(idx)
        for mode, tracker in trackers.items():
            if event is not None:
                start = np.searchsorted(ids, event["lo"])
                checks = tracker.evaluate(event["checks"], values[start:i+1])
                variants[mode].append(dict(event, checks=checks, correctness=int(all(checks))))
            tracker.feed(float(value), state)
    return variants


def score(events, refs):
    clean = [e for e in clean_events(events, refs)]
    paired = {e["gt_index"]: e for e in clean if "gt_index" in e
              and not refs[e["gt_index"]]["mocap_erroneous"]}
    gt = sum(not r["mocap_erroneous"] for r in refs)
    cmatrix = dict(TP=0, FP=0, TN=0, FN=0)
    for k, e in paired.items():
        pred = e["correctness"]
        cmatrix[("T" if pred == refs[k]["correctness"] else "F") + ("P" if pred else "N")] += 1
    return dict(GT=gt, predicted=len(clean), missed=gt-len(paired), extra=len(clean)-len(paired),
                matched=len(paired), **cmatrix), paired


def compare(variants, refs, old, ex):
    scores = {}
    changes = {}
    events = variants[B0]
    for m in MODES:
        trial = variants[m]
        scores[m], pairs = score(trial, refs)
        if m == B0:
            if ({str(k): v for k, v in pairs.items()} != old["matched"]
                    or scores[m]["predicted"] != old["pred"]):
                raise ValueError("Phase 7b B0 drift")
            continue
        if len(trial) != len(events):
            raise ValueError("Rep count drift")
        for a, b in zip(events, trial):
            if (a["checks"][1:] != b["checks"][1:] or (ex != 2 and a != b)
                    or any(a.get(k) != b.get(k) for k in ("lo", "hi", "gt_index", "iou", "masked"))):
                raise ValueError("Boundary, pairing or control drift")
        changes[m] = [dict(gt_index=k, gt=refs[k]["correctness"], lo=e["lo"], hi=e["hi"],
                           before=old["matched"][str(k)]["correctness"], after=e["correctness"])
                      for k, e in pairs.items() if old["matched"][str(k)]["checks"][0] != e["checks"][0]]
    return scores, changes


def collect():
    cad = p0.cad
    prior = json.loads(p0.OUT.read_text(encoding="utf8"))
    base = json.loads(p0.BASELINE.read_text(encoding="utf8"))
    dims = json.loads(cad.DEFAULT_DIMS.read_text(encoding="utf8"))["dimensions"]
    sessions = tuple(map(cad._make_1thread_session, (cad.DEFAULT_GEOM, cad.DEFAULT_RESID)))
    if PIXEL_CHECKPOINTS[2] != 2 or base["masked"] != {"c17": 15, "c18": 15}:
        raise ValueError("Protocol drift")
    rows = []
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        with ZipFile(cad.DEFAULT_CACHE) as archive:
            for key in dims:
                name = key.replace("/", "-")+".npz"
                if Path(name).name != name:
                    raise ValueError(name)
                (Path(tmp)/name).write_bytes(archive.read(name))
        bundle = p0._load_source_bundle("gate_b", cache_dir=tmp, with_training_windows=False)
        if len(bundle) != 130 or len(dims) != 130:
            raise ValueError("Incomplete coverage")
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
                    old = prior["views"][name][n]["streams"][stream]
                    variants = replay(ex, a, pixel, ids, stream, period)
                    scores, changes = compare(variants, refs, old, ex)
                    if stream == p0.FT:
                        expected = ref["quality_filtered"]
                        signature = lambda seq: [(e["lo"], e["hi"], e["correctness"]) for e in seq]
                        if signature(variants[B0]) != signature(expected):
                            raise ValueError("FT-1 parity failed")
                    rows.append(dict(view=key, recording=vid, camera=cam, person=rec["person_id"],
                                     ex=ex, cadence=name, stream=stream, scores=scores, changes=changes))
            if (n+1) % 10 == 0:
                print(n+1, "views", flush=True)
    return rows


def table(rows):
    out = {}
    for m in MODES:
        data = [r["scores"][m] for r in rows]
        d = np.asarray([x["predicted"]-x["GT"] for x in data])
        s = {k: sum(x[k] for x in data) for k in data[0]}
        tp, fp, tn, fn = (s[k] for k in ("TP", "FP", "TN", "FN"))
        sens = 100*tp/(tp+fn) if tp+fn else None
        spec = 100*tn/(tn+fp) if tn+fp else None
        s.update(MAE=float(abs(d).mean()), RMSE=float(np.sqrt((d*d).mean())), bias=float(d.mean()),
                 exact_pct=100*float((d == 0).mean()), within_1_pct=100*float((abs(d) <= 1).mean()),
                 form_pct=100*(tp+tn)/s["matched"] if s["matched"] else None,
                 sensitivity=sens, specificity=spec,
                 balanced_accuracy=(sens+spec)/2 if None not in (sens, spec) else None)
        if m != B0:
            s["delta"] = {k: v-out[B0][k] if None not in (v, out[B0][k]) else None for k, v in s.items()}
        out[m] = s
    return out


def summarize(rows):
    result = dict(overall=table(rows))
    if len({r["view"] for r in rows}) != 130 or result["overall"][B0]["GT"] != 2114:
        raise ValueError("Clean coverage drift")
    for i in range(1, 7):
        group = [r for r in rows if r["ex"] == i]
        section = {"overall": table(group)}
        for key in ("camera", "person", "recording"):
            section[key] = {k: table([r for r in group if r[key] == k])
                            for k in sorted({r[key] for r in group})}
        result[f"Ex{i}"] = section
    return result


def gate(cadences, mode):
    checks = {}
    for name, summary in cadences.items():
        ex = summary["Ex2"]
        delta = ex["overall"][mode]["delta"]
        people = {k: t[mode]["delta"]["form_pct"] for k, t in ex["person"].items()}
        wins = [k for k, d in people.items() if d is not None and d > 0]
        ties = [k for k, d in people.items() if d == 0]
        checks[name] = dict(
            improved=wins, unchanged=ties, worse=[k for k, d in people.items() if d is not None and d < 0],
            counts_held=all(summary[f"Ex{i}"]["overall"][mode]["delta"][k] == 0
                            for i in range(1, 7) for k in ("predicted", "missed", "extra", "MAE")),
            controls_held=all(not any(summary[f"Ex{i}"]["overall"][mode]["delta"].values())
                              for i in (1, 3, 4, 5, 6)),
            form_improved=delta["form_pct"] > 0, majority_noninferior=2*(len(wins)+len(ties)) > len(people),
            specificity_held=delta["specificity"] >= 0)
    passed = all(c[k] for c in checks.values() for k in
                 ("counts_held", "controls_held", "form_improved", "majority_noninferior", "specificity_held"))
    return dict(checks=checks, decision="REQUIRES_REGRESSION_PASS" if passed else "HOLD")


def finalize(rows):
    if len(rows) != 1170:
        raise ValueError("Replay incomplete")
    results = {s: {n: summarize([r for r in rows if r["stream"] == s and r["cadence"] == n])
                   for n in p0.PERIODS} for s in p0.STREAMS}
    report = dict(results=results, views=rows, subject_generalization="UNVERIFIED",
                  gates={m: gate(results[p0.FT], m) for m in (DWELL, WIN)},
                  p0_sha256=sha256(p0.OUT.read_bytes()).hexdigest(),
                  event_parity=True, checkpoint_2_3_parity=True, mask_per_camera=15, threads=1,
                  protocol="Deployed refit, same quality-filtered frames, frozen positive IoU matching. "
                           "Correct form is positive. Percentages on clean matched pairs, delta in points. "
                           "PM identifies recordings, person is participant. W window 30/29/18 samples. "
                           "No automatic promotion if specificity decreases. No training.")
    OUT.write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True, parents=True)
    finalize(collect())
