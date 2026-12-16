"""REHAB24-6 causal angle residual training and data validation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import csv
import json
import random
import statistics
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tab3_coach.angles_2d import compute_angles_rehab2d, compute_angles_rehab3d
from src.tab3_coach.calibrator import (
    INPUT_DIM,
    WINDOW_SIZE,
    build_calibrator_window,
    coco17_joint_confidences_to_angles9,
)
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness

DATA = ROOT / "dataset" / "REHAB24-6"
SPLITS = ROOT / "splits" / "rehab24_splits.json"
SEEDS = (42, 123, 777)


def load_rehab24(root=DATA):
    root = Path(root)
    with (root / "Segmentation.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    for row in rows:
        for key in ("exercise_id", "person_id", "first_frame", "last_frame", "mocap_erroneous", "correctness"):
            row[key] = int(row[key])
        row["loss_weight"] = 0.0 if row["mocap_erroneous"] == 1 else 1.0
    clean = sum(r["mocap_erroneous"] == 0 for r in rows)
    bad = sum(r["mocap_erroneous"] == 1 for r in rows)
    if (len(rows), bad, clean) != (1072, 15, 1057):
        raise ValueError(f"unexpected repetition counts: {len(rows)}/{bad}/{clean}")
    return rows


def _angles_for_rep(row, z2, z3, view="c17"):
    prefix = f"Ex{row['exercise_id']}/{row['video_id']}"
    a2_name = f"{prefix}-{view}-30fps.npy"
    a3_name = f"{prefix}-30fps.npy"
    a2 = np.load(z2.open(a2_name), allow_pickle=False)
    a3 = np.load(z3.open(a3_name), allow_pickle=False)
    n = min(len(a2), len(a3))
    lo, hi = max(0, row["first_frame"]), min(n, row["last_frame"] + 1)
    if hi <= lo:
        return np.empty((0, 9), np.float32), np.empty((0, 9), np.float32)
    return compute_angles_rehab2d(a2[lo:hi]), compute_angles_rehab3d(a3[lo:hi])


def smoke_summary(root=DATA, split_path=SPLITS):
    rows = load_rehab24(root)
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    if len(split["loso_folds"]) != 10 or split["cross_view_pairs"][0] != ["c17", "c18"]:
        raise ValueError("split protocol mismatch")
    assert build_calibrator_window([[90] * 9], [[1] * 9], 1).shape == (1, WINDOW_SIZE, INPUT_DIM)
    errors = []
    with zipfile.ZipFile(Path(root) / "2d_joints.zip") as z2, zipfile.ZipFile(Path(root) / "3d_joints.zip") as z3:
        names2, names3 = set(z2.namelist()), set(z3.namelist())
        by_recording = {}
        for row in rows:
            by_recording.setdefault((row["exercise_id"], row["video_id"]), []).append(row)
        for (exercise_id, video_id), reps in by_recording.items():
            prefix = f"Ex{exercise_id}/{video_id}"
            n2, n3 = f"{prefix}-c17-30fps.npy", f"{prefix}-30fps.npy"
            if n2 not in names2 or n3 not in names3:
                continue
            a2 = np.load(z2.open(n2), allow_pickle=False)
            a3 = np.load(z3.open(n3), allow_pickle=False)
            n = min(len(a2), len(a3))
            a2, a3 = compute_angles_rehab2d(a2[:n]), compute_angles_rehab3d(a3[:n])
            for row in reps:
                if row["mocap_erroneous"]:
                    continue
                lo, hi = max(0, row["first_frame"]), min(n, row["last_frame"] + 1)
                if hi > lo:
                    errors.append(a2[lo:hi] - a3[lo:hi])
    if not errors:
        raise RuntimeError("no aligned Oracle-2D and 3D segments were loaded")
    e = np.concatenate(errors)
    return {"total_reps": len(rows), "erroneous_reps": 15, "clean_reps": 1057,
            "oracle_2d_raw_vs_3d": {"mae_deg": float(np.mean(np.abs(e))),
                                    "rmse_deg": float(np.sqrt(np.mean(e ** 2))),
                                    "frames": int(len(e)), "angles": 9}}


def build_causal_examples(recordings, window_size=WINDOW_SIZE):
    """Create strictly recording-local causal windows and residual targets."""
    if not recordings:
        return (
            np.empty((0, window_size, INPUT_DIM), np.float32),
            np.empty((0, 9), np.float32),
            np.empty((0,), np.float32),
        )
    xs, ys, weights = [], [], []
    for angles, conf, target, loss_weight, exercise_id in recordings:
        angles = np.asarray(angles, np.float32).reshape(-1, 9)
        target = np.asarray(target, np.float32).reshape(-1, 9)
        conf = np.ones_like(angles) if conf is None else np.asarray(conf, np.float32).reshape(-1, 9)
        n = min(len(angles), len(target), len(conf))
        if n == 0:
            continue
        lw = np.full(n, float(loss_weight), np.float32) if np.ndim(loss_weight) == 0 else np.asarray(loss_weight, np.float32)[:n]
        ex_idx = 18 + int(exercise_id) - 1
        pad_a = np.zeros((window_size - 1 + n, 9), np.float32)
        pad_c = np.zeros((window_size - 1 + n, 9), np.float32)
        pad_a[window_size - 1 :] = np.clip(angles[:n] / 180.0, 0.0, 1.0)
        pad_c[window_size - 1 :] = np.clip(conf[:n], 0.0, 1.0)
        wa = np.lib.stride_tricks.sliding_window_view(pad_a, window_size, axis=0).swapaxes(1, 2)
        wc = np.lib.stride_tricks.sliding_window_view(pad_c, window_size, axis=0).swapaxes(1, 2)
        win = np.zeros((n, window_size, INPUT_DIM), np.float32)
        win[:, :, :9] = wa
        win[:, :, 9:18] = wc
        win[:, :, ex_idx] = 1.0
        xs.append(win)
        ys.append(target[:n] - angles[:n])
        weights.append(lw)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(weights, axis=0)


def build_model(kind):
    import torch
    from torch import nn
    class ResidualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(), nn.Linear(WINDOW_SIZE * INPUT_DIM, 256), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 9),
            )
            self.skip = nn.Linear(9, 9, bias=False)
        def forward(self, x):
            return self.net(x) + self.skip(x[:, -1, :9])
    class CausalTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList([nn.Conv1d(INPUT_DIM if i == 0 else 64, 64, 3, dilation=d) for i, d in enumerate((1, 2, 4))])
            self.head = nn.Linear(64, 9)
        def forward(self, x):
            z = x.transpose(1, 2)
            for conv, d in zip(self.convs, (1, 2, 4)):
                z = torch.nn.functional.silu(conv(torch.nn.functional.pad(z, (2 * d, 0))))
            return self.head(z[:, :, -1])
    class SmallGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(INPUT_DIM, 64, num_layers=2, batch_first=True, bidirectional=False)
            self.head = nn.Linear(64, 9)
        def forward(self, x):
            z, _ = self.gru(x)
            return self.head(z[:, -1])
    return {"residual_mlp": ResidualMLP, "causal_tcn": CausalTCN, "small_gru": SmallGRU}[kind]()


def train_one(kind, x, y, w, epochs, batch_size, seed, *, batch_transform=None, training_stats=None):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    keep = w > 0
    ids_clean = np.flatnonzero(keep)
    if not len(ids_clean): raise ValueError("No valid clean training frames")
    steps = 0
    model.train()
    for _ in range(epochs):
        order = np.random.permutation(ids_clean)
        for start in range(0,len(order),batch_size):
            ids = order[start:start+batch_size]
            batch_x, batch_y = x[ids], y[ids]
            if batch_transform is not None:
                batch_transform(ids, batch_x, batch_y)
            xb = torch.from_numpy(batch_x).to(device)
            yb = torch.from_numpy(batch_y).to(device)
            wb = torch.from_numpy(w[ids]).to(device)
            pred = model(xb)
            loss = (((pred - yb) ** 2).mean(dim=1) * wb).sum() / wb.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
        sched.step()
    model.eval()
    del opt, sched, xb, yb, wb, pred, loss
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if training_stats is not None:
        training_stats.update(steps=steps, samples=len(ids_clean) * epochs)
    return model


def _load_source_bundle(source_kind, root=DATA, cache_dir=Path("splits/rehab24_gate_b_cache"), *, with_training_windows=True):
    rows = load_rehab24(root)
    by_rec = {}
    for r in rows:
        by_rec.setdefault((r["exercise_id"], r["video_id"]), []).append(r)
    cache_dir = Path(cache_dir)
    bundle = {}
    oracle_zip = zipfile.ZipFile(Path(root) / "2d_joints.zip") if source_kind == "oracle_2d" else nullcontext()
    with oracle_zip as z2, zipfile.ZipFile(Path(root) / "3d_joints.zip") as z3:
        names2 = set(z2.namelist()) if z2 is not None else set()
        names3 = set(z3.namelist())
        for (ex_id, vid), reps in by_rec.items():
            n3 = f"Ex{ex_id}/{vid}-30fps.npy"
            if n3 not in names3:
                continue
            a3 = compute_angles_rehab3d(np.load(z3.open(n3), allow_pickle=False))
            for cam in ("c17", "c18"):
                if source_kind == "oracle_2d":
                    n2 = f"Ex{ex_id}/{vid}-{cam}-30fps.npy"
                    if n2 not in names2:
                        continue
                    a2 = compute_angles_rehab2d(np.load(z2.open(n2), allow_pickle=False))
                    n = min(len(a2), len(a3))
                    conf = np.ones((n, 9), np.float32)
                    a2_arr = a2[:n]
                else:
                    npz_p = cache_dir / f"{vid}-{cam}.npz"
                    if not npz_p.is_file():
                        continue
                    with np.load(npz_p,allow_pickle=False) as d:
                        required={'coco17','angles9','valid_mask'}
                        if not required.issubset(d.files): raise ValueError(f"Cache schema missing keys {npz_p}")
                        if d['angles9'].ndim!=2 or d['angles9'].shape[1]!=9:
                            raise ValueError(f"Invalid angles9 shape {npz_p}")
                        if not np.isfinite(d['coco17']).all() or not np.isfinite(d['angles9']).all():
                            raise ValueError(f"Nonfinite cache {npz_p}")
                        if not np.isin(d['valid_mask'],[0,1]).all(): raise ValueError(f"Nonbinary valid_mask {npz_p}")
                        kpts = d["coco17"].astype(np.float32)
                        a2_arr = d["angles9"].astype(np.float32)
                        if kpts.shape != (len(a2_arr),17,3):
                            raise ValueError(f"Cache shape mismatch {npz_p}")
                        n = min(len(a2_arr), len(a3))
                        a2_arr = a2_arr[:n]
                        conf = np.stack([coco17_joint_confidences_to_angles9(kpts[i]) for i in range(n)], axis=0)
                        if "valid_mask" in d:
                            if d["valid_mask"].shape != (len(kpts),):
                                raise ValueError(f"Invalid valid_mask shape {npz_p}")
                            vm = d["valid_mask"][:n].astype(np.float32)[:, None]
                            conf = conf * vm
                if n == 0 or not np.isfinite(a2_arr).all() or not np.isfinite(a3[:n]).all():
                    raise ValueError(f"Empty/nonfinite recording {vid}-{cam}")
                valid = np.any(conf > 0,axis=1)
                win = tgt = None
                if with_training_windows:
                    win, tgt, _ = build_causal_examples([(a2_arr, conf, a3[:n], 1.0, ex_id)])
                lw = np.zeros(n, np.float32)
                rep_slices = []
                for r in reps:
                    lo, hi = max(0, r["first_frame"]), min(n, r["last_frame"] + 1)
                    if hi <= lo:
                        continue
                    if r["mocap_erroneous"] == 0:
                        lw[lo:hi] = 1.0
                    rep_slices.append({
                        "lo": lo, "hi": hi, "exercise_id": ex_id, "subtype": r["exercise_subtype"],
                        "correctness": r["correctness"], "mocap_erroneous": r["mocap_erroneous"],
                    })
                for r in reps:
                    if r["mocap_erroneous"]:
                        lw[max(0,r["first_frame"]):min(n,r["last_frame"]+1)] = 0.0
                lw *= valid
                bundle[(vid, cam)] = {
                    "video_id": vid, "camera": cam, "person_id": str(reps[0]["person_id"]),
                    "valid": valid, "win": win, "raw": a2_arr, "gt3d": a3[:n], "tgt": tgt, "lw": lw, "reps": rep_slices,
                }
    return bundle


def _predict_residual(model, win, batch_size=512):
    import torch
    model.eval()
    device = next(model.parameters()).device
    deltas = []
    with torch.no_grad():
        for i in range(0, len(win), batch_size):
            xb = torch.from_numpy(win[i : i + batch_size]).to(device)
            deltas.append(model(xb).cpu().numpy())
    return np.concatenate(deltas, axis=0) if deltas else np.empty((0, 9), np.float32)


def _predict_recording(model, win, raw, batch_size=512):
    delta = _predict_residual(model, win, batch_size)
    return np.clip(raw + delta, 0.0, 180.0).astype(np.float32)


def _score_bundle_slices(items, *, rep_evidence=None):
    from sklearn.metrics import f1_score
    raw_err,cal_err = [],[]
    labels = {"all":([],[],[]),"clean":([],[],[])}
    abstained = 0
    for rec,cal in items:
        for rep in rec["reps"]:
            lo,hi = rep["lo"],rep["hi"]
            valid = rec.get("valid",np.ones(len(cal),dtype=bool))[lo:hi]
            evidence = None
            if rep_evidence is not None:
                evidence = {"person_id": rec["person_id"], "video_id": rec["video_id"],
                            "camera": rec["camera"], "exercise_id": rep["exercise_id"],
                            "lo": lo, "hi_exclusive": hi, "valid_frames": int(valid.sum()),
                            "mocap_erroneous": bool(rep["mocap_erroneous"]),
                            "correctness": int(rep["correctness"]), "raw_correct": None,
                            "cal_correct": None, "angle_count": 0}
            if not valid.any():
                if evidence is not None:
                    rep_evidence(evidence)
                abstained += 1
                continue
            raw = rec["raw"][lo:hi][valid]; predicted=cal[lo:hi][valid]
            if not rep["mocap_erroneous"]:
                raw_error = raw - rec["gt3d"][lo:hi][valid]
                cal_error = predicted - rec["gt3d"][lo:hi][valid]
                raw_err.append(raw_error)
                cal_err.append(cal_error)
                if evidence is not None:
                    evidence.update(angle_count=int(raw_error.size),
                                    raw_abs_sum=float(np.abs(raw_error).sum(dtype=np.float64)),
                                    cal_abs_sum=float(np.abs(cal_error).sum(dtype=np.float64)),
                                    raw_squared_sum=float(np.square(raw_error).sum(dtype=np.float64)),
                                    cal_squared_sum=float(np.square(cal_error).sum(dtype=np.float64)))
            yr=evaluate_rep_correctness(rep["exercise_id"],raw,rep["subtype"])["correct"]
            yc=evaluate_rep_correctness(rep["exercise_id"],predicted,rep["subtype"])["correct"]
            if evidence is not None:
                evidence.update(raw_correct=int(yr), cal_correct=int(yc))
                rep_evidence(evidence)
            for key in (("all",) if rep["mocap_erroneous"] else ("all","clean")):
                labels[key][0].append(rep["correctness"]);labels[key][1].append(yr);labels[key][2].append(yc)
    if not raw_err: raise ValueError("No valid clean evaluation frames")
    re,ce=np.concatenate(raw_err),np.concatenate(cal_err)
    out={"raw_mae_deg":float(np.mean(np.abs(re))),"cal_mae_deg":float(np.mean(np.abs(ce))),
         "raw_rmse_deg":float(np.sqrt(np.mean(re**2))),"cal_rmse_deg":float(np.sqrt(np.mean(ce**2))),
         "abstained_view_reps":abstained}
    for key,(truth,yr,yc) in labels.items():
        out[key+"_view_reps"]=len(truth)
        out["raw_rep_macro_f1_"+key]=float(f1_score(truth,yr,labels=[0,1],average="macro",zero_division=0))
        out["cal_rep_macro_f1_"+key]=float(f1_score(truth,yc,labels=[0,1],average="macro",zero_division=0))
    return out


def validate_fold(train,test):
    if not train or not test: raise ValueError("Empty fold")
    if {v["person_id"] for v in train} & {v["person_id"] for v in test}:
        raise ValueError("Subject leakage in evaluation fold")
    if {v["video_id"] for v in train} & {v["video_id"] for v in test}:
        raise ValueError("Recording leakage in evaluation fold")


def release_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def _export_and_probe_onnx(model, out_path: Path):
    import inspect
    import torch
    import onnxruntime as ort
    model_cpu = model.cpu().eval()
    sample = torch.randn(1, WINDOW_SIZE, INPUT_DIM, dtype=torch.float32)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        model_cpu, sample, str(out_path), opset_version=17,
        input_names=["input"], output_names=["residual_deg"],
        dynamic_axes={"input": {0: "batch"}, "residual_deg": {0: "batch"}},
        **export_kw,
    )
    model_cpu.eval()
    options=ort.SessionOptions(); options.intra_op_num_threads=4; options.inter_op_num_threads=1
    sess = ort.InferenceSession(str(out_path), sess_options=options, providers=["CPUExecutionProvider"])
    probe = np.random.default_rng(7).normal(size=(1, WINDOW_SIZE, INPUT_DIM)).astype(np.float32)
    with torch.no_grad():
        expected = model_cpu(torch.from_numpy(probe)).numpy()
    actual = sess.run(None, {sess.get_inputs()[0].name: probe})[0]
    parity = float(np.max(np.abs(expected - actual)))
    if not np.isfinite(parity) or parity > 1e-4:
        raise RuntimeError(f"PyTorch/ONNX parity failed: {parity}")
    for _ in range(10):
        sess.run(None, {sess.get_inputs()[0].name: probe})
    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(None, {sess.get_inputs()[0].name: probe})
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    return {"opset": 17, "onnx_max_abs_diff": parity, "cpu_step_latency_ms": cpu_ms}


def evaluate_source(source_kind, split, bundle, candidates, seeds, epochs, batch_size, *, evidence=None):
    report = {"source": source_kind, "status": "MEASURED", "candidates": {}}
    folds = split["loso_folds"]

    def emit(items, protocol, kind, seed, fold_index, train_camera=None):
        if evidence is None:
            return
        def record(rep):
            context = {"source": source_kind, "candidate": kind, "seed": seed, "fold": fold_index,
                       "protocol": protocol, "train_camera": train_camera}
            evidence.write(json.dumps({**context, **rep}, allow_nan=False) + "\n")
        _score_bundle_slices(items, rep_evidence=record)
        evidence.flush()

    for kind in candidates:
        print(f"[Tab 3] Evaluating {kind} ({source_kind}) across {len(seeds)} seed(s)...", flush=True)
        loso_runs, cv_runs = [], []
        for seed in seeds:
            oof_items = []
            for fold_index, fold in enumerate(folds):
                train_vids = set(fold["train_recordings"])
                test_vids = set(fold["test_recordings"])
                tr = [v for k, v in bundle.items() if v["video_id"] in train_vids]
                te = [v for k, v in bundle.items() if v["video_id"] in test_vids]
                validate_fold(tr,te)
                tx = np.concatenate([v["win"] for v in tr], axis=0)
                ty = np.concatenate([v["tgt"] for v in tr], axis=0)
                tw = np.concatenate([v["lw"] for v in tr], axis=0)
                m = train_one(kind, tx, ty, tw, epochs, batch_size, seed)
                del tx, ty, tw
                items = [(rec, _predict_recording(m, rec["win"], rec["raw"])) for rec in te]
                emit(items, "loso", kind, seed, fold_index)
                oof_items.extend(items)
                del m
                release_cuda()
            loso_runs.append(_score_bundle_slices(oof_items))

            cv_items = []
            for fold_index, fold in enumerate(folds):
                for tr_cam, te_cam in (("c17", "c18"), ("c18", "c17")):
                    tr = [v for k, v in bundle.items() if v["camera"] == tr_cam and v["video_id"] in set(fold["train_recordings"])]
                    te = [v for k, v in bundle.items() if v["camera"] == te_cam and v["video_id"] in set(fold["test_recordings"])]
                    validate_fold(tr,te)
                    tx = np.concatenate([v["win"] for v in tr], axis=0)
                    ty = np.concatenate([v["tgt"] for v in tr], axis=0)
                    tw = np.concatenate([v["lw"] for v in tr], axis=0)
                    m = train_one(kind, tx, ty, tw, epochs, batch_size, seed)
                    del tx, ty, tw
                    items = [(rec, _predict_recording(m, rec["win"], rec["raw"])) for rec in te]
                    emit(items, "cross_view", kind, seed, fold_index, tr_cam)
                    cv_items.extend(items)
                    del m
                    release_cuda()
            cv_runs.append(_score_bundle_slices(cv_items))

        def agg(runs):
            out = {}
            for key in ("raw_mae_deg", "cal_mae_deg", "raw_rmse_deg", "cal_rmse_deg", "raw_rep_macro_f1_all", "cal_rep_macro_f1_all", "raw_rep_macro_f1_clean", "cal_rep_macro_f1_clean"):
                vals = [r[key] for r in runs]
                out[key] = {
                    "mean": float(np.mean(vals)),
                    "ci95_half": float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                }
            return out

        report["candidates"][kind] = {"loso": agg(loso_runs), "cross_view": agg(cv_runs)}
    winner = min(candidates, key=lambda c: report["candidates"][c]["loso"]["cal_mae_deg"]["mean"])
    report["winner"] = winner
    return report


def preflight_sources(root,cache_dir,source="both",check_models=True):
    """Verify complete source contents/folds before a costly GPU sweep."""
    split=json.loads(SPLITS.read_text(encoding="utf-8"))
    rows=load_rehab24(root)
    expected={(r['video_id'],cam) for r in rows for cam in ('c17','c18')}
    report={"status":"VERIFIED_LOCAL_DATA_PREFLIGHT","sources":{},"trained_metrics":"UNVERIFIED"}
    for src in (["gate_b","oracle_2d"] if source=="both" else [source]):
        bundle=_load_source_bundle(src,root,cache_dir)
        if set(bundle)!=expected: raise ValueError(f"Incomplete source {src}: {len(bundle)}/130 views")
        if len({r['person_id'] for r in bundle.values()})!=10: raise ValueError("Expected 10 subjects")
        tests=[]
        for fold in split['loso_folds']:
            tr=[r for r in bundle.values() if r['video_id'] in fold['train_recordings']]
            te=[r for r in bundle.values() if r['video_id'] in fold['test_recordings']]
            validate_fold(tr,te)
            tests.extend((r['video_id'],r['camera']) for r in te)
            for a,b in [('c17','c18'),('c18','c17')]:
                validate_fold([r for r in tr if r['camera']==a],[r for r in te if r['camera']==b])
        if len(tests)!=len(expected) or set(tests)!=expected:raise ValueError("LOSO coverage mismatch")
        zero_valid=[]
        for key,r in bundle.items():
            if not r['valid'].any():zero_valid.append(key)
            for rep in r['reps']:
                if rep['mocap_erroneous'] and r['lw'][rep['lo']:rep['hi']].any():
                    raise ValueError("Erroneous MoCap interval entered loss")
        if zero_valid:raise ValueError(f"Views with zero valid frames: {zero_valid}")
        view_reps=sum(len(r['reps']) for r in bundle.values())
        clean_view_reps=sum(not rep['mocap_erroneous'] for r in bundle.values() for rep in r['reps'])
        if view_reps!=2*len(rows) or clean_view_reps!=2*sum(not r['mocap_erroneous'] for r in rows):
            raise ValueError('Repetition coverage lost after stream alignment')
        clipped=[]
        for row in rows:
            for cam in ('c17','c18'):
                n=len(bundle[(row['video_id'],cam)]['raw'])
                if row['first_frame']<0 or row['last_frame']>=n:
                    clipped.append({'recording':row['video_id'],'camera':cam,'rep':int(row['repetition_number']),
                                    'tail_frames_removed':max(0,row['last_frame']-(n-1))})
        report['sources'][src]={"views":len(bundle),"subjects":10,"loso_folds":10,"cross_view_folds":20,
                               "bad_mocap_mask":"VERIFIED","covered_view_reps":view_reps,
                               "clean_view_reps":clean_view_reps,"clipped_repetition_bounds":clipped,
                               "alignment_scope":"indexed frame alignment with min-length slicing; not a timestamp-level or clinical validation"}
        del bundle; gc.collect()
    if check_models:
        import torch
        report['models']={}
        for kind in ('residual_mlp','causal_tcn','small_gru'):
            torch.manual_seed(42)
            m=build_model(kind)
            x=torch.randn(2,WINDOW_SIZE,INPUT_DIM)
            out=m(x)
            if out.shape!=(2,9):raise ValueError("Calibrator shape mismatch")
            loss=out.square().mean();loss.backward()
            if not torch.isfinite(loss):raise ValueError("Nonfinite preflight loss")
            probe=_export_and_probe_onnx(m,ROOT/'.pytest_cache'/'tab3_preflight'/f'{kind}.onnx')
            report['models'][kind]={"parameters":sum(p.numel() for p in m.parameters()),"export_probe":probe}
            del m;release_cuda()
    return report


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--train", action="store_true"); p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--source", choices=("both", "gate_b", "oracle_2d"), default="both")
    p.add_argument("--epochs", type=int, default=12); p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--candidates", nargs="+", default=["residual_mlp", "causal_tcn", "small_gru"])
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--cache-dir", default=str(ROOT / "splits" / "rehab24_gate_b_cache"))
    p.add_argument("--output", default=str(ROOT / "splits" / "tab3_calibration_results.json"))
    p.add_argument("--fold-evidence", type=Path, help="New local JSONL for held-out rep metrics")
    args = p.parse_args(argv)
    if args.smoke_test:
        print(json.dumps(smoke_summary(root=args.data_root), indent=2)); return 0
    if args.preflight:
        print(json.dumps(preflight_sources(args.data_root,Path(args.cache_dir),args.source),indent=2)); return 0
    if not args.train:
        p.error("select --train or --smoke-test")
    split = json.loads(SPLITS.read_text(encoding="utf-8"))
    seeds = (args.seed,) if args.seed is not None else tuple(args.seeds)
    if args.fold_evidence is not None and (len(seeds) < 3 or len(set(seeds)) != len(seeds)):
        p.error("--fold-evidence requires at least three distinct seeds without repetitions")
    candidates = tuple(args.candidates)
    sources = ["gate_b", "oracle_2d"] if args.source == "both" else [args.source]
    results = {"protocol": "10-subject LOSO + subject-disjoint Cross-View LOSO (c17<->c18), 15 mocap_erroneous masked (1057 clean reps)", "sources": {}}
    primary_bundle = None
    primary_winner = None
    for src in sources:
        bundle = _load_source_bundle(src, args.data_root, Path(args.cache_dir))
        if len(bundle) < 130:
            raise ValueError(f"Incomplete {src}: {len(bundle)}/130 views; refusing partial benchmark")
        print(f"Loaded {len(bundle)} views for {src}",flush=True)
        if args.fold_evidence is None:
            rep = evaluate_source(src, split, bundle, candidates, seeds, args.epochs, args.batch_size)
        else:
            path = args.fold_evidence.with_name(f"{args.fold_evidence.stem}_{src}.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as evidence:
                rep = evaluate_source(src, split, bundle, candidates, seeds, args.epochs, args.batch_size,
                                      evidence=evidence)
        results["sources"][src] = rep
        if primary_bundle is None or src == "gate_b":
            primary_bundle = bundle
            primary_winner = rep["winner"]
        if bundle is not primary_bundle:
            del bundle
            gc.collect()
    if primary_bundle is not None and primary_winner is not None:
        all_items = list(primary_bundle.values())
        tx = np.concatenate([v["win"] for v in all_items], axis=0)
        ty = np.concatenate([v["tgt"] for v in all_items], axis=0)
        tw = np.concatenate([v["lw"] for v in all_items], axis=0)
        final_model = train_one(primary_winner, tx, ty, tw, args.epochs, args.batch_size, seeds[0])
        del tx, ty, tw
        results["winner"] = primary_winner
        results["export"] = _export_and_probe_onnx(final_model, ROOT / "models" / "tab3_angle_calib.onnx")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    if "export" not in results:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
