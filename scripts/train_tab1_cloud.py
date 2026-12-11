"""Cloud T4 training, Ablation 1, Risk-Coverage, and ONNX export for Tab 1 Gate A.

Metrics and artifacts remain UNVERIFIED until executed end-to-end on Colab/Kaggle T4
against `splits/Scoliosis1K_118.json` (`744` train / `749` test).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import hashlib
import json
import pickle
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tab1_gait.gait_preprocessor import PREPROCESSING_VERSION, apply_ablation1_perturbation, preprocess_gait_sequence

SPLIT_PATH = REPO_ROOT / "splits" / "Scoliosis1K_118.json"
SEQUENCE_SPLIT_PATH = REPO_ROOT / "splits" / "Scoliosis1K_sequence_validation.json"
PKL_ROOT = REPO_ROOT / "dataset" / "Scoliosis1k" / "extracted" / "Scoliosis1K-pose-pkl"
CLASSES = ("negative", "neutral", "positive")
CLASS_WEIGHTS = (0.4161, 3.3514, 3.3514)


def index_scoliosis1k_pkls(root: Path = PKL_ROOT) -> dict[str, tuple[Path, str]]:
    """Map 5-digit sequence folder ID (e.g. '00000') to (.pkl path, lowercase label)."""
    root_path = Path(root)
    lookup: dict[str, tuple[Path, str]] = {}
    if not root_path.exists():
        return lookup
    for f in root_path.rglob("*.pkl"):
        rel_parts = f.relative_to(root_path).parts
        if not rel_parts:
            continue
        seq_id = rel_parts[0]
        label = next((c for c in CLASSES if c in {p.lower() for p in rel_parts}), None)
        if label is not None and seq_id not in lookup:
            lookup[seq_id] = (f, label)
    return lookup


def load_samples(split_path: Path = SPLIT_PATH, root: Path = PKL_ROOT) -> dict[str, list[tuple[np.ndarray, int]]]:
    """Load official Scoliosis1K_118 TRAIN_SET (744) and TEST_SET (749) by sequence ID."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    lookup = index_scoliosis1k_pkls(root)
    out: dict[str, list[tuple[np.ndarray, int]]] = {}
    for part in ("TRAIN_SET", "TEST_SET"):
        rows: list[tuple[np.ndarray, int]] = []
        missing = 0
        for sid in split[part]:
            hit = lookup.get(str(sid))
            if hit is None:
                missing += 1
                continue
            with open(hit[0], "rb") as handle:
                arr = pickle.load(handle)
            rows.append((np.asarray(arr, dtype=np.float32), CLASSES.index(hit[1])))
        if missing:
            raise FileNotFoundError(f"{part}: missing {missing} sequences under {root}")
        out[part] = rows
    return out


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    quantiles: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
) -> list[dict[str, float]]:
    """Evaluate Macro-F1 across Selective Prediction confidence retention fractions."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    n = len(y_true)
    order = np.argsort(-confs)
    curve: list[dict[str, float]] = []
    for cov in quantiles:
        k = max(1, int(round(cov * n)))
        keep = order[:k]
        f1 = float(f1_score(y_true[keep], preds[keep], average="macro", labels=[0, 1, 2], zero_division=0))
        acc = float(accuracy_score(y_true[keep], preds[keep]))
        curve.append(
            {
                "target_coverage": float(cov),
                "actual_coverage": round(k / max(1, n), 4),
                "min_confidence": round(float(confs[keep[-1]]), 4),
                "macro_f1": round(f1, 4),
                "accuracy": round(acc, 4),
            }
        )
    return curve


def build_model(backbone: str = "DRF"):
    """Compact research variants; not reproductions of published DRF/GCN weights."""
    import torch
    from torch import nn
    if backbone not in ("DRF", "CTR-GCN-lite", "ST-GCN-lite"):
        raise ValueError(backbone)
    # COCO-17 anatomical edges, symmetric message passing plus self connections.
    edges = ((0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(5,6),(5,7),(7,9),
             (6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
    adj = torch.eye(17)
    for u,v in edges:
        adj[u,v] = adj[v,u] = 1.0
    adj = adj / adj.sum(dim=0, keepdim=True)

    class GraphTemporal(nn.Module):
        def __init__(self, cin, cout, adaptive=False):
            super().__init__()
            self.register_buffer("adjacency", adj.clone())
            self.value = nn.Conv2d(cin, cout, 1)
            self.adaptive = adaptive
            if adaptive:
                self.query = nn.Conv2d(cin, cout, 1)
                self.key = nn.Conv2d(cin, cout, 1)
                self.alpha = nn.Parameter(torch.zeros(1))
            self.temporal = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, (5,1), stride=(2,1), padding=(2,0)),
                nn.BatchNorm2d(cout), nn.ReLU())
        def forward(self, x):
            a = self.adjacency
            if self.adaptive:
                # Sample- and channel-specific topology refinement (N,C,V,V).
                q = self.query(x).mean(dim=2)
                k = self.key(x).mean(dim=2)
                a = a + self.alpha * torch.tanh(q.unsqueeze(-1) - k.unsqueeze(-2))
            return self.temporal(torch.matmul(self.value(x), a))

    class GaitNet(nn.Module):
        def __init__(self):
            super().__init__()
            if backbone == "DRF":
                self.features = nn.Sequential(
                    nn.Conv2d(6,32,(5,1),stride=(2,1),padding=(2,0)), nn.BatchNorm2d(32), nn.ReLU(),
                    nn.Conv2d(32,48,(5,1),stride=(2,1),padding=(2,0)), nn.BatchNorm2d(48), nn.ReLU())
            else:
                self.features = nn.Sequential(GraphTemporal(3,32,backbone=="CTR-GCN-lite"),
                                              GraphTemporal(32,48,backbone=="CTR-GCN-lite"))
            # Preserve ordered temporal bins and individual joints after temporal convolutions.
            self.pools = nn.ModuleList([nn.AdaptiveAvgPool2d((t,17)) for t in (1,2,5)])
            self.pose_head = nn.Sequential(nn.Linear(48*8*17,64),nn.ReLU(),nn.Dropout(0.2))
            self.pav_branch = nn.Sequential(nn.Linear(3,16),nn.ReLU())
            self.head = nn.Linear(80,3)
        def forward(self,x,p):
            if backbone == "DRF":
                velocity = torch.cat([torch.zeros_like(x[:,:,:1]), x[:,:,1:]-x[:,:,:-1]],dim=2)
                x = torch.cat([x,velocity],dim=1)
            z = self.features(x)
            z = self.pose_head(torch.cat([pool(z).flatten(1) for pool in self.pools],dim=1))
            # Keep public PAV contract in ratios/degrees, scale internally for the network.
            p = p / p.new_tensor([1.,1.,90.])
            return self.head(torch.cat([z,self.pav_branch(p)],dim=1))
    return GaitNet()


def internal_validation_indices(labels, sequence_ids, subject_map, seed=2026):
    """Fail closed without real subject identities; never infer subjects from sequence IDs."""
    if not subject_map or any(sid not in subject_map for sid in sequence_ids):
        raise ValueError("Subject-disjoint validation requires --subject-map JSON {sequence_id: subject_id}; mapping UNVERIFIED/missing")
    groups = sorted(set(subject_map[sid] for sid in sequence_ids))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(1000):
        vg = set(rng.choice(groups, max(1,round(len(groups)*0.2)), replace=False))
        va = np.array([i for i,sid in enumerate(sequence_ids) if subject_map[sid] in vg])
        tr = np.array([i for i,sid in enumerate(sequence_ids) if subject_map[sid] not in vg])
        if len(tr) and len(va) and len(set(labels[tr])) == len(set(labels[va])) == 3:
            score = abs(len(va)/len(labels)-0.2) + np.abs(np.bincount(labels[va],minlength=3)/len(va)-np.bincount(labels,minlength=3)/len(labels)).sum()
            if best is None or score < best[0]: best = (score,tr,va)
    if best is None:
        raise ValueError("Cannot construct three-class subject-disjoint internal validation")
    return best[1],best[2]


def sequence_validation_indices(labels, sequence_ids, seed=2026):
    """Frozen class-stratified sequence split, not a participant-disjoint claim."""
    labels=np.asarray(labels,dtype=np.int64)
    if len(labels)!=len(sequence_ids) or len(set(sequence_ids))!=len(sequence_ids):
        raise ValueError("Unique sequence IDs and aligned labels required")
    rng=np.random.default_rng(seed);train=[];val=[]
    for cls in range(3):
        ix=np.flatnonzero(labels==cls)
        if len(ix)<2:raise ValueError("Each class needs fitting and validation examples")
        shuffled=rng.permutation(ix);n=max(1,min(len(ix)-1,round(.2*len(ix))))
        val.extend(shuffled[:n]);train.extend(shuffled[n:])
    return np.array(sorted(train)),np.array(sorted(val))


def verify_sequence_manifest(labels, sequence_ids, test_ids):
    """Reject drift in the committed sequence-level protocol before GPU training."""
    manifest=json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf-8"))
    tri,vai=sequence_validation_indices(labels,sequence_ids)
    expected={"FIT_SET":[sequence_ids[i] for i in tri],
              "VALIDATION_SET":[sequence_ids[i] for i in vai],"TEST_SET":test_ids}
    if manifest["seed"]!=2026 or manifest["source_sha256"]!=hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest():
        raise ValueError("Frozen validation manifest source/seed mismatch")
    if any(manifest[key]!=value for key,value in expected.items()):
        raise ValueError("Frozen validation membership mismatch")
    return tri,vai


def release_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def _tensorize(
    rows: list[tuple[np.ndarray, int]],
    noise_std: float = 0.0,
    joint_dropout: float = 0.0,
    frame_dropout: float = 0.0,
    domain_shift_scale: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ps, ys = [], [], []
    use_perturb = any(v > 0.0 for v in (noise_std, joint_dropout, frame_dropout, domain_shift_scale))
    for idx, (arr, label) in enumerate(rows):
        seq = (
            apply_ablation1_perturbation(
                arr,
                noise_std=noise_std,
                joint_dropout=joint_dropout,
                frame_dropout=frame_dropout,
                domain_shift_scale=domain_shift_scale,
                seed=seed + idx,
            )
            if use_perturb
            else arr
        )
        sk, pav = preprocess_gait_sequence(seq)
        xs.append(sk)
        ps.append([pav[k] for k in ("shd_norm", "phd_norm", "trunk_tilt_deg")])
        ys.append(label)
    return np.asarray(xs, np.float32), np.asarray(ps, np.float32), np.asarray(ys, np.int64)


def _predict_metrics(model, tx: np.ndarray, tp: np.ndarray, ty: np.ndarray, device: str) -> tuple[dict[str, Any], np.ndarray]:
    import torch

    model.eval()
    with torch.no_grad():
        logits = np.concatenate([model(torch.from_numpy(tx[i:i+32]).to(device), torch.from_numpy(tp[i:i+32]).to(device)).cpu().numpy() for i in range(0,len(tx),32)])
    prob = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred = prob.argmax(axis=1)
    try:
        auc = float(roc_auc_score(ty, prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    recalls = recall_score(ty, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": round(float(f1_score(ty, pred, labels=[0,1,2], average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(ty, pred)), 4),
        "recall_negative": round(float(recalls[0]), 4),
        "recall_neutral": round(float(recalls[1]), 4),
        "recall_positive": round(float(recalls[2]), 4),
        "auroc_macro": round(auc, 4) if not np.isnan(auc) else None,
    }, prob


SEED_UNCERTAINTY_NOTE = (
    "Mean +/- sample SD (ddof=1) describes optimization-seed variability on one fixed split. "
    "The 95% CI is an interval for the seed-run mean conditional on this dataset, split and "
    "training recipe, assuming independent seed runs; it is not a participant-clustered CI, "
    "external-validation evidence or a guarantee for unseen participants. Participant mapping "
    "is unavailable in the current sequence-level protocol."
)


def _ci95(values: list[float]) -> dict[str, Any]:
    """Describe seed variability; preserve legacy mean/ci95_half JSON keys."""
    if not values or not np.isfinite(values).all():
        raise ValueError("At least one finite seed metric is required")
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n >= 2 else None
    # Gate A CLI requires exactly three distinct seeds: t(.975, df=2).
    critical = 4.303 if n == 3 else 12.706 if n == 2 else 1.96
    half = critical * sd / (n ** 0.5) if sd is not None else None
    return {"mean": round(mean, 4), "sd": round(sd, 4) if sd is not None else None,
            "n": n, "ci95_half": round(half, 4) if half is not None else None,
            "ci_method": "not_estimable" if n < 2 else "student_t" if n in (2, 3) else "normal_approximation",
            "uncertainty_note": SEED_UNCERTAINTY_NOTE}


def train_and_evaluate(backbone="DRF", seeds=(42,43,44), epochs=30, batch_size=32,
                       noise_aware_train=True, device=None, data_root=PKL_ROOT, subject_map=None, validation_unit="sequence"):
    import torch
    if epochs < 1 or not seeds: raise ValueError("positive epochs and seeds required")
    data = load_samples(root=data_root)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    subject_map = subject_map or {}
    ids = [str(s) for s in split["TRAIN_SET"]]
    test_ids = [str(s) for s in split["TEST_SET"]]
    labels = np.array([y for _,y in data["TRAIN_SET"]])
    if set(ids)&set(test_ids):raise ValueError("Official train/test sequence overlap")
    if validation_unit=="subject":
        if any(s not in subject_map for s in ids+test_ids):
            raise ValueError("Subject mode requires genuine mapping for all sequences")
        if {subject_map[s] for s in ids}&{subject_map[s] for s in test_ids}:
            raise ValueError("Official train/test subject overlap detected")
        tri,vai=internal_validation_indices(labels,ids,subject_map)
    elif validation_unit=="sequence":
        tri,vai=sequence_validation_indices(labels,ids)
    else:raise ValueError("Unknown validation unit")
    train_rows = [data["TRAIN_SET"][i] for i in tri]
    vx,vp,vy = _tensorize([data["TRAIN_SET"][i] for i in vai])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    stress_specs = (("clean",0.,0.,0.,0.), ("jitter_dropout_10pct",.02,.10,.10,0.),
                    ("jitter_dropout_30pct",.04,.30,.30,0.), ("vitpose_to_gate_b_shift",.02,.10,.10,.025))
    per_seed, stress_runs, validation = [], {s[0]:[] for s in stress_specs}, []
    best_model,best_val,best_probs = None,-1.,None
    counts = np.bincount(labels[tri],minlength=3)
    weights = len(tri)/(3*counts)
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        model = build_model(backbone).to(dev)
        opt = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=dev))
        checkpoint,seed_val,best_epoch = None,-1.,None
        for epoch in range(epochs):
            # Fresh perturbations each epoch; validation is always clean.
            trx,trp,try_ = _tensorize(train_rows, .02 if noise_aware_train else 0.,
                .1 if noise_aware_train else 0., .1 if noise_aware_train else 0.,
                .015 if noise_aware_train else 0., seed=seed*10000+epoch*1000)
            model.train()
            for ix in np.array_split(np.random.permutation(len(try_)), max(1,int(np.ceil(len(try_)/batch_size)))):
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(torch.from_numpy(trx[ix]).to(dev),torch.from_numpy(trp[ix]).to(dev)),torch.from_numpy(try_[ix]).to(dev))
                loss.backward(); opt.step()
            vm,_ = _predict_metrics(model,vx,vp,vy,dev)
            if vm["macro_f1"] > seed_val:
                seed_val,best_epoch = vm["macro_f1"],epoch+1
                checkpoint = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(checkpoint)
        validation.append({"seed":seed,"macro_f1":seed_val,"best_epoch":best_epoch})
        clean_probs = None
        for tag,ns,jd,fd,ds in stress_specs:
            sx,sp,sy = _tensorize(data["TEST_SET"],ns,jd,fd,ds,seed=99)
            m,prob = _predict_metrics(model,sx,sp,sy,dev)
            m["seed"] = seed; stress_runs[tag].append(m)
            if tag == "clean": per_seed.append(m); clean_probs = prob
        # Seed selection depends exclusively on internal validation, never test.
        if seed_val > best_val:
            best_val = seed_val
            best_model = build_model(backbone).cpu()
            best_model.load_state_dict(checkpoint); best_model.eval()
            best_probs = clean_probs
            selected_seed = seed
        del model,opt,checkpoint,loss; release_cuda()
    def aggregate(runs):
        return {"per_seed":runs, "macro_f1_summary":_ci95([r["macro_f1"] for r in runs])}
    test_y = np.array([y for _,y in data["TEST_SET"]])
    baselines = majority_reference_baselines(labels,test_y)
    return best_model, {"backbone":backbone,"architecture":"compact research variant; published reproduction UNVERIFIED",
        "uncertainty_note":SEED_UNCERTAINTY_NOTE,
        "noise_aware_train":noise_aware_train,"selected_seed":selected_seed,
        "evaluation_unit":validation_unit,"participant_independence":"VERIFIED_BY_MAPPING" if validation_unit=="subject" else "NOT_ESTABLISHED",
        "validation_split_seed":2026,"fit_sequences":len(tri),"validation_sequences":len(vai),"validation_per_seed":validation,
        "validation_macro_f1_summary":_ci95([v["macro_f1"] for v in validation]),
        "validation_train_ids":[ids[i] for i in tri],"validation_ids":[ids[i] for i in vai],
        "class_weights":weights.tolist(),**baselines,
        "per_seed":per_seed,"macro_f1_summary":_ci95([r["macro_f1"] for r in per_seed]),
        "recall_neutral_summary":_ci95([r["recall_neutral"] for r in per_seed]),
        "risk_coverage":compute_risk_coverage_curve(test_y,best_probs),
        "ablation_1":{k:aggregate(v) for k,v in stress_runs.items()}}


def export_onnx(model, path: str | Path = REPO_ROOT / "models" / "tab1_gait.onnx", runs_for_latency: int = 30) -> tuple[float, float]:
    """Export PyTorch model to ONNX opset>=17, assert <=1e-4 parity, and measure CPU ms/clip."""
    import onnxruntime as ort
    import torch

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    x = torch.randn(2, 3, 120, 17)
    p = torch.randn(2, 3)
    export_kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        model,
        (x, p),
        str(out_path),
        input_names=["skeleton", "pav"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"skeleton": {0: "batch"}, "pav": {0: "batch"}, "logits": {0: "batch"}},
        **export_kw,
    )
    model.eval()  # exporter can restore child modes; reset before parity
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"skeleton": x.numpy(), "pav": p.numpy()})[0]
    with torch.no_grad():
        ref = model(x, p).numpy()
    diff = float(np.max(np.abs(got - ref)))
    if diff > 1e-4:
        raise RuntimeError(f"ONNX parity failed: max_abs_diff={diff}")

    sx, sp = x[:1].numpy(), p[:1].numpy()
    sess.run(None, {"skeleton": sx, "pav": sp})
    t0 = time.perf_counter()
    for _ in range(runs_for_latency):
        sess.run(None, {"skeleton": sx, "pav": sp})
    latency_ms = (time.perf_counter() - t0) * 1000.0 / max(1, runs_for_latency)
    return diff, round(latency_ms, 3)


def select_gate_a_winner(candidate_summaries):
    """Choose by internal validation only. Test metrics only veto scientific acceptance."""
    if not candidate_summaries: return None
    key = "validation_macro_f1_summary"
    def score(info): return info[key]["mean"]
    base = "DRF" if "DRF" in candidate_summaries else next(iter(candidate_summaries))
    winner = base
    drf = candidate_summaries[base]
    for name,info in candidate_summaries.items():
        beats = score(info)-score(drf) >= .01 and score(info)>score(candidate_summaries[winner])
        ties = abs(score(info)-score(drf))<=.005 and info["onnx_cpu_clip_ms"]<=.75*drf["onnx_cpu_clip_ms"]
        if beats or ties: winner=name
    return winner


def majority_reference_baselines(train_y,test_y):
    """Keep deployable train-majority and test-majority oracle acceptance distinct."""
    train_y=np.asarray(train_y,dtype=np.int64)
    test_y=np.asarray(test_y,dtype=np.int64)
    if not len(train_y) or not len(test_y): raise ValueError("Nonempty labels required")
    train_class=int(np.argmax(np.bincount(train_y,minlength=3)))
    test_class=int(np.argmax(np.bincount(test_y,minlength=3)))
    def score(cls):
        return float(f1_score(test_y,np.full_like(test_y,cls),labels=[0,1,2],average="macro",zero_division=0))
    return {"train_majority_baseline_macro_f1":score(train_class),
            "majority_baseline_macro_f1":score(test_class),
            "acceptance_baseline_role":"test-majority constant-class oracle; post-selection veto only, never seed/checkpoint/candidate selection"}


def quality_failure_reasons(info):
    reasons=[]
    runs=info.get("per_seed",[])
    if len(runs)!=3 or len({r.get("seed") for r in runs})!=3:
        reasons.append("Exactly three distinct seed results are required")
    if not info["macro_f1_summary"]["mean"]>info["majority_baseline_macro_f1"]:
        reasons.append("Mean test Macro-F1 does not exceed the majority acceptance baseline")
    for run in runs:
        for cls in CLASSES:
            if not run.get("recall_"+cls,0)>0:
                reasons.append(f"Seed {run.get('seed')}: {cls} recall is zero")
    return reasons


def passes_quality_floor(info):
    return not quality_failure_reasons(info)


def smoke_summary(data_root=PKL_ROOT):
    data=load_samples(root=data_root)
    x,p,y=_tensorize(data["TRAIN_SET"][:3])
    assert x.shape==(3,3,120,17) and p.shape==(3,3) and np.isfinite(x).all()
    return {"train_sequences":len(data["TRAIN_SET"]),"test_sequences":len(data["TEST_SET"]),
            "skeleton_shape":list(x.shape),
            **majority_reference_baselines([y for _,y in data["TRAIN_SET"]],[y for _,y in data["TEST_SET"]]),
            "evaluation_unit":"sequence", "participant_independence":"NOT_ESTABLISHED; accepted dataset limitation",
            "fit_sequences":len(sequence_validation_indices([y for _,y in data["TRAIN_SET"]],list(range(len(data["TRAIN_SET"]))))[0]),
            "validation_sequences":len(sequence_validation_indices([y for _,y in data["TRAIN_SET"]],list(range(len(data["TRAIN_SET"]))))[1]),
            "preprocessing_version":PREPROCESSING_VERSION,
            "gpu_training":"UNVERIFIED"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate Tab 1 Gate A candidates on Colab/Kaggle T4.")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--run-id", help="Notebook run token used to reject stale reports")
    ap.add_argument("--validation-unit",choices=("sequence","subject"),default="sequence")
    ap.add_argument("--subject-map", type=Path, help="Verified JSON sequence_id -> subject_id for all 1493 sequences")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--backbones", nargs="+", default=["DRF", "CTR-GCN-lite", "ST-GCN-lite"])
    ap.add_argument("--data-root", type=Path, default=PKL_ROOT)
    args = ap.parse_args()

    if args.smoke_test:
        print(json.dumps(smoke_summary(args.data_root),indent=2)); return
    if len(args.seeds)!=3 or len(set(args.seeds))!=3:
        ap.error("Gate A and Ablation 1 require exactly three distinct seeds")
    if args.validation_unit=="subject" and args.subject_map is None:
        ap.error("--subject-map required for optional subject validation")
    subject_map = json.loads(args.subject_map.read_text(encoding="utf-8")) if args.subject_map else None
    if args.validation_unit=="sequence":
        official=json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
        lookup=index_scoliosis1k_pkls(args.data_root)
        verify_sequence_manifest([CLASSES.index(lookup[s][1]) for s in official["TRAIN_SET"]],
                                 official["TRAIN_SET"],official["TEST_SET"])
    summaries: dict[str, dict[str, Any]] = {}
    models: dict[str, tuple[Any, float]] = {}
    for idx, name in enumerate(args.backbones):
        model, summary = train_and_evaluate(
            name, seeds=tuple(args.seeds), epochs=args.epochs, batch_size=args.batch_size, noise_aware_train=True, data_root=args.data_root, subject_map=subject_map, validation_unit=args.validation_unit
        )
        tmp_onnx = REPO_ROOT / "models" / f".tmp_{name}.onnx"
        diff, clip_ms = export_onnx(model, tmp_onnx)
        tmp_onnx.unlink(missing_ok=True)
        summary["onnx_max_abs_diff"] = diff
        summary["onnx_cpu_clip_ms"] = clip_ms
        summaries[name] = summary
        models[name] = (model.cpu(), diff)
        release_cuda()

    winner_name = select_gate_a_winner(summaries)
    clean_model, clean_winner_ablation = train_and_evaluate(
        winner_name, seeds=tuple(args.seeds), epochs=args.epochs, batch_size=args.batch_size, noise_aware_train=False, data_root=args.data_root, subject_map=subject_map, validation_unit=args.validation_unit
    )
    del clean_model
    release_cuda()
    final_diff, final_ms = export_onnx(models[winner_name][0], REPO_ROOT / "models" / "tab1_gait.onnx")

    report = {
        "run_id":args.run_id,
        "status": "PASS" if passes_quality_floor(summaries[winner_name]) else "FAIL",
        "completion_status":"TRAINING_COMPLETED_GATE_PASS" if passes_quality_floor(summaries[winner_name]) else "TRAINING_COMPLETED_GATE_FAIL",
        "quality_failure_reasons":quality_failure_reasons(summaries[winner_name]),
        "preprocessing_version":PREPROCESSING_VERSION,
        "training_device": "cuda" if __import__("torch").cuda.is_available() else "cpu",
        "evaluation_unit":args.validation_unit,
        "participant_independence":"NOT_ESTABLISHED" if args.validation_unit=="sequence" else "VERIFIED_BY_MAPPING",
        "interpretation":"sequence-level research benchmark; not clinical validation or evidence of generalization to new participants",
        "split": str(SPLIT_PATH),
        "split_sha256":hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        "sequence_validation_manifest":str(SEQUENCE_SPLIT_PATH) if args.validation_unit=="sequence" else None,
        "uncertainty_note":SEED_UNCERTAINTY_NOTE,
        "candidates": summaries,
        "ablation_1_clean_trained_baseline": clean_winner_ablation["ablation_1"],
        "selected_candidate": winner_name,
        "winner": winner_name if passes_quality_floor(summaries[winner_name]) else None,
        "winner_rule": "internal validation only: +0.01 Macro-F1 or within 0.005 and 25% faster; test veto: above test-majority oracle acceptance reference and every class recall >0 for all three distinct seeds",
        "onnx_path": "models/tab1_gait.onnx",
        "onnx_max_abs_diff": final_diff,
        "onnx_cpu_clip_ms": final_ms,
    }
    out_json = REPO_ROOT / "splits" / "gate_a_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] == "FAIL":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
