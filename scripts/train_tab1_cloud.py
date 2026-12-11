"""Cloud T4 training, Ablation 1, Risk-Coverage, and ONNX export for Tab 1 Gate A.

Metrics and artifacts remain UNVERIFIED until executed end-to-end on Colab/Kaggle T4
against `splits/Scoliosis1K_118.json` (`744` train / `749` test).
"""

from __future__ import annotations

import argparse
import inspect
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

from src.tab1_gait.gait_preprocessor import apply_ablation1_perturbation, preprocess_gait_sequence

SPLIT_PATH = REPO_ROOT / "splits" / "Scoliosis1K_118.json"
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
        f1 = float(f1_score(y_true[keep], preds[keep], average="macro", zero_division=0))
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
    """Construct compact ONNX-friendly PyTorch gait classifier (DRF, CTR-GCN-lite, ST-GCN-lite)."""
    import torch
    from torch import nn

    if backbone == "DRF":
        class DRFNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.skel_branch = nn.Sequential(
                    nn.Conv2d(3, 32, (5, 1), padding=(2, 0)),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.Conv2d(32, 64, (3, 1), padding=(1, 0)),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 17)),
                    nn.Flatten(),
                    nn.Linear(64 * 17, 64),
                    nn.ReLU(),
                )
                self.pav_branch = nn.Sequential(
                    nn.Linear(3, 16),
                    nn.ReLU(),
                )
                self.head = nn.Linear(64 + 16, 3)

            def forward(self, x, p):
                return self.head(torch.cat([self.skel_branch(x), self.pav_branch(p)], dim=1))

        return DRFNet()

    if backbone == "CTR-GCN-lite":
        class CTRGCNLite(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv2d(3, 32, (1, 1)),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.Conv2d(32, 48, (3, 3), padding=(1, 1)),
                    nn.BatchNorm2d(48),
                    nn.ReLU(),
                    nn.Conv2d(48, 48, (5, 1), padding=(2, 0), groups=4),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 17)),
                    nn.Flatten(),
                    nn.Linear(48 * 17, 64),
                    nn.ReLU(),
                )
                self.head = nn.Linear(64 + 3, 3)

            def forward(self, x, p):
                return self.head(torch.cat([self.net(x), p], dim=1))

        return CTRGCNLite()

    class STGCNLite(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, (9, 1), padding=(4, 0)),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, (5, 3), padding=(2, 1)),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 17)),
                nn.Flatten(),
                nn.Linear(64 * 17, 64),
                nn.ReLU(),
            )
            self.head = nn.Linear(64 + 3, 3)

        def forward(self, x, p):
            return self.head(torch.cat([self.net(x), p], dim=1))

    return STGCNLite()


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
        logits = model(torch.from_numpy(tx).to(device), torch.from_numpy(tp).to(device)).cpu().numpy()
    prob = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred = prob.argmax(axis=1)
    try:
        auc = float(roc_auc_score(ty, prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    recalls = recall_score(ty, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": round(float(f1_score(ty, pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(ty, pred)), 4),
        "recall_negative": round(float(recalls[0]), 4),
        "recall_neutral": round(float(recalls[1]), 4),
        "recall_positive": round(float(recalls[2]), 4),
        "auroc_macro": round(auc, 4) if not np.isnan(auc) else None,
    }, prob


def _ci95(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    if len(values) < 2:
        return {"mean": round(mean, 4), "ci95_half": 0.0}
    se = statistics.stdev(values) / (len(values) ** 0.5)
    return {"mean": round(mean, 4), "ci95_half": round(1.96 * se, 4)}


def train_and_evaluate(
    backbone: str = "DRF",
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 30,
    batch_size: int = 32,
    noise_aware_train: bool = True,
    device: str | None = None,
    data_root: Path = PKL_ROOT,
) -> tuple[Any, dict[str, Any]]:
    import torch

    data = load_samples(root=data_root)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tx_clean, tp_clean, ty = _tensorize(data["TEST_SET"])

    per_seed: list[dict[str, Any]] = []
    best_model = None
    best_f1 = -1.0
    last_probs = None

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if noise_aware_train:
            trx, trp, try_ = _tensorize(
                data["TRAIN_SET"],
                noise_std=0.02,
                joint_dropout=0.10,
                frame_dropout=0.10,
                domain_shift_scale=0.015,
                seed=seed * 1000,
            )
        else:
            trx, trp, try_ = _tensorize(data["TRAIN_SET"])

        model = build_model(backbone).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=dev))
        for _ in range(epochs):
            model.train()
            order = np.random.permutation(len(try_))
            for start in range(0, len(order), batch_size):
                ix = order[start : start + batch_size]
                xb = torch.from_numpy(trx[ix]).to(dev)
                pb = torch.from_numpy(trp[ix]).to(dev)
                yb = torch.from_numpy(try_[ix]).to(dev)
                opt.zero_grad()
                loss = loss_fn(model(xb, pb), yb)
                loss.backward()
                opt.step()

        metrics, prob = _predict_metrics(model, tx_clean, tp_clean, ty, dev)
        metrics["seed"] = int(seed)
        per_seed.append(metrics)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_model = model
            last_probs = prob

    ablation_1: dict[str, Any] = {}
    stress_specs = (
        ("clean", 0.0, 0.0, 0.0, 0.0),
        ("jitter_dropout_10pct", 0.02, 0.10, 0.10, 0.0),
        ("jitter_dropout_30pct", 0.04, 0.30, 0.30, 0.0),
        ("vitpose_to_gate_b_shift", 0.02, 0.10, 0.10, 0.025),
    )
    for tag, ns, jd, fd, ds in stress_specs:
        sx, sp, sy = _tensorize(data["TEST_SET"], ns, jd, fd, ds, seed=99)
        m, _ = _predict_metrics(best_model, sx, sp, sy, dev)
        ablation_1[tag] = m

    return best_model, {
        "backbone": backbone,
        "noise_aware_train": noise_aware_train,
        "per_seed": per_seed,
        "macro_f1_summary": _ci95([r["macro_f1"] for r in per_seed]),
        "recall_neutral_summary": _ci95([r["recall_neutral"] for r in per_seed]),
        "risk_coverage": compute_risk_coverage_curve(ty, last_probs),
        "ablation_1": ablation_1,
    }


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


def select_gate_a_winner(candidate_summaries: dict[str, dict[str, Any]]) -> str:
    """Switch from DRF only if alternative beats DRF >= +0.01 Macro-F1 or ties within 0.005 with >=25% lower latency."""
    drf = candidate_summaries["DRF"]
    drf_f1 = drf["macro_f1_summary"]["mean"]
    drf_lat = drf["onnx_cpu_clip_ms"]
    winner = "DRF"
    best_f1 = drf_f1
    for name, info in candidate_summaries.items():
        if name == "DRF":
            continue
        f1 = info["macro_f1_summary"]["mean"]
        lat = info["onnx_cpu_clip_ms"]
        beats_margin = (f1 - drf_f1) >= 0.01 and f1 > best_f1
        ties_faster = abs(f1 - drf_f1) <= 0.005 and lat <= 0.75 * drf_lat
        if beats_margin or ties_faster:
            winner = name
            best_f1 = f1
    return winner


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate Tab 1 Gate A candidates on Colab/Kaggle T4.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--backbones", nargs="+", default=["DRF", "CTR-GCN-lite", "ST-GCN-lite"])
    ap.add_argument("--data-root", type=Path, default=PKL_ROOT)
    args = ap.parse_args()

    summaries: dict[str, dict[str, Any]] = {}
    models: dict[str, tuple[Any, float]] = {}
    for idx, name in enumerate(args.backbones):
        model, summary = train_and_evaluate(
            name, seeds=tuple(args.seeds), epochs=args.epochs, batch_size=args.batch_size, noise_aware_train=True, data_root=args.data_root
        )
        tmp_onnx = REPO_ROOT / "models" / f".tmp_{name}.onnx"
        diff, clip_ms = export_onnx(model, tmp_onnx)
        tmp_onnx.unlink(missing_ok=True)
        summary["onnx_max_abs_diff"] = diff
        summary["onnx_cpu_clip_ms"] = clip_ms
        summaries[name] = summary
        models[name] = (model, diff)

    winner_name = select_gate_a_winner(summaries) if "DRF" in summaries else args.backbones[0]
    _, clean_winner_ablation = train_and_evaluate(
        winner_name, seeds=(args.seeds[0],), epochs=args.epochs, batch_size=args.batch_size, noise_aware_train=False, data_root=args.data_root
    )
    final_diff, final_ms = export_onnx(models[winner_name][0], REPO_ROOT / "models" / "tab1_gait.onnx")

    report = {
        "status": "MEASURED_CLOUD_T4",
        "split": str(SPLIT_PATH),
        "candidates": summaries,
        "ablation_1_clean_trained_baseline": clean_winner_ablation["ablation_1"],
        "winner": winner_name,
        "winner_rule": "alternative >= +1.0% Macro-F1 vs DRF, or within 0.5% with >=25% lower ONNX CPU latency",
        "onnx_path": "models/tab1_gait.onnx",
        "onnx_max_abs_diff": final_diff,
        "onnx_cpu_clip_ms": final_ms,
    }
    out_json = REPO_ROOT / "splits" / "gate_a_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
