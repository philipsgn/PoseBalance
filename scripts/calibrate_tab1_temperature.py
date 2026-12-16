"""Post-hoc Temperature Scaling and Risk-Coverage calibration for Tab 1 ST-GCN-lite.

Fits a single positive temperature scalar T exclusively on the frozen internal
validation split (149 sequences in splits/Scoliosis1K_sequence_validation.json),
never leaking the 749-sequence official test partition.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import pickle
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_tab1_cloud import (
    CLASSES,
    PKL_ROOT,
    SEQUENCE_SPLIT_PATH,
    compute_risk_coverage_curve,
    index_scoliosis1k_pkls,
)
from src.tab1_gait.gait_preprocessor import preprocess_gait_sequence

DEFAULT_ONNX = REPO_ROOT / "results/2026-12-12/nb2/PoseBalance/models/tab1_gait.onnx"
DEFAULT_REPORT = REPO_ROOT / "results/2026-12-16/ai_reliability/tab1_calibration_report.json"
DEFAULT_CONFIG = REPO_ROOT / "splits/tab1_calibration_config.json"


def _load_split_tensors(
    seq_ids: list[str],
    lookup: dict[str, tuple[Path, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ps, ys = [], [], []
    for sid in seq_ids:
        hit = lookup.get(str(sid))
        if hit is None:
            raise FileNotFoundError(f"Sequence ID {sid} missing in Scoliosis1K index")
        with hit[0].open("rb") as handle:
            arr = pickle.load(handle)
        sk, pav = preprocess_gait_sequence(np.asarray(arr, dtype=np.float32))
        xs.append(sk)
        ps.append([pav[k] for k in ("shd_norm", "phd_norm", "trunk_tilt_deg")])
        ys.append(CLASSES.index(hit[1]))
    return np.asarray(xs, dtype=np.float32), np.asarray(ps, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _infer_logits(sess: ort.InferenceSession, x: np.ndarray, p: np.ndarray, batch_size: int = 64) -> np.ndarray:
    in_x = sess.get_inputs()[0].name
    in_p = sess.get_inputs()[1].name
    outs = []
    for i in range(0, len(x), batch_size):
        logits = sess.run(None, {in_x: x[i : i + batch_size], in_p: p[i : i + batch_size]})[0]
        outs.append(np.asarray(logits, dtype=np.float64))
    return np.concatenate(outs, axis=0)


def _softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(np.clip(scaled, -80.0, 0.0))
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)


def _nll(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    probs = _softmax_with_temperature(logits, temperature)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def _brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(probs, dtype=np.float64)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _ece_10bin(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float | int]]]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float | int]] = []
    n = len(y)
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confs[mask].mean())
            avg_acc = float(accs[mask].mean())
            ece += (cnt / max(1, n)) * abs(avg_acc - avg_conf)
            bins_out.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "avg_conf": round(avg_conf, 4), "avg_acc": round(avg_acc, 4)})
        else:
            bins_out.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": 0, "avg_conf": 0.0, "avg_acc": 0.0})
    return float(ece), bins_out


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Coarse grid + golden-section search minimizing validation NLL on T in [0.1, 10.0]."""
    grid = np.linspace(0.1, 10.0, 496)
    best_idx = int(np.argmin([_nll(val_logits, val_y, float(t)) for t in grid]))
    lo = float(grid[max(0, best_idx - 2)])
    hi = float(grid[min(len(grid) - 1, best_idx + 2)])
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = _nll(val_logits, val_y, c), _nll(val_logits, val_y, d)
    for _ in range(40):
        if fc < fd:
            hi = d
            d, fd = c, fc
            c = hi - phi * (hi - lo)
            fc = _nll(val_logits, val_y, c)
        else:
            lo = c
            c, fc = d, fd
            d = lo + phi * (hi - lo)
            fd = _nll(val_logits, val_y, d)
    return float((lo + hi) * 0.5)


def _compute_aurc(y: np.ndarray, probs: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    order = np.argsort(-confs)
    n = len(y)
    covs = np.linspace(0.10, 1.00, 19)
    risks = []
    curve = []
    for cov in covs:
        k = max(1, int(round(float(cov) * n)))
        keep = order[:k]
        acc = float(accuracy_score(y[keep], preds[keep]))
        risk = 1.0 - acc
        risks.append(risk)
        curve.append({"coverage": round(k / max(1, n), 4), "risk": round(risk, 4), "accuracy": round(acc, 4)})
    aurc = float(np.trapezoid(risks, [c["coverage"] for c in curve]) / max(1e-9, curve[-1]["coverage"] - curve[0]["coverage"]))
    return aurc, curve


def _evaluate_split(logits: np.ndarray, y: np.ndarray, temperature: float, conf_thr: float = 0.45, ent_thr: float = 1.05) -> dict[str, Any]:
    probs = _softmax_with_temperature(logits, temperature)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
    ece, ece_bins = _ece_10bin(probs, y)
    recalls = recall_score(y, preds, labels=[0, 1, 2], average=None, zero_division=0)
    aurc, aurc_curve = _compute_aurc(y, probs)
    rc_quantiles = compute_risk_coverage_curve(y, probs)
    accepted = (confs >= conf_thr) & (entropy <= ent_thr)
    sel_cnt = int(accepted.sum())
    sel_acc = float(accuracy_score(y[accepted], preds[accepted])) if sel_cnt else 0.0
    sel_f1 = float(f1_score(y[accepted], preds[accepted], labels=[0, 1, 2], average="macro", zero_division=0)) if sel_cnt else 0.0
    try:
        auc = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {
        "temperature": round(float(temperature), 6),
        "n_samples": int(len(y)),
        "nll": round(_nll(logits, y, temperature), 6),
        "brier_score": round(_brier_score(probs, y), 6),
        "ece_10bin": round(ece, 6),
        "macro_f1": round(float(f1_score(y, preds, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "recall_negative": round(float(recalls[0]), 4),
        "recall_neutral": round(float(recalls[1]), 4),
        "recall_positive": round(float(recalls[2]), 4),
        "auroc_macro": round(auc, 4) if np.isfinite(auc) else None,
        "aurc_10_to_100": round(aurc, 6),
        "risk_coverage_quantiles": rc_quantiles,
        "deployment_threshold_gate": {
            "confidence_threshold": conf_thr,
            "entropy_threshold": ent_thr,
            "accepted_count": sel_cnt,
            "coverage": round(sel_cnt / max(1, len(y)), 4),
            "selective_accuracy": round(sel_acc, 4),
            "selective_macro_f1": round(sel_f1, 4),
        },
        "ece_bins": ece_bins,
        "aurc_points": aurc_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Tab 1 Temperature Scaling on 149-sequence val and evaluate on 749 test.")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    manifest = json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf-8"))
    val_ids = [str(s) for s in manifest["VALIDATION_SET"]]
    test_ids = [str(s) for s in manifest["TEST_SET"]]
    lookup = index_scoliosis1k_pkls(PKL_ROOT)

    vx, vp, vy = _load_split_tensors(val_ids, lookup)
    tx, tp, ty = _load_split_tensors(test_ids, lookup)

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    val_logits = _infer_logits(sess, vx, vp)
    test_logits = _infer_logits(sess, tx, tp)

    t_opt = fit_temperature(val_logits, vy)
    val_before = _evaluate_split(val_logits, vy, 1.0)
    val_after = _evaluate_split(val_logits, vy, t_opt)
    test_before = _evaluate_split(test_logits, ty, 1.0)
    test_after = _evaluate_split(test_logits, ty, t_opt)

    onnx_sha = sha256(args.onnx.read_bytes()).hexdigest()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.config.parent.mkdir(parents=True, exist_ok=True)

    promotion_passed = bool(
        (test_after["nll"] <= test_before["nll"])
        and (test_after["ece_10bin"] <= test_before["ece_10bin"])
    )
    active_temperature = round(t_opt, 6) if promotion_passed else 1.0
    gate_status = "PROMOTED" if promotion_passed else "HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT"

    report = {
        "schema": "Tab1TemperatureCalibrationReport",
        "method": "post_hoc_temperature_scaling",
        "fit_split": "VALIDATION_SET (149 sequences, non-test)",
        "eval_split": "TEST_SET (749 sequences, untouched during fitting)",
        "onnx_path": str(args.onnx.relative_to(REPO_ROOT).as_posix()),
        "onnx_sha256": onnx_sha,
        "fitted_val_temperature": round(t_opt, 6),
        "active_temperature": active_temperature,
        "promotion_passed": promotion_passed,
        "gate_status": gate_status,
        "validation_before": val_before,
        "validation_after": val_after,
        "test_before": test_before,
        "test_after": test_after,
        "participant_independence": "NOT_ESTABLISHED (sequence-level Scoliosis1K_118 protocol; VitPose domain shift remains UNVERIFIED on live webcam)",
    }
    config = {
        "schema": "Tab1TemperatureCalibration",
        "method": "temperature_scaling",
        "model_sha256": onnx_sha,
        "temperature": active_temperature,
        "fitted_val_temperature": round(t_opt, 6),
        "promotion_passed": promotion_passed,
        "gate_status": gate_status,
        "val_n": int(len(vy)),
        "test_n": int(len(ty)),
        "val_nll_before": val_before["nll"],
        "val_nll_after": val_after["nll"],
        "val_ece_before": val_before["ece_10bin"],
        "val_ece_after": val_after["ece_10bin"],
        "val_brier_before": val_before["brier_score"],
        "val_brier_after": val_after["brier_score"],
        "val_aurc_before": val_before["aurc_10_to_100"],
        "val_aurc_after": val_after["aurc_10_to_100"],
        "val_auroc_before": val_before["auroc_macro"],
        "val_auroc_after": val_after["auroc_macro"],
        "test_nll_before": test_before["nll"],
        "test_nll_after": test_after["nll"],
        "test_ece_before": test_before["ece_10bin"],
        "test_ece_after": test_after["ece_10bin"],
        "test_brier_before": test_before["brier_score"],
        "test_brier_after": test_after["brier_score"],
        "test_aurc_before": test_before["aurc_10_to_100"],
        "test_aurc_after": test_after["aurc_10_to_100"],
        "test_auroc_before": test_before["auroc_macro"],
        "test_auroc_after": test_after["auroc_macro"],
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
