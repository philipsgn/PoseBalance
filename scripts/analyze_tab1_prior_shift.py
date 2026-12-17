"""Mechanistic prior-shift and unsupervised Saerens EM diagnostic study for Tab 1 ST-GCN-lite.

Strictly diagnostic (0 GPU, zero test-label leakage during adaptation); runtime config in
splits/tab1_calibration_config.json remains locked at temperature = 1.0
(HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT).
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calibrate_tab1_temperature import (
    DEFAULT_ONNX,
    _brier_score,
    _compute_aurc,
    _ece_10bin,
    _infer_logits,
    _load_split_tensors,
    _softmax_with_temperature,
    fit_temperature,
)
from scripts.train_tab1_cloud import (
    CLASSES,
    PKL_ROOT,
    SEQUENCE_SPLIT_PATH,
    compute_risk_coverage_curve,
    index_scoliosis1k_pkls,
)

DEFAULT_CONFIG = REPO_ROOT / "splits/tab1_calibration_config.json"
DEFAULT_OUT = REPO_ROOT / "results/2026-12-16/ai_reliability/tab1_prior_shift_analysis.json"


def _ece_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict[str, float | int]]]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins_out: list[dict[str, float | int]] = []
    n = len(y)
    for b in range(int(n_bins)):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (confs >= lo) & (confs <= hi if b == int(n_bins) - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confs[mask].mean())
            avg_acc = float(accs[mask].mean())
            ece += (cnt / max(1, n)) * abs(avg_acc - avg_conf)
            bins_out.append(
                {
                    "bin_lo": round(lo, 4),
                    "bin_hi": round(hi, 4),
                    "count": cnt,
                    "avg_conf": round(avg_conf, 4),
                    "avg_acc": round(avg_acc, 4),
                }
            )
        else:
            bins_out.append(
                {"bin_lo": round(lo, 4), "bin_hi": round(hi, 4), "count": 0, "avg_conf": 0.0, "avg_acc": 0.0}
            )
    return float(ece), bins_out


def saerens_em_adapt(
    probs: np.ndarray,
    source_prior: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Unsupervised EM label-shift adaptation (Saerens, Latinne & Decaestecker, 2002)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    pi_s = np.clip(np.asarray(source_prior, dtype=np.float64), 1e-12, 1.0)
    pi_s = pi_s / np.sum(pi_s)
    pi_t = pi_s.copy()
    iters = 0
    for step in range(1, int(max_iter) + 1):
        iters = step
        ratio = np.clip(pi_t / pi_s, 1e-12, 1e12)
        weighted = p * ratio[None, :]
        post = weighted / np.maximum(np.sum(weighted, axis=1, keepdims=True), 1e-12)
        next_pi = np.mean(post, axis=0)
        next_pi = np.clip(next_pi, 1e-12, 1.0)
        next_pi = next_pi / np.sum(next_pi)
        delta = float(np.max(np.abs(next_pi - pi_t)))
        pi_t = next_pi
        if delta <= float(tol):
            break
    ratio = np.clip(pi_t / pi_s, 1e-12, 1e12)
    weighted = p * ratio[None, :]
    post = weighted / np.maximum(np.sum(weighted, axis=1, keepdims=True), 1e-12)
    return post, pi_t, iters


def _reweight_prior(probs: np.ndarray, source_prior: np.ndarray, target_prior: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    pi_s = np.clip(np.asarray(source_prior, dtype=np.float64), 1e-12, 1.0)
    pi_t = np.clip(np.asarray(target_prior, dtype=np.float64), 1e-12, 1.0)
    weighted = p * (pi_t / pi_s)[None, :]
    return weighted / np.maximum(np.sum(weighted, axis=1, keepdims=True), 1e-12)


def _evaluate_probs(probs: np.ndarray, y: np.ndarray, estimated_prior: np.ndarray | None = None) -> dict[str, Any]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    preds = np.argmax(p, axis=1)
    p_true = p[np.arange(len(y)), y]
    nll = float(-np.mean(np.log(p_true)))
    ece_15, ece_15_bins = _ece_bins(p, y, n_bins=15)
    ece_10, _ = _ece_10bin(p, y, n_bins=10)
    aurc, _ = _compute_aurc(y, p)
    recalls = recall_score(y, preds, labels=[0, 1, 2], average=None, zero_division=0)
    try:
        auroc = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        auroc = float("nan")

    per_class = {}
    for cid, cname in enumerate(CLASSES):
        mask = y == cid
        per_class[cname] = {
            "count": int(mask.sum()),
            "empirical_prior": round(float(np.mean(mask)), 6),
            "mean_predicted_prob": round(float(np.mean(p[:, cid])), 6),
            "class_conditional_nll": round(float(-np.mean(np.log(p_true[mask]))), 6) if mask.any() else None,
            "recall": round(float(recalls[cid]), 4),
            "predicted_count": int(np.sum(preds == cid)),
        }

    out = {
        "nll": round(nll, 6),
        "ece_15bin": round(ece_15, 6),
        "ece_10bin": round(ece_10, 6),
        "brier_score": round(_brier_score(p, y), 6),
        "macro_f1": round(float(f1_score(y, preds, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "auroc_macro": round(auroc, 4) if np.isfinite(auroc) else None,
        "aurc_10_to_100": round(aurc, 6),
        "risk_coverage_quantiles": compute_risk_coverage_curve(y, p),
        "mean_predicted_prior": {cname: round(float(np.mean(p[:, cid])), 6) for cid, cname in enumerate(CLASSES)},
        "per_class_decomposition": per_class,
        "ece_15_bins": ece_15_bins,
    }
    if estimated_prior is not None:
        out["estimated_target_prior"] = {cname: round(float(estimated_prior[cid]), 6) for cid, cname in enumerate(CLASSES)}
    return out


def analyze_prior_shift(onnx_path: Path, config_path: Path, out_path: Path) -> dict[str, Any]:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Tab 1 ONNX model missing: {onnx_path}")
    onnx_sha = sha256(onnx_path.read_bytes()).hexdigest()
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if cfg.get("model_sha256") and str(cfg["model_sha256"]).lower() != onnx_sha.lower():
        raise RuntimeError(f"ONNX SHA-256 mismatch: expected {cfg['model_sha256']}, got {onnx_sha}")

    manifest = json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf-8"))
    fit_ids = [str(s) for s in manifest.get("FIT_SET", [])]
    val_ids = [str(s) for s in manifest["VALIDATION_SET"]]
    test_ids = [str(s) for s in manifest["TEST_SET"]]

    overlap_vt = sorted(set(val_ids) & set(test_ids))
    overlap_ft = sorted(set(fit_ids) & set(test_ids))
    overlap_fv = sorted(set(fit_ids) & set(val_ids))
    if overlap_vt or overlap_ft or overlap_fv:
        raise RuntimeError(f"Split overlap detected: vt={overlap_vt[:3]}, ft={overlap_ft[:3]}, fv={overlap_fv[:3]}")

    lookup = index_scoliosis1k_pkls(PKL_ROOT)
    vx, vp, vy = _load_split_tensors(val_ids, lookup)
    tx, tp, ty = _load_split_tensors(test_ids, lookup)
    fy = np.array([CLASSES.index(lookup[sid][1]) for sid in fit_ids], dtype=np.int64) if fit_ids else None

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    val_logits = _infer_logits(sess, vx, vp)
    test_logits = _infer_logits(sess, tx, tp)

    t_opt = fit_temperature(val_logits, vy)

    val_counts = np.bincount(vy, minlength=len(CLASSES)).astype(np.float64)
    test_counts = np.bincount(ty, minlength=len(CLASSES)).astype(np.float64)
    val_prior = val_counts / val_counts.sum()
    test_prior = test_counts / test_counts.sum()
    fit_prior = (np.bincount(fy, minlength=len(CLASSES)).astype(np.float64) / len(fy)) if fy is not None and len(fy) else None

    p_v = np.clip(val_prior, 1e-12, 1.0)
    p_t = np.clip(test_prior, 1e-12, 1.0)
    m_mix = 0.5 * (p_v + p_t)
    kl_test_given_val = float(np.sum(p_t * np.log(p_t / p_v)))
    kl_val_given_test = float(np.sum(p_v * np.log(p_v / p_t)))
    js_div = float(0.5 * np.sum(p_v * np.log(p_v / m_mix)) + 0.5 * np.sum(p_t * np.log(p_t / m_mix)))

    probs_raw_t1 = _softmax_with_temperature(test_logits, 1.0)
    probs_val_temp = _softmax_with_temperature(test_logits, t_opt)
    probs_raw_em, est_prior_raw_em, iters_raw_em = saerens_em_adapt(probs_raw_t1, val_prior, max_iter=200, tol=1e-7)
    probs_temp_em, est_prior_temp_em, iters_temp_em = saerens_em_adapt(probs_val_temp, val_prior, max_iter=200, tol=1e-7)
    probs_oracle = _reweight_prior(probs_raw_t1, val_prior, test_prior)

    methods = {
        "raw_T1": {
            "deployment_status": "ACTIVE_RUNTIME_LOCKED",
            "uses_test_labels": False,
            **_evaluate_probs(probs_raw_t1, ty),
        },
        "val_temp_scaled": {
            "deployment_status": "REJECTED_BY_OOS_GATE",
            "uses_test_labels": False,
            "temperature": round(float(t_opt), 6),
            **_evaluate_probs(probs_val_temp, ty),
        },
        "raw_T1_plus_unsupervised_saerens_em": {
            "deployment_status": "DIAGNOSTIC_ONLY",
            "uses_test_labels": False,
            "em_iterations": iters_raw_em,
            "prior_l1_error": round(float(np.sum(np.abs(est_prior_raw_em - test_prior))), 6),
            **_evaluate_probs(probs_raw_em, ty, estimated_prior=est_prior_raw_em),
        },
        "val_temp_scaled_plus_unsupervised_saerens_em": {
            "deployment_status": "DIAGNOSTIC_ONLY",
            "uses_test_labels": False,
            "temperature": round(float(t_opt), 6),
            "em_iterations": iters_temp_em,
            "prior_l1_error": round(float(np.sum(np.abs(est_prior_temp_em - test_prior))), 6),
            **_evaluate_probs(probs_temp_em, ty, estimated_prior=est_prior_temp_em),
        },
        "oracle_prior_shift_bound": {
            "deployment_status": "ORACLE_DIAGNOSTIC_ONLY_NEVER_DEPLOY",
            "uses_test_labels": True,
            **_evaluate_probs(probs_oracle, ty, estimated_prior=test_prior),
        },
    }

    report = {
        "schema": "Tab1PriorShiftAnalysisReport",
        "model_path": str(onnx_path.relative_to(REPO_ROOT).as_posix()),
        "model_sha256": onnx_sha,
        "runtime_calibration_gate_status": cfg.get("gate_status", "HOLD_RAW_T1_DUE_TO_PRIOR_SHIFT"),
        "runtime_active_temperature": float(cfg.get("temperature", 1.0)),
        "fitted_val_temperature": round(float(t_opt), 6),
        "split_integrity": {
            "fit_n": int(len(fit_ids)),
            "val_n": int(len(vy)),
            "test_n": int(len(ty)),
            "val_test_overlap": len(overlap_vt),
            "fit_test_overlap": len(overlap_ft),
            "fit_val_overlap": len(overlap_fv),
        },
        "prior_shift_summary": {
            "classes": list(CLASSES),
            "fit_prior": {c: round(float(fit_prior[i]), 6) for i, c in enumerate(CLASSES)} if fit_prior is not None else None,
            "val_prior": {c: round(float(val_prior[i]), 6) for i, c in enumerate(CLASSES)},
            "test_prior": {c: round(float(test_prior[i]), 6) for i, c in enumerate(CLASSES)},
            "val_counts": {c: int(val_counts[i]) for i, c in enumerate(CLASSES)},
            "test_counts": {c: int(test_counts[i]) for i, c in enumerate(CLASSES)},
            "kl_test_given_val": round(kl_test_given_val, 6),
            "kl_val_given_test": round(kl_val_given_test, 6),
            "js_divergence_nats": round(js_div, 6),
        },
        "test_set_methods": methods,
        "scope_note": (
            "Sequence-level Scoliosis1K_118 splits. The oracle uses the empirical test-label prior "
            "as a diagnostic comparison for prior adjustment. Relative to raw T=1, this adjustment "
            "improves NLL and ECE while reducing Macro-F1, and provides no upper bound on F1. "
            "The oracle is never deployed. Active runtime stays at temperature = 1.0."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        k: {
            "nll": v["nll"],
            "ece_15bin": v["ece_15bin"],
            "ece_10bin": v["ece_10bin"],
            "brier": v["brier_score"],
            "macro_f1": v["macro_f1"],
            "auroc": v["auroc_macro"],
            "aurc": v["aurc_10_to_100"],
            "est_prior": v.get("estimated_target_prior"),
        }
        for k, v in methods.items()
    }
    print(json.dumps({"prior_shift": report["prior_shift_summary"], "methods": compact}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Tab 1 class prior shift and unsupervised Saerens EM on TEST_SET.")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    analyze_prior_shift(args.onnx, args.config, args.output)


if __name__ == "__main__":
    main()
