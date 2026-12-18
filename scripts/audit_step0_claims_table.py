"""Step 0 deterministic 0-GPU scientific claims audit and error breakdown across Tabs 1, 2, and 3.

Does NOT retrain any model, modify any frozen split, or re-score locked Phase 4 outer ONNX checkpoints.
Reuses existing feature/image loaders and frozen artifacts to generate:
  - results/2026-12-18/step0_claims_audit/claims_audit.json
  - results/2026-12-18/step0_claims_audit/claims_table.md
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_tab1_prior_shift import _ece_bins, _evaluate_probs
from scripts.calibrate_tab1_temperature import (
    DEFAULT_CONFIG as TAB1_CAL_CONFIG,
    DEFAULT_ONNX as TAB1_DEFAULT_ONNX,
    _infer_logits,
    _load_split_tensors,
    _softmax_with_temperature,
)
from scripts.evaluate_tab2_risk_coverage import DEFAULT_MODEL as TAB2_DEFAULT_ONNX, _spearman_corr
from scripts.train_tab1_cloud import CLASSES as TAB1_CLASSES, PKL_ROOT, SEQUENCE_SPLIT_PATH, index_scoliosis1k_pkls
from scripts.train_tab2_cloud import ROOT as AASCE_ROOT, SPLIT_PATH as AASCE_SPLIT_PATH, load_aasce
from src.tab2_xray.cobb_solver import compute_cobb_output
from src.tab2_xray.landmark_inference import XRayLandmarkOnnx, apply_clahe_xray
from src.tab2_xray.scope_gatekeeper import FilmScopeStatus, evaluate_film_scope
from src.tab3_coach.angles_2d import EXERCISE_META

OUT_DIR = REPO_ROOT / "results/2026-12-18/step0_claims_audit"
TAB1_GATE_A_RESULTS = REPO_ROOT / "results/2026-12-12/nb2/PoseBalance/splits/gate_a_results.json"
TAB1_CAL_REPORT = REPO_ROOT / "results/2026-12-16/ai_reliability/tab1_calibration_report.json"
TAB2_GATE_C_FILES = tuple(REPO_ROOT / f"results/2026-12-17/final_acceptance/tab2_gate_c_recheck_run{i}.json" for i in (1, 2, 3))
TAB2_PHASE7F_GATE = REPO_ROOT / "results/phase7f/audit_18_12/gate_cpu.json"
TAB3_NB4_CSV = REPO_ROOT / "results/2026-12-13/nb4_13_12/comparison.csv"
TAB3_FT1_OUTER_REPORT = REPO_ROOT / "results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/local/outer_report.json"
TAB3_FT1_OUTER_BOOT = REPO_ROOT / "results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/local/participant_bootstrap.json"
TAB3_FT1_OUTER_PREDS = REPO_ROOT / "results/2026-12-14/ft1_aspect_inner/outer_checkpoint_fallback/local/outer_predictions.jsonl"
TAB3_PIXEL_OUTER_ONCE = REPO_ROOT / "results/2026-12-14/ft1_aspect_ratio/outer_once/report.json"
TAB3_REPLAY_130 = REPO_ROOT / "results/2026-12-17/phase7_sprint0/tab3_rep_gt_130views.json"
TAB3_SEEDS = (42, 123, 777)


def _sensitivity_at_target_specificity(y_bin: np.ndarray, pos_scores: np.ndarray, min_spec: float) -> dict[str, Any]:
    fpr, tpr, thresholds = roc_curve(y_bin, pos_scores)
    spec = 1.0 - fpr
    valid = np.where(spec >= min_spec)[0]
    if len(valid) == 0:
        return {"target_specificity": min_spec, "achieved_specificity": None, "sensitivity": None, "threshold": None}
    best_i = int(valid[np.argmax(tpr[valid])])
    thr = float(thresholds[best_i])
    preds = pos_scores >= thr
    tp = int(np.sum(preds & (y_bin == 1)))
    fp = int(np.sum(preds & (y_bin == 0)))
    fn = int(np.sum((~preds) & (y_bin == 1)))
    tn = int(np.sum((~preds) & (y_bin == 0)))
    return {
        "target_specificity": min_spec,
        "achieved_specificity": round(float(tn / max(1, tn + fp)), 4),
        "sensitivity": round(float(tp / max(1, tp + fn)), 4),
        "ppv": round(float(tp / max(1, tp + fp)), 4),
        "threshold": round(thr, 6) if np.isfinite(thr) else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def audit_tab1() -> dict[str, Any]:
    gate_a = json.loads(TAB1_GATE_A_RESULTS.read_text(encoding="utf-8"))
    cal_cfg = json.loads(TAB1_CAL_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf-8"))
    fit_ids = [str(x) for x in manifest["FIT_SET"]]
    val_ids = [str(x) for x in manifest["VALIDATION_SET"]]
    test_ids = [str(x) for x in manifest["TEST_SET"]]
    if len(set(fit_ids) & set(val_ids)) or len(set(fit_ids) & set(test_ids)) or len(set(val_ids) & set(test_ids)):
        raise ValueError("Sequence overlap detected in Tab 1 manifest")

    lookup = index_scoliosis1k_pkls(PKL_ROOT)
    fit_counts = {c: 0 for c in TAB1_CLASSES}
    val_counts = {c: 0 for c in TAB1_CLASSES}
    for sid in fit_ids:
        fit_counts[lookup[sid][1]] += 1
    for sid in val_ids:
        val_counts[lookup[sid][1]] += 1

    tx, tp, ty = _load_split_tensors(test_ids, lookup)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(TAB1_DEFAULT_ONNX), opts, providers=["CPUExecutionProvider"])
    onnx_sha = sha256(TAB1_DEFAULT_ONNX.read_bytes()).hexdigest()
    logits = _infer_logits(sess, tx, tp)
    probs = _softmax_with_temperature(logits, float(cal_cfg.get("temperature", 1.0)))

    test_counts = {c: int(np.sum(ty == i)) for i, c in enumerate(TAB1_CLASSES)}
    maj_idx = int(np.argmax([test_counts[c] for c in TAB1_CLASSES]))
    maj_preds = np.full_like(ty, maj_idx)
    maj_macro_f1 = float(f1_score(ty, maj_preds, labels=[0, 1, 2], average="macro", zero_division=0))

    summary = _evaluate_probs(probs, ty)
    ece15, _ = _ece_bins(probs, ty, n_bins=15)
    pos_bin = (ty == 2).astype(np.int64)
    pos_scores = probs[:, 2]
    argmax_pos = (np.argmax(probs, axis=1) == 2)
    tp_arg = int(np.sum(argmax_pos & (pos_bin == 1)))
    fp_arg = int(np.sum(argmax_pos & (pos_bin == 0)))
    fn_arg = int(np.sum((~argmax_pos) & (pos_bin == 1)))
    tn_arg = int(np.sum((~argmax_pos) & (pos_bin == 0)))

    stgcn_3seed = gate_a["candidates"]["ST-GCN-lite"]
    seed_f1s = [float(r["macro_f1"]) for r in stgcn_3seed["per_seed"]]

    cal_rep = json.loads(TAB1_CAL_REPORT.read_text(encoding="utf-8")) if TAB1_CAL_REPORT.is_file() else {}
    return {
        "onnx_sha256": onnx_sha,
        "deployed_seed": 43,
        "deployed_seed_macro_f1": float(stgcn_3seed["per_seed"][1]["macro_f1"]),
        "three_seed_summary": {
            "seeds": [int(r["seed"]) for r in stgcn_3seed["per_seed"]],
            "per_seed_macro_f1": seed_f1s,
            "mean_macro_f1": round(float(np.mean(seed_f1s)), 4),
            "sd_macro_f1": round(float(np.std(seed_f1s, ddof=1)), 4),
            "headline_must_report": f"{np.mean(seed_f1s):.4f} ± {np.std(seed_f1s, ddof=1):.4f}",
        },
        "majority_test_baseline": {
            "always_class": TAB1_CLASSES[maj_idx],
            "accuracy": round(float(np.mean(maj_preds == ty)), 4),
            "macro_f1": round(maj_macro_f1, 6),
        },
        "splits": {
            "fit_n": len(fit_ids),
            "val_n": len(val_ids),
            "train_pooled_744_counts": {c: fit_counts[c] + val_counts[c] for c in TAB1_CLASSES},
            "test_n": len(test_ids),
            "test_counts": test_counts,
            "test_positive_pct": round(100.0 * test_counts["positive"] / len(ty), 2),
        },
        "deployed_onnx_test_metrics_at_T1": {
            "temperature": float(cal_cfg.get("temperature", 1.0)),
            "gate_status": cal_cfg.get("gate_status"),
            "fitted_val_temperature_held": cal_cfg.get("fitted_val_temperature"),
            "macro_f1": round(float(summary["macro_f1"]), 4),
            "accuracy": round(float(summary["accuracy"]), 4),
            "nll": round(float(summary["nll"]), 4),
            "brier_score": round(float(summary["brier_score"]), 4),
            "ece_10": round(float(summary["ece_10bin"]), 4),
            "ece_15": round(float(summary["ece_15bin"]), 4),
            "auroc_macro_ovr": round(float(roc_auc_score(ty, probs, multi_class="ovr", average="macro")), 4),
            "auroc_positive_vs_rest": round(float(roc_auc_score(pos_bin, pos_scores)), 4),
            "auroc_ovr_per_class": {
                cname: round(float(roc_auc_score((ty == i).astype(np.int64), probs[:, i])), 4)
                for i, cname in enumerate(TAB1_CLASSES)
            },
            "argmax_positive_vs_rest": {
                "sensitivity": round(float(tp_arg / max(1, tp_arg + fn_arg)), 4),
                "specificity": round(float(tn_arg / max(1, tn_arg + fp_arg)), 4),
                "ppv": round(float(tp_arg / max(1, tp_arg + fp_arg)), 4),
                "tp": tp_arg,
                "fp": fp_arg,
                "fn": fn_arg,
                "tn": tn_arg,
            },
            "positive_vs_rest_sensitivity_at_fixed_spec": [
                _sensitivity_at_target_specificity(pos_bin, pos_scores, 0.80),
                _sensitivity_at_target_specificity(pos_bin, pos_scores, 0.90),
            ],
            "calibration_note": cal_rep.get("gate_status"),
        },
        "disclosures": [
            "Cherry-pick guard: 0.5057 is seed 43 only; 3-seed ST-GCN-lite mean +/- SD is 0.4759 +/- 0.0774.",
            "Majority baseline 0.2392 is a low minimum floor (always predicts Positive on shifted 55.94% Positive test set).",
            "TEST_SET (n=749) has been previously evaluated in calibration and prior-shift diagnostics; class ratio (55.94% Positive) does not reflect real school screening prevalence.",
            "Subject-disjointness of Scoliosis1K_118 sequence splits remains UNVERIFIED.",
        ],
    }


def _cobb_band_stats(rows: list[dict[str, Any]], bands: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
    out = []
    for label, lo, hi in bands:
        sub = [r for r in rows if lo <= r["gt_main"] < hi]
        if not sub:
            out.append({"band": label, "n": 0, "mae_deg": None, "median_ae_deg": None, "bias_deg": None, "max_ae_deg": None, "mean_nme": None})
            continue
        ae = np.array([r["abs_err_main"] for r in sub], dtype=np.float64)
        se = np.array([r["signed_err_main"] for r in sub], dtype=np.float64)
        nme = np.array([r["nme"] for r in sub], dtype=np.float64)
        out.append({
            "band": label,
            "n": len(sub),
            "mae_deg": round(float(np.mean(ae)), 4),
            "median_ae_deg": round(float(np.median(ae)), 4),
            "bias_deg": round(float(np.mean(se)), 4),
            "max_ae_deg": round(float(np.max(ae)), 4),
            "mean_nme": round(float(np.mean(nme)), 6),
        })
    return out


def audit_tab2() -> dict[str, Any]:
    bundle = load_aasce(AASCE_ROOT, AASCE_SPLIT_PATH)
    holdout_set = set(bundle["holdout"])
    runner = XRayLandmarkOnnx(model_path=TAB2_DEFAULT_ONNX)
    rows: list[dict[str, Any]] = []

    for idx, fname in enumerate(bundle["filenames"]):
        if fname not in holdout_set:
            continue
        gray = cv2.imread(str(bundle["image_paths"][idx]), cv2.IMREAD_GRAYSCALE)
        if gray is None or not gray.size:
            raise RuntimeError(f"Failed reading AASCE holdout image {fname}")
        h, w = gray.shape[:2]
        work = apply_clahe_xray(gray)
        xy_px, conf = runner.predict(work)
        xy_norm = np.column_stack((np.clip(xy_px[:, 0] / w, 0.0, 1.0), np.clip(xy_px[:, 1] / h, 0.0, 1.0))).astype(np.float32)

        true_flat = bundle["landmarks"][idx].reshape(136)
        true_norm = np.column_stack((true_flat[:68], true_flat[68:])).astype(np.float32)
        true_px = np.column_stack((true_norm[:, 0] * w, true_norm[:, 1] * h))
        diag = max(1e-6, float(np.linalg.norm(true_px.max(axis=0) - true_px.min(axis=0))))
        nme = float(np.linalg.norm(xy_px - true_px, axis=-1).mean() / diag)

        scope = evaluate_film_scope(xy_px, conf)
        pred_cobb = compute_cobb_output(xy_norm, width=w, height=h)
        true_cobb = compute_cobb_output(true_norm, width=w, height=h)
        gt_main, gt_pt, gt_tl = map(float, bundle["angles"][idx])
        ang = pred_cobb["cobb_angles_deg"]
        pred_main = float(ang["main_thoracic"])
        rows.append({
            "filename": str(fname),
            "gt_main": gt_main,
            "pred_main": pred_main,
            "abs_err_main": abs(pred_main - gt_main),
            "signed_err_main": pred_main - gt_main,
            "abs_err_pt": abs(float(ang["proximal_thoracic"]) - gt_pt),
            "abs_err_tl": abs(float(ang["thoracolumbar_lumbar"]) - gt_tl),
            "nme": nme,
            "convexity_correct": bool(pred_cobb["convexity_direction"] == true_cobb["convexity_direction"]),
            "full_spine_ok": scope["film_scope_status"] is FilmScopeStatus.FULL_SPINE_OK,
        })

    if len(rows) != 97:
        raise RuntimeError(f"Expected 97 AASCE holdout images, got {len(rows)}")

    nme_arr = np.array([r["nme"] for r in rows], dtype=np.float64)
    err_arr = np.array([r["abs_err_main"] for r in rows], dtype=np.float64)
    gt_arr = np.array([r["gt_main"] for r in rows], dtype=np.float64)
    pred_arr = np.array([r["pred_main"] for r in rows], dtype=np.float64)
    pearson_r = float(np.corrcoef(nme_arr, err_arr)[0, 1])
    spearman_rho = _spearman_corr(nme_arr, err_arr)

    qs = np.quantile(nme_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    nme_quartiles = []
    for qi in range(4):
        lo, hi = float(qs[qi]), float(qs[qi + 1])
        mask = (nme_arr >= lo) & (nme_arr <= hi if qi == 3 else nme_arr < hi)
        nme_quartiles.append({
            "quartile": f"Q{qi + 1}",
            "n": int(mask.sum()),
            "nme_range": [round(lo, 5), round(hi, 5)],
            "main_cobb_mae_deg": round(float(err_arr[mask].mean()), 4),
        })

    boundary_flips = {}
    for thr in (10.0, 20.0, 40.0):
        gt_ge = gt_arr >= thr
        pred_ge = pred_arr >= thr
        flips = gt_ge != pred_ge
        near = np.abs(gt_arr - thr) <= 5.0
        boundary_flips[f"threshold_{int(thr)}deg"] = {
            "flipped_count": int(flips.sum()),
            "total": len(rows),
            "flip_rate_pct": round(100.0 * float(flips.mean()), 2),
            "over_threshold_fp": int(np.sum((~gt_ge) & pred_ge)),
            "under_threshold_fn": int(np.sum(gt_ge & (~pred_ge))),
            "near_boundary_pm5deg_n": int(near.sum()),
            "near_boundary_pm5deg_flips": int(np.sum(flips & near)),
            "near_boundary_flip_rate_pct": round(100.0 * float(np.sum(flips & near) / max(1, int(near.sum()))), 2),
        }

    def tier_4(val: float) -> int:
        if val < 10.0:
            return 0
        if val < 20.0:
            return 1
        if val < 40.0:
            return 2
        return 3

    gt_tiers = [tier_4(v) for v in gt_arr]
    pred_tiers = [tier_4(v) for v in pred_arr]
    cm = [[0] * 4 for _ in range(4)]
    for g, p in zip(gt_tiers, pred_tiers):
        cm[g][p] += 1
    exact_tier = sum(g == p for g, p in zip(gt_tiers, pred_tiers))
    off_by_1 = sum(abs(g - p) == 1 for g, p in zip(gt_tiers, pred_tiers))
    off_by_2p = sum(abs(g - p) >= 2 for g, p in zip(gt_tiers, pred_tiers))

    gate_c_p95 = []
    for path in TAB2_GATE_C_FILES:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            gate_c_p95.append(round(float(data["file_to_result_runtime"]["all"]["p95_ms"]), 2))
    phase7f = json.loads(TAB2_PHASE7F_GATE.read_text(encoding="utf-8")) if TAB2_PHASE7F_GATE.is_file() else {}

    return {
        "model_sha256": sha256(TAB2_DEFAULT_ONNX.read_bytes()).hexdigest(),
        "holdout_n": len(rows),
        "overall": {
            "main_cobb_mae_deg": round(float(err_arr.mean()), 4),
            "main_cobb_median_ae_deg": round(float(np.median(err_arr)), 4),
            "main_cobb_rmse_deg": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
            "pt_cobb_mae_deg": round(float(np.mean([r["abs_err_pt"] for r in rows])), 4),
            "tl_cobb_mae_deg": round(float(np.mean([r["abs_err_tl"] for r in rows])), 4),
            "mean_nme": round(float(nme_arr.mean()), 6),
            "median_nme": round(float(np.median(nme_arr)), 6),
            "convexity_acc_vs_gt_landmarks_pct": round(100.0 * float(np.mean([r["convexity_correct"] for r in rows])), 2),
        },
        "nme_vs_cobb_error": {
            "pearson_r": round(pearson_r, 4),
            "spearman_rho": round(float(spearman_rho), 4) if spearman_rho is not None else None,
            "by_nme_quartile": nme_quartiles,
        },
        "error_by_gt_cobb_aafp_bands": _cobb_band_stats(
            rows, [("<10", -1e9, 10.0), ("10-20", 10.0, 20.0), ("20-40", 20.0, 40.0), (">=40", 40.0, 1e9)]
        ),
        "error_by_gt_cobb_legacy_bands": _cobb_band_stats(
            rows, [("<10", -1e9, 10.0), ("10-25", 10.0, 25.0), ("25-40", 25.0, 40.0), (">=40", 40.0, 1e9)]
        ),
        "threshold_tier_flips": boundary_flips,
        "four_tier_confusion_lt10_10_20_20_40_ge40": {
            "labels": ["<10", "10-20", "20-40", ">=40"],
            "matrix": cm,
            "exact_agreement_pct": round(100.0 * exact_tier / len(rows), 2),
            "off_by_1_tier_pct": round(100.0 * off_by_1 / len(rows), 2),
            "off_by_2plus_tier_pct": round(100.0 * off_by_2p / len(rows), 2),
        },
        "laptop_gate_c_p95_ms_3runs": gate_c_p95,
        "gate_c_budget_ms": 1000.0,
        "phase7f_geo_loss_decision": phase7f.get("decision"),
        "disclosures": [
            "Convexity accuracy (94.85%) compares predicted Cobb/CSVL apex direction against convexity derived from the 68 ground-truth landmarks, NOT independent clinical radiologist diagnosis.",
            "Gate C budget (p95 <= 1,000 ms/image) was locked in Phase 0 prior to laptop runtime measurements (650.61-863.91 ms across 3 runs).",
            "Main Cobb MAE (~6.94 deg) is substantial relative to the 10/20/40 deg AAFP milestones, which is why AI Cobb must NEVER hard-lock Tab 3.",
        ],
    }


def _macro_f1_from_confusion(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> np.ndarray:
    denom1 = 2.0 * tp + fp + fn
    f1_pos = np.where(denom1 > 0, (2.0 * tp) / np.maximum(denom1, 1.0), 0.0)
    denom0 = 2.0 * tn + fn + fp
    f1_neg = np.where(denom0 > 0, (2.0 * tn) / np.maximum(denom0, 1.0), 0.0)
    return 0.5 * (f1_pos + f1_neg)


def _paired_subject_bootstrap_f1(
    rows: list[dict[str, Any]],
    cand_col: str,
    base_col: str = "raw",
    n_boot: int = 1000,
    seed: int = 20261218,
) -> dict[str, Any]:
    subjects = sorted({str(r["person"]) for r in rows})
    p_idx = {p: i for i, p in enumerate(subjects)}
    s_idx = {s: i for i, s in enumerate(TAB3_SEEDS)}
    n_p, n_s = len(subjects), len(TAB3_SEEDS)
    # Precompute confusion counts [n_p, n_s, 4] for (tp, fp, fn, tn)
    cand_cm = np.zeros((n_p, n_s, 4), dtype=np.float64)
    base_cm = np.zeros((n_p, n_s, 4), dtype=np.float64)
    for r in rows:
        pi, si = p_idx[str(r["person"])], s_idx[int(r["seed"])]
        yt = int(r["correctness"])
        for cm_arr, yp in ((cand_cm, int(r[cand_col])), (base_cm, int(r[base_col]))):
            if yt == 1 and yp == 1:
                cm_arr[pi, si, 0] += 1
            elif yt == 0 and yp == 1:
                cm_arr[pi, si, 1] += 1
            elif yt == 1 and yp == 0:
                cm_arr[pi, si, 2] += 1
            else:
                cm_arr[pi, si, 3] += 1

    cand_all = cand_cm.sum(axis=0)
    base_all = base_cm.sum(axis=0)
    point = float(np.mean(
        _macro_f1_from_confusion(cand_all[:, 0], cand_all[:, 1], cand_all[:, 2], cand_all[:, 3])
        - _macro_f1_from_confusion(base_all[:, 0], base_all[:, 1], base_all[:, 2], base_all[:, 3])
    ))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    c_b = cand_cm[idx].sum(axis=1)
    b_b = base_cm[idx].sum(axis=1)
    diffs = np.mean(
        _macro_f1_from_confusion(c_b[:, :, 0], c_b[:, :, 1], c_b[:, :, 2], c_b[:, :, 3])
        - _macro_f1_from_confusion(b_b[:, :, 0], b_b[:, :, 1], b_b[:, :, 2], b_b[:, :, 3]),
        axis=1,
    )
    return {
        "n_subjects": n_p,
        "delta": round(point, 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
    }


def audit_tab3() -> dict[str, Any]:
    # 1. NB4 30 LOSO + 60 Cross-View per-exercise comparison.csv (Angle MAE, RMSE, Form Macro-F1, CI)
    nb4_table: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    with TAB3_NB4_CSV.open("r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            nb4_table[row["protocol"]][row["exercise"]][row["metric"]] = {
                "raw": round(float(row["raw"]), 4),
                "alpha_050": round(float(row["alpha_050"]), 4),
                "full": round(float(row["full"]), 4),
                "delta_050_minus_raw": round(float(row["delta_050_minus_raw"]), 4),
                "ci95": [round(float(row["paired_ci95_low"]), 4), round(float(row["paired_ci95_high"]), 4)],
            }

    # 2. FT-1 60 Cross-View outer predictions (zero subject leakage, 3 seeds)
    ft1_report = json.loads(TAB3_FT1_OUTER_REPORT.read_text(encoding="utf-8"))
    ft1_boot = json.loads(TAB3_FT1_OUTER_BOOT.read_text(encoding="utf-8"))
    pixel_outer = json.loads(TAB3_PIXEL_OUTER_ONCE.read_text(encoding="utf-8"))
    pred_rows = [json.loads(line) for line in TAB3_FT1_OUTER_PREDS.read_text(encoding="utf-8").splitlines() if line.strip()]

    methods = ("raw", "pixel_only", "integrated_mlp", "checkpoint_fallback")
    ex_names = {eid: meta["name"] for eid, meta in EXERCISE_META.items()}
    ft1_by_ex: dict[str, dict[str, Any]] = {}
    for scope in ("clean", "all"):
        ft1_by_ex[scope] = {}
        for direction in ("c17_to_c18", "c18_to_c17", "pooled"):
            d_rows = [
                r for r in pred_rows
                if (scope == "all" or not r["mocap_erroneous"])
                and (direction == "pooled" or r["direction"] == direction)
            ]
            ex_dict = {}
            for eid, ename in ex_names.items():
                e_rows = [r for r in d_rows if int(r["exercise_id"]) == eid]
                f1_means = {}
                for m in methods:
                    per_seed = [
                        f1_score(
                            [r["correctness"] for r in e_rows if int(r["seed"]) == s],
                            [r[m] for r in e_rows if int(r["seed"]) == s],
                            labels=[0, 1],
                            average="macro",
                            zero_division=0,
                        )
                        for s in TAB3_SEEDS
                    ]
                    f1_means[m] = round(float(np.mean(per_seed)), 4)
                boot_vs_raw = _paired_subject_bootstrap_f1(e_rows, "checkpoint_fallback", "raw")
                ex_dict[ename] = {
                    "n_rep_views_per_seed": len(e_rows) // 3,
                    "macro_f1": f1_means,
                    "ft1_minus_raw": boot_vs_raw,
                }
            ft1_by_ex[scope][direction] = ex_dict

    replay130 = json.loads(TAB3_REPLAY_130.read_text(encoding="utf-8"))
    return {
        "nb4_out_of_subject_30loso_60crossview": nb4_table,
        "ft1_cross_view_60folds_overall": {
            "c17_to_c18_clean": {
                k: round(float(v["mean"]), 4) if isinstance(v, dict) else v
                for k, v in ft1_report["results"]["c17_to_c18"]["clean"].items()
                if k != "counts"
            },
            "c18_to_c17_clean": {
                k: round(float(v["mean"]), 4) if isinstance(v, dict) else v
                for k, v in ft1_report["results"]["c18_to_c17"]["clean"].items()
                if k != "counts"
            },
            "pooled_clean": {
                k: round(float(v["mean"]), 4) if isinstance(v, dict) else v
                for k, v in ft1_report["results"]["pooled"]["clean"].items()
                if k != "counts"
            },
            "paired_bootstrap_ci95_clean": {
                dir_key: {
                    m_key: {
                        "delta": round(float(val["delta"]), 4),
                        "ci95": [round(float(x), 4) for x in val["ci95"]],
                    }
                    for m_key, val in ft1_boot[dir_key]["clean"].items()
                }
                for dir_key in ("c17_to_c18", "c18_to_c17", "pooled")
            },
            "pixel_outer_angle_mae_deg": {
                dir_key: {
                    "raw": round(float(pixel_outer["results"][dir_key]["parent"]["raw"]["mae_deg"]["mean"]), 4),
                    "nb4_alpha050": round(float(pixel_outer["results"][dir_key]["parent"]["cal"]["mae_deg"]["mean"]), 4),
                    "pixel_metric": round(float(pixel_outer["results"][dir_key]["pixel_metric"]["cal"]["mae_deg"]["mean"]), 4),
                }
                for dir_key in ("c17_to_c18", "c18_to_c17")
            },
            "ft1_checkpoint_per_exercise_angle_mae_status": "NOT_STORED_IN_FROZEN_OUTER_ARCHIVE (outer_predictions.jsonl records binary correctness; angle MAE breakdown is stored in NB4 comparison.csv)",
        },
        "ft1_cross_view_60folds_per_exercise": ft1_by_ex,
        "deployment_refit_runtime_replay_130views_NOT_GENERALIZATION": {
            "counts_clean_filtered": {
                "gt_clean": 2114,
                "native_30fps_pred": replay130.get("cadences", {}).get("native_30fps", {}).get("clean", {}).get("overall", {}).get("quality_filtered", {}).get("Pred_reps"),
                "paced_34ms_pred": replay130.get("cadences", {}).get("paced_34ms", {}).get("clean", {}).get("overall", {}).get("quality_filtered", {}).get("Pred_reps"),
                "paced_55ms_pred": replay130.get("cadences", {}).get("paced_55ms", {}).get("clean", {}).get("overall", {}).get("quality_filtered", {}).get("Pred_reps"),
                "native_count_mae": round(float(replay130["cadences"]["native_30fps"]["clean"]["overall"]["quality_filtered"]["MAE"]), 4),
                "paced_34ms_count_mae": round(float(replay130["cadences"]["paced_34ms"]["clean"]["overall"]["quality_filtered"]["MAE"]), 4),
                "paced_55ms_count_mae": round(float(replay130["cadences"]["paced_55ms"]["clean"]["overall"]["quality_filtered"]["MAE"]), 4),
            },
            "note": "Uses full-cohort deployment refit (all 10 participants seen); verifies cross-cadence runtime parity, NOT generalization.",
            "squats_live_10_of_10": "Single local author run (solo n = 1); not statistical evidence.",
        },
        "disclosures": [
            "60 grouped Cross-View outer folds and 30 LOSO folds enforce strict subject exclusion per fit, whereas the 130-view deployment replay uses weights fit on all 10 participants.",
            "In Cross-View c17->c18, paired subject bootstrap 95% CI includes 0 (e.g., pixel_only clean vs raw [-0.0266, +0.0594]; FT-1 vs integrated_mlp [-0.0070, +0.0318]), so calibration benefit in c17->c18 is NOT yet statistically proven.",
            "Squats raw 2D angle MAE is 26.30 deg overall (34.14 deg c18->c17) with Cross-View Form Macro-F1 clean dropping under NB4 alpha=0.50 (0.3395 -> 0.3190); demo guidance highlights exercises whose out-of-subject F1 and calibration stability are strongest.",
            "Phase 7d/7e/7f negative/hold findings are consistent with FSM threshold and 2D projection bottlenecks, rather than establishing causal proof.",
        ],
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    t1 = payload["tab1"]
    t2 = payload["tab2"]
    t3 = payload["tab3"]
    d1 = t1["deployed_onnx_test_metrics_at_T1"]
    nb4 = t3["nb4_out_of_subject_30loso_60crossview"]
    ft1_ex = t3["ft1_cross_view_60folds_per_exercise"]["clean"]["pooled"]

    lines = [
        "# PoseBalance — Step 0 Scientific Claims & Error Breakdown Audit (0-GPU)",
        "",
        "## 1. Executive Separation: Verified vs Overclaimed",
        "- **Chắc chắn đã kiểm chứng:** Ba mô hình ONNX đang chạy đồng thời trên CPU laptop (`ST-GCN-lite`, `HRNet-W18 FP32`, `FT-1 Residual MLP`), split đã audit không trùng lặp, Gate C (`p95 <= 1,000 ms/image` khóa trước đo ở Phase 0: `650.61–863.91 ms` trên 3/3 lượt), TTA dispersion + MC uncertainty trên 97 ảnh AASCE, và 60 grouped Cross-View + 30 LOSO folds trên `REHAB24-6` không rò rỉ người.",
        "- **Cần sửa cách nói (bắt buộc trước hội đồng):**",
        f"  1. **Tab 1:** Mốc `0.2392` là constant-Positive majority floor (rất thấp). Kết quả `0.5057` là **chỉ 1 seed (seed 43)**; con số 3-seed đại diện phải là **`{t1['three_seed_summary']['headline_must_report']}`**. `ECE-15 = {d1['ece_15']:.4f}` ở `T = {d1['temperature']}` cho thấy xác suất chưa được hiệu chỉnh (temperature scaling `T = {d1['fitted_val_temperature_held']}` bị HOLD vì prior shift). `TEST_SET (n=749)` đã được dùng trong chẩn đoán prior-shift/calibration trước đây và lệch prior (`{t1['splits']['test_positive_pct']}% Positive`) so với thực tế học đường.",
        f"  2. **Tab 2:** `Main Cobb MAE = {t2['overall']['main_cobb_mae_deg']}°` là đáng kể so với các mốc quyết định `10° / 20° / 40°`. Độ chính xác hướng lồi `{t2['overall']['convexity_acc_vs_gt_landmarks_pct']}%` được đối chiếu với hướng suy ra từ **68 landmark GT**, chưa phải nhãn bác sĩ X-quang độc lập.",
        "  3. **Tab 3:** Replay `130 view` dùng mô hình full-cohort `deployment_refit` (đã fit cả 10 người) nên chỉ chứng minh ổn định runtime/cadence (~0.25–0.5 rep Count MAE ở 34/55 ms; `PM_008` `29→28` giảm 1 rep giả), **không** chứng minh tổng quát hóa; `Squats live 10/10` là 1 lần chạy cá nhân (`solo n = 1`). Ở đánh giá ngoài người `c17→c18`, **CI 95% ghép cặp theo người chứa 0** nên **chưa chứng minh lợi ích hiệu chỉnh** ở chiều này.",
        "  4. **Guardrail Cobb:** Đã gỡ khóa cứng & cảnh báo đỏ dựa trên AI Cobb (`~6.94°` MAE so với ngưỡng `40°`; các ngưỡng AAFP `10° / 20° / 40°` là mốc chuyển khám), thay bằng **khuyến nghị chuyển khám trung tính kèm ước lượng ± độ bất định và xác nhận đã đọc** (`CHEST_INCOMPLETE` vẫn chặn chuyển tiếp chưa đủ toàn trục).",
        "",
        "## 2. Tab 1 (`Scoliosis1K-Pose`) — 3-Seed + Screening ROC Metrics",
        f"- **3-Seed `ST-GCN-lite` Macro-F1 (seeds {t1['three_seed_summary']['seeds']}):** `{t1['three_seed_summary']['per_seed_macro_f1']}` → **`{t1['three_seed_summary']['headline_must_report']}`** (Deployed `tab1_gait.onnx` SHA `{t1['onnx_sha256'][:12]}...` = seed 43: `{t1['deployed_seed_macro_f1']:.4f}`).",
        f"- **Majority Constant Floor (`always Positive`):** Acc `{t1['majority_test_baseline']['accuracy']:.4f}`, Macro-F1 `{t1['majority_test_baseline']['macro_f1']:.4f}`.",
        f"- **Deployed ONNX (`T = {d1['temperature']}`) trên `TEST_SET (n={t1['splits']['test_n']})`:** NLL `{d1['nll']}`, Brier `{d1['brier_score']}`, ECE-10 `{d1['ece_10']}`, ECE-15 `{d1['ece_15']}`, Macro OvR AUROC `{d1['auroc_macro_ovr']}`.",
        f"- **Chỉ số sàng lọc `Positive-vs-Rest`:**",
        f"  - **AUROC (Positive vs Rest):** **`{d1['auroc_positive_vs_rest']}`** (OvR từng lớp: Negative `{d1['auroc_ovr_per_class']['negative']}`, Neutral `{d1['auroc_ovr_per_class']['neutral']}`, Positive `{d1['auroc_ovr_per_class']['positive']}`).",
        f"  - **Argmax (`T=1.0`) Positive vs Rest:** Sensitivity `{d1['argmax_positive_vs_rest']['sensitivity']}`, Specificity `{d1['argmax_positive_vs_rest']['specificity']}`, PPV `{d1['argmax_positive_vs_rest']['ppv']}`.",
    ]
    for srow in d1["positive_vs_rest_sensitivity_at_fixed_spec"]:
        lines.append(
            f"  - **Sensitivity @ Specificity ≥ {int(srow['target_specificity']*100)}%:** Sensitivity **`{srow['sensitivity']}`** tại Specificity `{srow['achieved_specificity']}` (PPV `{srow['ppv']}`, threshold `{srow['threshold']}`)."
        )

    lines.extend([
        "",
        "## 3. Tab 2 (`AASCE`, 97 Holdout) — NME, Per-Band MAE & Decision Tier-Flips",
        f"- **Tổng thể (`n=97`, CLAHE ON):** Main Cobb MAE `{t2['overall']['main_cobb_mae_deg']}°` (Median AE `{t2['overall']['main_cobb_median_ae_deg']}°`, RMSE `{t2['overall']['main_cobb_rmse_deg']}°`), PT MAE `{t2['overall']['pt_cobb_mae_deg']}°`, TL MAE `{t2['overall']['tl_cobb_mae_deg']}°`, Mean NME `{t2['overall']['mean_nme']}`, Convexity vs 68-LM GT `{t2['overall']['convexity_acc_vs_gt_landmarks_pct']}%`.",
        f"- **Tương quan NME ↔ Sai số Cobb chính:** Spearman ρ = `{t2['nme_vs_cobb_error']['spearman_rho']}`, Pearson r = `{t2['nme_vs_cobb_error']['pearson_r']}`.",
        "",
        "| Dải Cobb GT (AAFP) | n | Main Cobb MAE (°) | Median AE (°) | Bias Pred−GT (°) | Max AE (°) | Mean NME |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for b in t2["error_by_gt_cobb_aafp_bands"]:
        lines.append(f"| {b['band']} | {b['n']} | {b['mae_deg']} | {b['median_ae_deg']} | {b['bias_deg']} | {b['max_ae_deg']} | {b['mean_nme']} |")

    lines.extend([
        "",
        "| Mốc quyết định AAFP | Flip / 97 | Flip Rate | Vượt ngưỡng (FP) | Hụt ngưỡng (FN) | Flip trong vùng ±5° quanh mốc |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for thr in ("threshold_10deg", "threshold_20deg", "threshold_40deg"):
        fl = t2["threshold_tier_flips"][thr]
        lines.append(
            f"| {thr.replace('threshold_', '').replace('deg', '°')} | {fl['flipped_count']}/{fl['total']} | {fl['flip_rate_pct']}% | {fl['over_threshold_fp']} | {fl['under_threshold_fn']} | {fl['near_boundary_pm5deg_flips']}/{fl['near_boundary_pm5deg_n']} ({fl['near_boundary_flip_rate_pct']}%) |"
        )
    cm_info = t2["four_tier_confusion_lt10_10_20_20_40_ge40"]
    lines.append(f"- **4-Tier Agreement (`<10 / 10–20 / 20–40 / ≥40°`):** Exact `{cm_info['exact_agreement_pct']}%`, lệch 1 bậc `{cm_info['off_by_1_tier_pct']}%`, lệch ≥2 bậc `{cm_info['off_by_2plus_tier_pct']}%`.")

    lines.extend([
        "",
        "## 4. Tab 3 (`REHAB24-6`) — Out-of-Subject (60 Cross-View / 30 LOSO, 3 Seeds) vs Deployment Replay",
        "- **NB4 Out-of-Subject (`results/2026-12-13/nb4_13_12/comparison.csv`):**",
        "  - `LOSO` Overall: Angle MAE `18.14° → 11.65°` (`α=0.50`) / `9.30°` (`full`), Form Macro-F1 clean `0.4983 → 0.5187` (`CI [-0.0026, +0.0372]`).",
        "  - `Cross-View` Overall: Angle MAE `18.14° → 17.03°` (`α=0.50`), Form Macro-F1 clean `0.4983 → 0.4794` (`CI [-0.0387, -0.0005]`).",
        f"  - `Squats` Angle MAE thô = **`{nb4['cross_view']['Squats']['mae_deg']['raw']:.2f}°`** (tới `{nb4['c18_to_c17']['Squats']['mae_deg']['raw']:.2f}°` ở `c18→c17`); ở LOSO giảm còn `15.56°` (`F1 clean 0.3395 → 0.5042`), nhưng sang Cross-View vẫn `24.96°` (`F1 clean 0.3395 → 0.3190`).",
        "- **FT-1 Out-of-Subject (`60` grouped Cross-View folds, 3 seeds, zero subject leakage) theo từng bài (Pooled Clean Form Macro-F1):**",
        "",
        "| Bài tập | Raw F1 | Pixel-Only F1 | Integrated MLP F1 | FT-1 (3-ckpt) F1 | Δ (FT-1 − Raw) [95% CI] | NB4 Raw Angle MAE (X-View) | NB4 α=0.50 Angle MAE (LOSO / X-View) |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for eid in sorted(EXERCISE_META):
        ename = EXERCISE_META[eid]["name"]
        row = ft1_ex[ename]
        f1s = row["macro_f1"]
        ci = row["ft1_minus_raw"]
        mae_raw = nb4["cross_view"][ename]["mae_deg"]["raw"]
        mae_loso = nb4["loso"][ename]["mae_deg"]["alpha_050"]
        mae_xv = nb4["cross_view"][ename]["mae_deg"]["alpha_050"]
        lines.append(
            f"| {ename} | {f1s['raw']:.4f} | {f1s['pixel_only']:.4f} | {f1s['integrated_mlp']:.4f} | {f1s['checkpoint_fallback']:.4f} | {ci['delta']:+.4f} [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}] | {mae_raw:.2f}° | {mae_loso:.2f}° / {mae_xv:.2f}° |"
        )
    ft1_all = t3["ft1_cross_view_60folds_overall"]
    lines.extend([
        f"- **FT-1 Tổng gộp Outer Clean F1:** `c17→c18` `{ft1_all['c17_to_c18_clean']['raw']:.4f} → {ft1_all['c17_to_c18_clean']['checkpoint_fallback']:.4f}` (vs `integrated_mlp` CI chứa `0`: `{ft1_all['paired_bootstrap_ci95_clean']['c17_to_c18']['integrated_mlp']['ci95']}` → **chưa chứng minh lợi ích hiệu chỉnh ở c17→c18**); `c18→c17` `{ft1_all['c18_to_c17_clean']['raw']:.4f} → {ft1_all['c18_to_c17_clean']['checkpoint_fallback']:.4f}`; Pooled `{ft1_all['pooled_clean']['raw']:.4f} → {ft1_all['pooled_clean']['checkpoint_fallback']:.4f}`.",
        f"- **Lưu ý ngoại lệ Angle MAE & Chọn bài demo:** `outer_predictions.jsonl` chỉ lưu đúng/sai theo rep; FT-1 Angle MAE theo bài tập không có trong archive outer (`NOT_STORED_IN_FROZEN_OUTER_ARCHIVE`). Trên 60 fold Cross-View ngoài người, các bài có độ ổn định Form F1 tốt nhất với FT-1 là **Leg Abduction** (`0.5029 → 0.5925`), **Arm V-W** (`0.5522 → 0.5708`), **Arm Abduction** (`0.5588`), và **Squats** (`0.3395 → 0.5062`, dù raw MAE góc NB4 là `26.30°` vẫn lớn); trong khi **Leg Lunge** (`0.5217 → 0.4748`) bị giảm F1 sau hiệu chỉnh và **Elevated Push-ups** (`0.3425`) còn thấp. Các kết quả 7d/7e là **phù hợp với** nút thắt góc nhìn 2D/ngưỡng FSM, chưa chứng minh nguyên nhân tuyệt đối.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema": "Step0ScientificClaimsAudit",
        "generated_by": "scripts/audit_step0_claims_table.py",
        "tab1": audit_tab1(),
        "tab2": audit_tab2(),
        "tab3": audit_tab3(),
    }
    json_path = args.out_dir / "claims_audit.json"
    md_path = args.out_dir / "claims_table.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    print(f"Tab1 3-seed: {payload['tab1']['three_seed_summary']['headline_must_report']} | AUROC Pos-vs-Rest: {payload['tab1']['deployed_onnx_test_metrics_at_T1']['auroc_positive_vs_rest']}")
    print(f"Tab2 97-holdout MAE: {payload['tab2']['overall']['main_cobb_mae_deg']} deg | NME-Err rho: {payload['tab2']['nme_vs_cobb_error']['spearman_rho']}")
    print(f"Tab3 FT1 Pooled Clean: {payload['tab3']['ft1_cross_view_60folds_overall']['pooled_clean']}")


if __name__ == "__main__":
    main()
