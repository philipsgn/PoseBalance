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
from scripts.audit_tab2_solver_cv384 import run_cv384_solver_audit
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


def _ppv_at_prevalence(sens: float, spec: float, prev: float) -> float:
    num = sens * prev
    den = num + (1.0 - spec) * (1.0 - prev)
    return round(float(num / den), 4) if den > 0.0 else 0.0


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

    argmax_sens = float(tp_arg / max(1, tp_arg + fn_arg))
    argmax_spec = float(tn_arg / max(1, tn_arg + fp_arg))
    op_spec80 = _sensitivity_at_target_specificity(pos_bin, pos_scores, 0.80)
    op_spec90 = _sensitivity_at_target_specificity(pos_bin, pos_scores, 0.90)
    auroc_pos_vs_rest = round(float(roc_auc_score(pos_bin, pos_scores)), 4)
    auroc_per_class = {
        cname: round(float(roc_auc_score((ty == i).astype(np.int64), probs[:, i])), 4)
        for i, cname in enumerate(TAB1_CLASSES)
    }
    test_prev = float(test_counts["positive"] / len(ty))
    hyp_prevalences = (
        ("2% (giả định)", 0.02),
        ("3% (giả định)", 0.03),
        ("5% (giả định)", 0.05),
        ("10% (giả định)", 0.10),
        (f"{test_prev*100:.2f}% (TEST_SET)", test_prev),
    )
    hyp_ppv_rows = []
    for plabel, pval in hyp_prevalences:
        hyp_ppv_rows.append({
            "prevalence_label": plabel,
            "prevalence": round(pval, 4),
            "argmax_t1_ppv": _ppv_at_prevalence(argmax_sens, argmax_spec, pval),
            "spec80_ppv": _ppv_at_prevalence(float(op_spec80["sensitivity"]), float(op_spec80["achieved_specificity"]), pval),
            "spec90_ppv": _ppv_at_prevalence(float(op_spec90["sensitivity"]), float(op_spec90["achieved_specificity"]), pval),
        })

    cal_rep = json.loads(TAB1_CAL_REPORT.read_text(encoding="utf-8")) if TAB1_CAL_REPORT.is_file() else {}
    return {
        "onnx_sha256": onnx_sha,
        "headline_metric": {
            "name": "AUROC Positive-vs-Rest",
            "value": auroc_pos_vs_rest,
            "neutral_ovr_auroc": auroc_per_class["neutral"],
            "three_class_claim_status": "DO_NOT_CLAIM_3CLASS (Neutral OvR AUROC = 0.4914, chance level)",
        },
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
            "auroc_positive_vs_rest": auroc_pos_vs_rest,
            "auroc_ovr_per_class": auroc_per_class,
            "argmax_positive_vs_rest": {
                "sensitivity": round(argmax_sens, 4),
                "specificity": round(argmax_spec, 4),
                "ppv": round(float(tp_arg / max(1, tp_arg + fp_arg)), 4),
                "tp": tp_arg,
                "fp": fp_arg,
                "fn": fn_arg,
                "tn": tn_arg,
            },
            "positive_vs_rest_sensitivity_at_fixed_spec": [op_spec80, op_spec90],
            "hypothetical_prevalence_ppv_illustrative_only": {
                "disclaimer": "Assumed screening prevalence examples computed via Bayes rule from test Sensitivity/Specificity; NOT real-world field measurements.",
                "rows": hyp_ppv_rows,
            },
            "calibration_note": cal_rep.get("gate_status"),
        },
        "disclosures": [
            "Headline screening claim MUST use binary Positive-vs-Rest AUROC (0.8134); DO NOT claim 3-class classification because Neutral OvR AUROC = 0.4914 (~random chance).",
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
        true_ang = true_cobb["cobb_angles_deg"]
        pred_main = float(ang["main_thoracic"])
        solver_gt_main = float(true_ang["main_thoracic"])
        solver_gt_pt = float(true_ang["proximal_thoracic"])
        solver_gt_tl = float(true_ang["thoracolumbar_lumbar"])
        rows.append({
            "filename": str(fname),
            "gt_main": gt_main,
            "pred_main": pred_main,
            "solver_gt_main": solver_gt_main,
            "abs_err_main": abs(pred_main - gt_main),
            "signed_err_main": pred_main - gt_main,
            "solver_err_main": solver_gt_main - gt_main,
            "abs_solver_err_main": abs(solver_gt_main - gt_main),
            "lm_err_main": pred_main - solver_gt_main,
            "abs_lm_err_main": abs(pred_main - solver_gt_main),
            "abs_err_pt": abs(float(ang["proximal_thoracic"]) - gt_pt),
            "abs_err_tl": abs(float(ang["thoracolumbar_lumbar"]) - gt_tl),
            "abs_solver_err_pt": abs(solver_gt_pt - gt_pt),
            "abs_solver_err_tl": abs(solver_gt_tl - gt_tl),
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
    solver_err_arr = np.array([r["solver_err_main"] for r in rows], dtype=np.float64)
    abs_solver_err_arr = np.array([r["abs_solver_err_main"] for r in rows], dtype=np.float64)
    lm_err_arr = np.array([r["lm_err_main"] for r in rows], dtype=np.float64)
    abs_lm_err_arr = np.array([r["abs_lm_err_main"] for r in rows], dtype=np.float64)
    band_10_20_rows = sorted([r for r in rows if 10.0 <= r["gt_main"] < 20.0], key=lambda x: x["filename"])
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
        "error_percentiles_deg": {
            "p50": round(float(np.percentile(err_arr, 50)), 4),
            "p75": round(float(np.percentile(err_arr, 75)), 4),
            "p90": round(float(np.percentile(err_arr, 90)), 4),
            "p95": round(float(np.percentile(err_arr, 95)), 4),
        },
        "solver_on_gt_audit": {
            "main_mae_deg": round(float(abs_solver_err_arr.mean()), 4),
            "main_p50_deg": round(float(np.percentile(abs_solver_err_arr, 50)), 4),
            "main_p90_deg": round(float(np.percentile(abs_solver_err_arr, 90)), 4),
            "main_bias_deg": round(float(solver_err_arr.mean()), 4),
            "main_max_abs_err_deg": round(float(abs_solver_err_arr.max()), 4),
            "pt_mae_deg": round(float(np.mean([r["abs_solver_err_pt"] for r in rows])), 4),
            "tl_mae_deg": round(float(np.mean([r["abs_solver_err_tl"] for r in rows])), 4),
        },
        "landmark_delta_audit": {
            "main_mae_deg": round(float(abs_lm_err_arr.mean()), 4),
            "main_bias_deg": round(float(lm_err_arr.mean()), 4),
        },
        "band_10_20_attribution": {
            "n": len(band_10_20_rows),
            "total_mae_deg": round(float(np.mean([r["abs_err_main"] for r in band_10_20_rows])), 4),
            "total_bias_deg": round(float(np.mean([r["signed_err_main"] for r in band_10_20_rows])), 4),
            "solver_on_gt_mae_deg": round(float(np.mean([r["abs_solver_err_main"] for r in band_10_20_rows])), 4),
            "solver_on_gt_bias_deg": round(float(np.mean([r["solver_err_main"] for r in band_10_20_rows])), 4),
            "landmark_delta_mae_deg": round(float(np.mean([r["abs_lm_err_main"] for r in band_10_20_rows])), 4),
            "landmark_delta_bias_deg": round(float(np.mean([r["lm_err_main"] for r in band_10_20_rows])), 4),
            "attribution_summary": "Solver error on GT landmarks in 10-20 deg band is ~0.0021 deg MAE (+0.0011 deg bias); ~100% of the +17.3339 deg positive bias originates from HRNet-W18 landmark localization error (+17.3329 deg), NOT cobb_solver.py.",
            "cases": [
                {
                    "filename": r["filename"],
                    "gt_main": round(r["gt_main"], 2),
                    "solver_gt_main": round(r["solver_gt_main"], 2),
                    "solver_err_main": round(r["solver_err_main"], 4),
                    "pred_main": round(r["pred_main"], 2),
                    "lm_err_main": round(r["lm_err_main"], 2),
                    "total_err_main": round(r["signed_err_main"], 2),
                    "nme": round(r["nme"], 6),
                }
                for r in band_10_20_rows
            ],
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
        "three_tier_off_by_2_or_more_count": off_by_2p,
        "four_tier_confusion_lt10_10_20_20_40_ge40": {
            "labels": ["<10", "10-20", "20-40", ">=40"],
            "matrix": cm,
            "exact_agreement_count": exact_tier,
            "off_by_1_tier_count": off_by_1,
            "off_by_2plus_tier_count": off_by_2p,
            "exact_agreement_pct": round(100.0 * exact_tier / len(rows), 2),
            "off_by_1_tier_pct": round(100.0 * off_by_1 / len(rows), 2),
            "off_by_2plus_tier_pct": round(100.0 * off_by_2p / len(rows), 2),
        },
        "cv384_solver_noise_simulation": run_cv384_solver_audit(),
        "laptop_gate_c_p95_ms_3runs": gate_c_p95,
        "gate_c_budget_ms": 1000.0,
        "phase7f_geo_loss_decision": phase7f.get("decision"),
        "disclosures": [
            "Convexity accuracy (94.85%) compares predicted Cobb/CSVL apex direction against convexity derived from the 68 ground-truth landmarks, NOT independent clinical radiologist diagnosis.",
            "Gate C budget (p95 <= 1,000 ms/image) was locked in Phase 0 prior to laptop runtime measurements (650.61-863.91 ms across 3 runs).",
            "End-to-end error distribution on 97 holdout scans is p50=3.72 deg, p90=14.15 deg (off-by-1 tier 30/97, off-by-2+ tiers 2/97). Do NOT display +/- 6.94 deg as a confidence interval in UI/PDF.",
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

    # Compute majority-class baseline and 3-seed random label-permutation chance baseline per exercise and overall (clean reps)
    clean_seed42 = [r for r in pred_rows if not r["mocap_erroneous"] and int(r["seed"]) == TAB3_SEEDS[0]]

    def _chance_and_maj(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        y = np.asarray([int(r["correctness"]) for r in sub_rows], dtype=np.int64)
        maj_cls = int(np.bincount(y).argmax())
        maj_f1 = float(f1_score(y, np.full_like(y, maj_cls), labels=[0, 1], average="macro", zero_division=0))
        perm_f1s = [
            float(f1_score(y, np.random.default_rng(sd).permutation(y), labels=[0, 1], average="macro", zero_division=0))
            for sd in TAB3_SEEDS
        ]
        return {
            "n_rep_views": int(len(y)),
            "positive_rate": round(float(y.mean()), 4),
            "majority_class": maj_cls,
            "majority_macro_f1": round(maj_f1, 4),
            "random_perm_3seed_f1s": [round(x, 4) for x in perm_f1s],
            "random_perm_mean_f1": round(float(np.mean(perm_f1s)), 4),
            "random_perm_sd_f1": round(float(np.std(perm_f1s, ddof=1)), 4),
        }

    chance_by_ex = {
        ename: _chance_and_maj([r for r in clean_seed42 if int(r["exercise_id"]) == eid])
        for eid, ename in ex_names.items()
    }
    chance_overall = _chance_and_maj(clean_seed42)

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
        "chance_and_majority_baselines_clean": {
            "overall": chance_overall,
            "by_exercise": chance_by_ex,
            "interpretation_note": (
                "Because REHAB24-6 clean labels are near-balanced (52.79% correct), random label permutation yields Macro-F1 ~0.5084 "
                "(while always-majority yields 0.3455). Raw (0.4983) and FT-1 (0.5432) MUST be judged relative to chance (~0.5084), not only vs raw."
            ),
        },
        "demo_selection_policy": {
            "primary_demo_exercises": ["Squats", "Leg Abduction"],
            "excluded_from_primary_demo": ["Leg Lunge"],
            "selection_optimism_disclosure": (
                "Ước lượng lạc quan (post-hoc selection optimism): Squats (0.3395 -> 0.5062) and Leg Abduction (0.5029 -> 0.5925) "
                "were selected AFTER observing the 60-fold results rather than pre-specified independently."
            ),
            "no_difference_detected_exercises": {
                "Arm V-W": "0.5522 -> 0.5708 (+0.0186, 95% CI [-0.0103, +0.0455]) — chưa phát hiện khác biệt.",
                "Arm Abduction": "0.5587 -> 0.5588 (+0.0002, 95% CI [-0.0472, +0.0377]) — chưa phát hiện khác biệt.",
            },
            "multiple_comparisons_note": "Per-exercise 95% CIs are unadjusted for multiple comparisons (6 exercises) and should be interpreted cautiously.",
            "squats_angle_mae_caveat": "Do NOT claim FT-1 improves Squat angle accuracy: raw NB4 Cross-View Squat Angle MAE is 26.30 deg (34.14 deg c18->c17) and per-exercise FT-1 Angle MAE is NOT stored in the frozen outer archive.",
        },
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
            "Primary demo exercises (Squats, Leg Abduction) are chosen by Pooled Clean Form F1; Leg Lunge (-0.0469) is NOT used as primary demo. Per-exercise CIs are unadjusted for multiple comparisons, and do NOT claim FT-1 improves Squat angle MAE (raw 26.30 deg; FT-1 per-exercise Angle MAE is NOT_STORED_IN_FROZEN_OUTER_ARCHIVE).",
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
        f"  1. **Tab 1:** Chỉ số headline sàng lọc là **`Positive-vs-Rest AUROC = {d1['auroc_positive_vs_rest']}`**; lớp **`Neutral` OvR AUROC = `{d1['auroc_ovr_per_class']['neutral']}` (~ngẫu nhiên)** nên **KHÔNG tuyên bố phân loại 3 lớp** (`Negative / Neutral / Positive`). Mốc `0.2392` chỉ là constant-Positive majority floor; `0.5057` là chỉ 1 seed (seed 43), con số 3-seed là **`{t1['three_seed_summary']['headline_must_report']}`**. `ECE-15 = {d1['ece_15']:.4f}` ở `T = {d1['temperature']}` (`T = {d1['fitted_val_temperature_held']}` bị HOLD vì prior shift); `TEST_SET (n=749)` từng dùng cho chẩn đoán trước & lệch prior (`{t1['splits']['test_positive_pct']}% Positive`).",
        f"  2. **Tab 2:** Solver Cobb chạy trên **landmark GT** (`n=97`) chỉ sai **`{t2['solver_on_gt_audit']['main_mae_deg']}°` MAE** (`max {t2['solver_on_gt_audit']['main_max_abs_err_deg']}°`), chứng minh `cobb_solver.py` không sai; toàn bộ bias `+17.3339°` ở dải `10–20°` (`n=13`) đến từ sai số định vị landmark HRNet-W18 (`{t2['band_10_20_attribution']['landmark_delta_bias_deg']:+.4f}°`). Sai số tổng (`{t2['overall']['main_cobb_mae_deg']}°` MAE, `p90 |AE| = {t2['error_percentiles_deg']['p90']}°`) đáng kể so với mốc `10° / 20° / 40°`, và convexity `{t2['overall']['convexity_acc_vs_gt_landmarks_pct']}%` so với 68-landmark GT chứ chưa phải bác sĩ X-quang.",
        "  3. **Tab 3:** Trên nhãn Form gần cân bằng (`52.79%` đúng), baseline hoán vị ngẫu nhiên 3 seed đạt `0.5084` (`majority 0.3455`); vì vậy **raw `0.4983` và FT-1 `0.5432` phải so với chance (`~0.5084`), không chỉ so với raw**. Replay `130 view` dùng full-cohort `deployment_refit` (đã fit cả 10 người) nên chỉ chứng minh ổn định runtime/cadence, **không** chứng minh tổng quát hóa; `Squats live 10/10` là `solo n = 1`; ở `c17→c18`, **CI 95% chứa 0** (`chưa chứng minh lợi ích hiệu chỉnh`). **Squats/Leg Abduction** được chọn sau khi xem kết quả → **ước lượng lạc quan**; **Arm V-W/Arm Abduction** ghi **chưa phát hiện khác biệt**; **không nói FT-1 cải thiện góc Squat**.",
        f"  4. **Guardrail Cobb:** Đã gỡ khóa cứng & cảnh báo đỏ dựa trên AI Cobb (`10° / 20° / 40°` AAFP là mốc chuyển khám); UI/PDF **không** dùng `\"± 6,94°\"` như khoảng tin cậy mà nêu phân vị lỗi **`p90 |AE| = {t2['error_percentiles_deg']['p90']}°`** và cảnh báo **`có thể lệch một bậc AAFP; lệch >= 2 bậc {t2['four_tier_confusion_lt10_10_20_20_40_ge40']['off_by_2plus_tier_count']}/97 ca`**, kèm xác nhận đã đọc (`CHEST_INCOMPLETE` vẫn chặn).",
        "",
        "## 2. Tab 1 (`Scoliosis1K-Pose`) — Positive-vs-Rest Headline & Hypothetical PPV",
        f"- **Headline Sàng lọc (Binary `Positive-vs-Rest`):** **AUROC = `{d1['auroc_positive_vs_rest']}`** · **KHÔNG claim phân loại 3 lớp** vì **Neutral OvR AUROC = `{d1['auroc_ovr_per_class']['neutral']}` (~ngẫu nhiên)** (Negative OvR `{d1['auroc_ovr_per_class']['negative']}`).",
        f"- **Chỉ số 3-lớp tham khảo (secondary):** 3-Seed `ST-GCN-lite` Macro-F1 (seeds `{t1['three_seed_summary']['seeds']}`): `{t1['three_seed_summary']['per_seed_macro_f1']}` → **`{t1['three_seed_summary']['headline_must_report']}`** (Deployed `tab1_gait.onnx` SHA `{t1['onnx_sha256'][:12]}...` = seed 43: `{t1['deployed_seed_macro_f1']:.4f}`; majority constant-Positive floor: Acc `{t1['majority_test_baseline']['accuracy']:.4f}`, Macro-F1 `{t1['majority_test_baseline']['macro_f1']:.4f}`).",
        f"- **Deployed ONNX (`T = {d1['temperature']}`) trên `TEST_SET (n={t1['splits']['test_n']})`:** NLL `{d1['nll']}`, Brier `{d1['brier_score']}`, ECE-10 `{d1['ece_10']}`, ECE-15 `{d1['ece_15']}`, Macro OvR AUROC `{d1['auroc_macro_ovr']}`.",
        f"- **Argmax (`T=1.0`) Positive vs Rest:** Sensitivity `{d1['argmax_positive_vs_rest']['sensitivity']}`, Specificity `{d1['argmax_positive_vs_rest']['specificity']}`, PPV trên test (`55.94% Positive`) `{d1['argmax_positive_vs_rest']['ppv']}`.",
    ]
    for srow in d1["positive_vs_rest_sensitivity_at_fixed_spec"]:
        lines.append(
            f"- **Sensitivity @ Specificity ≥ {int(srow['target_specificity']*100)}%:** Sensitivity **`{srow['sensitivity']}`** tại Specificity `{srow['achieved_specificity']}` (PPV trên test `{srow['ppv']}`, threshold `{srow['threshold']}`)."
        )
    lines.extend([
        "",
        "### Ví dụ PPV theo tỷ lệ mắc giả định (CHỈ LÀ GIẢ ĐỊNH minh họa, KHÔNG phải số đo thực địa)",
        "| Tỷ lệ mắc giả định (`Positive` prevalence) | PPV @ Argmax (`T=1.0`, Sens 0.6253 / Spec 0.8242) | PPV @ Spec ≥ 80% (Sens 0.6611 / Spec 0.8030) | PPV @ Spec ≥ 90% (Sens 0.4200 / Spec 0.9030) |",
        "|---|---:|---:|---:|",
    ])
    for pr in d1["hypothetical_prevalence_ppv_illustrative_only"]["rows"]:
        lines.append(f"| {pr['prevalence_label']} | {pr['argmax_t1_ppv']:.4f} | {pr['spec80_ppv']:.4f} | {pr['spec90_ppv']:.4f} |")

    sgt = t2["solver_on_gt_audit"]
    lda = t2["landmark_delta_audit"]
    pcts = t2["error_percentiles_deg"]
    b10 = t2["band_10_20_attribution"]
    lines.extend([
        "",
        "## 3. Tab 2 (`AASCE`, 97 Holdout) — Solver-on-GT vs Landmark Error & Tier-Flips",
        f"- **Tổng thể end-to-end (`n=97`, CLAHE ON):** Main Cobb MAE `{t2['overall']['main_cobb_mae_deg']}°` (Median AE/`p50` `{pcts['p50']}°`, **`p90` `{pcts['p90']}°`**, `p95` `{pcts['p95']}°`, RMSE `{t2['overall']['main_cobb_rmse_deg']}°`), PT MAE `{t2['overall']['pt_cobb_mae_deg']}°`, TL MAE `{t2['overall']['tl_cobb_mae_deg']}°`, Mean NME `{t2['overall']['mean_nme']}`, Convexity vs 68-LM GT `{t2['overall']['convexity_acc_vs_gt_landmarks_pct']}%`.",
        f"- **Tách lỗi Solver Cobb trên 68 landmark GT vs GT góc gốc (`n=97`):** Solver-on-GT Main MAE = **`{sgt['main_mae_deg']}°`** (`p50 {sgt['main_p50_deg']}°`, `p90 {sgt['main_p90_deg']}°`, bias `{sgt['main_bias_deg']:+.4f}°`, max `{sgt['main_max_abs_err_deg']}°`; PT MAE `{sgt['pt_mae_deg']}°`, TL MAE `{sgt['tl_mae_deg']}°`). Sai số riêng do định vị landmark (`pred − solver_gt`): MAE = `{lda['main_mae_deg']}°`, bias = `{lda['main_bias_deg']:+.4f}°`.",
        f"- **Điều tra `13` ca dải `10–20°` (bias `{b10['total_bias_deg']:+.4f}°`):** Solver trên GT landmark chỉ lệch **`{b10['solver_on_gt_mae_deg']}°` MAE** (`bias {b10['solver_on_gt_bias_deg']:+.4f}°`); **`100%` sai số dương đến từ landmark HRNet-W18** (`MAE {b10['landmark_delta_mae_deg']}°`, `bias {b10['landmark_delta_bias_deg']:+.4f}°`, nặng nhất hai ca `141 E AP` `+66.26°` và `44 A AP` `+50.91°`).",
        f"- **Tương quan NME ↔ Sai số Cobb chính:** Spearman ρ = `{t2['nme_vs_cobb_error']['spearman_rho']}`, Pearson r = `{t2['nme_vs_cobb_error']['pearson_r']}`.",
        "",
        "| Ảnh (dải GT 10–20°, n=13) | GT (°) | Solver(GT LM) (°) | Lỗi Solver (°) | Pred ONNX (°) | Lỗi Landmark (°) | Tổng (Pred−GT) (°) | NME |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for c in b10["cases"]:
        lines.append(
            f"| {c['filename']} | {c['gt_main']:.2f} | {c['solver_gt_main']:.2f} | {c['solver_err_main']:+.4f} | {c['pred_main']:.2f} | {c['lm_err_main']:+.2f} | {c['total_err_main']:+.2f} | {c['nme']:.5f} |"
        )
    lines.extend([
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
    cv384 = t2["cv384_solver_noise_simulation"]
    lines.append(
        f"- **4-Tier Agreement (`<10 / 10–20 / 20–40 / ≥40°`):** Exact `{cm_info['exact_agreement_count']}/97 ({cm_info['exact_agreement_pct']}%)`, "
        f"lệch 1 bậc `{cm_info['off_by_1_tier_count']}/97 ({cm_info['off_by_1_tier_pct']}%)`, "
        f"lệch ≥2 bậc **`{cm_info['off_by_2plus_tier_count']}/97`**."
    )
    lines.extend([
        "",
        f"### Mô phỏng nhiễu landmark GT & biến thể Solver CHỈ trên `{cv384['cv_n']}` ảnh CV (KHÔNG dùng 97 holdout để chọn)",
        f"- **Ứng viên tốt nhất trên CV 384 (`{cv384['cv384_top_candidate_not_deployed']}`, production solver giữ nguyên chờ duyệt):** Khi bơm nhiễu Gaussian cỡ NME của HRNet (`median 0.01186` & `mean 0.02585`, 3 seed) lên GT landmark `384` ảnh CV, solver gốc (`baseline_raw_max`) **tái lập chính xác bias dương mạnh ở dải Cobb thấp**; làm mượt / spline giảm mạnh bias cực trị này trên CV.",
        "",
        "| Chế độ nhiễu (384 CV) | Biến thể Solver | Overall MAE (°) | Overall Bias (°) | <10° Bias (°) | 10–20° Bias (°) | 20–40° Bias (°) | ≥40° Bias (°) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for noise_key in ("clean_gt", "median_nme_0.01186", "mean_nme_0.02585"):
        vmap = cv384["results"][noise_key]["variants"]
        for vname, vs in vmap.items():
            vb = vs["by_band"]
            lines.append(
                f"| {noise_key} | {vname} | {vs['overall_mae_deg']:.2f} | {vs['overall_bias_deg']:+.2f} | "
                f"{vb['<10']['bias_deg']:+.2f} | {vb['10-20']['bias_deg']:+.2f} | {vb['20-40']['bias_deg']:+.2f} | {vb['>=40']['bias_deg']:+.2f} |"
            )

    ch_all = t3["chance_and_majority_baselines_clean"]["overall"]
    ch_ex = t3["chance_and_majority_baselines_clean"]["by_exercise"]
    lines.extend([
        "",
        "## 4. Tab 3 (`REHAB24-6`) — Out-of-Subject (60 Cross-View / 30 LOSO, 3 Seeds) vs Chance Baseline & Replay",
        f"- **Baseline Ngẫu nhiên & Đa số trên tập Clean (`n={ch_all['n_rep_views']}`, tỷ lệ đúng `{ch_all['positive_rate']*100:.2f}%`):** Hoán vị nhãn ngẫu nhiên 3 seed `[42, 123, 777]` = **`{ch_all['random_perm_mean_f1']:.4f} ± {ch_all['random_perm_sd_f1']:.4f}`** (cụ thể `{ch_all['random_perm_3seed_f1s']}`); luôn đoán lớp đa số = **`{ch_all['majority_macro_f1']:.4f}`**. Vì tập gần cân bằng nên **raw `0.4983` và FT-1 `0.5432` phải so sánh với chance (`~{ch_all['random_perm_mean_f1']:.4f}`), KHÔNG chỉ so với raw**.",
        "- **NB4 Out-of-Subject (`results/2026-12-13/nb4_13_12/comparison.csv`):**",
        "  - `LOSO` Overall: Angle MAE `18.14° → 11.65°` (`α=0.50`) / `9.30°` (`full`), Form Macro-F1 clean `0.4983 → 0.5187` (`CI [-0.0026, +0.0372]`).",
        "  - `Cross-View` Overall: Angle MAE `18.14° → 17.03°` (`α=0.50`), Form Macro-F1 clean `0.4983 → 0.4794` (`CI [-0.0387, -0.0005]`).",
        f"  - `Squats` Angle MAE thô = **`{nb4['cross_view']['Squats']['mae_deg']['raw']:.2f}°`** (tới `{nb4['c18_to_c17']['Squats']['mae_deg']['raw']:.2f}°` ở `c18→c17`); ở LOSO giảm còn `15.56°` (`F1 clean 0.3395 → 0.5042`), nhưng sang Cross-View vẫn `24.96°` (`F1 clean 0.3395 → 0.3190`).",
        "- **FT-1 Out-of-Subject (`60` grouped Cross-View folds, 3 seeds, zero subject leakage) theo từng bài (Pooled Clean Form Macro-F1):**",
        "",
        "| Bài tập | Random Perm (3-seed) | Majority F1 | Raw F1 | Pixel-Only F1 | Integrated MLP F1 | FT-1 (3-ckpt) F1 | Δ (FT-1 − Raw) [95% CI] | Ghi chú / NB4 Raw MAE (X-View) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for eid in sorted(EXERCISE_META):
        ename = EXERCISE_META[eid]["name"]
        row = ft1_ex[ename]
        f1s = row["macro_f1"]
        ci = row["ft1_minus_raw"]
        ch = ch_ex[ename]
        mae_raw = nb4["cross_view"][ename]["mae_deg"]["raw"]
        status_note = (
            "ước lượng lạc quan (chọn hậu nghiệm)"
            if ename in ("Squats", "Leg Abduction")
            else ("chưa phát hiện khác biệt" if ename in ("Arm V-W", "Arm Abduction") else "giảm sau hiệu chỉnh / thấp")
        )
        lines.append(
            f"| {ename} | {ch['random_perm_mean_f1']:.4f} ± {ch['random_perm_sd_f1']:.4f} | {ch['majority_macro_f1']:.4f} | "
            f"{f1s['raw']:.4f} | {f1s['pixel_only']:.4f} | {f1s['integrated_mlp']:.4f} | {f1s['checkpoint_fallback']:.4f} | "
            f"{ci['delta']:+.4f} [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}] | {status_note} · raw MAE {mae_raw:.2f}° |"
        )
    ft1_all = t3["ft1_cross_view_60folds_overall"]
    lines.extend([
        f"- **FT-1 Tổng gộp Outer Clean F1 vs Chance (`{ch_all['random_perm_mean_f1']:.4f}`):** `c17→c18` `{ft1_all['c17_to_c18_clean']['raw']:.4f} → {ft1_all['c17_to_c18_clean']['checkpoint_fallback']:.4f}` (vs `integrated_mlp` CI chứa `0`: `{ft1_all['paired_bootstrap_ci95_clean']['c17_to_c18']['integrated_mlp']['ci95']}` → **chưa chứng minh lợi ích hiệu chỉnh ở c17→c18**); `c18→c17` `{ft1_all['c18_to_c17_clean']['raw']:.4f} → {ft1_all['c18_to_c17_clean']['checkpoint_fallback']:.4f}`; Pooled `{ft1_all['pooled_clean']['raw']:.4f} → {ft1_all['pooled_clean']['checkpoint_fallback']:.4f}` (vượt chance `+{(ft1_all['pooled_clean']['checkpoint_fallback'] - ch_all['random_perm_mean_f1']):.4f}`).",
        f"- **Chọn bài demo & Rào chắn diễn giải:** **Squats** (`0.3395 → 0.5062`, trên chance `{ch_ex['Squats']['random_perm_mean_f1']:.4f}`) và **Leg Abduction** (`0.5029 → 0.5925`, trên chance `{ch_ex['Leg Abduction']['random_perm_mean_f1']:.4f}`) được chọn làm demo chính **sau khi xem kết quả → ghi rõ là *ước lượng lạc quan* (post-hoc selection)**. **Arm V-W** (`0.5522 → 0.5708`, CI chứa 0) và **Arm Abduction** (`0.5587 → 0.5588`, CI chứa 0) ở mức **chưa phát hiện khác biệt**. **Leg Lunge** giảm (`0.5217 → 0.4748`, `-0.0469`) nên **không** làm demo chính. Lưu ý: (1) **CI theo bài chưa hiệu chỉnh đa so sánh** (`6` bài); (2) **không nói FT-1 cải thiện MAE góc Squat** (raw Cross-View Squat Angle MAE = `26.30°`, `34.14°` ở `c18→c17`, và FT-1 Angle MAE theo bài ở outer là `NOT_STORED_IN_FROZEN_OUTER_ARCHIVE`). Các kết quả 7d/7e **phù hợp với** nút thắt góc nhìn 2D/ngưỡng FSM, chưa chứng minh nhân quả.",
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
