"""Empirical Risk-Coverage and uncertainty calibration audit for Tab 2 HRNet-W18 FP32 on 97 AASCE holdout scans."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_tab2_cloud import ROOT as AASCE_ROOT, SPLIT_PATH, load_aasce
from src.tab2_xray.cobb_solver import compute_cobb_output
from src.tab2_xray.landmark_inference import XRayLandmarkOnnx, apply_clahe_xray, estimate_xray_tta_uncertainty
from src.tab2_xray.scope_gatekeeper import FilmScopeStatus, evaluate_film_scope

DEFAULT_MODEL = REPO_ROOT / "models/tab2_xray_68lm.onnx"
DEFAULT_OUT = REPO_ROOT / "results/2026-12-16/ai_reliability/tab2_risk_coverage_report.json"


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    def average_ranks(values: np.ndarray) -> np.ndarray:
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts + 1) / 2.0)[inverse]

    rx, ry = average_ranks(x), average_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    if denom <= 1e-12:
        return None
    return float(np.sum(rx * ry) / denom)


def _summarize_subset(rows: list[dict[str, Any]], weights: list[float] | None = None) -> dict[str, Any]:
    def mean(key: str) -> float:
        return float(np.average([r[key] for r in rows], weights=weights))

    return {
        "n_scans": len(rows) if weights is None else round(sum(weights)),
        "main_cobb_mae_deg": round(mean("main_cobb_abs_err_deg"), 4),
        "pt_cobb_mae_deg": round(mean("pt_cobb_abs_err_deg"), 4),
        "tl_cobb_mae_deg": round(mean("tl_cobb_abs_err_deg"), 4),
        "cobb_smape_pct": round(mean("cobb_smape_pct"), 4),
        "convexity_acc_pct": round(mean("convexity_correct") * 100.0, 2),
        "mean_nme": round(mean("nme"), 6),
        "full_spine_rate": round(mean("full_spine_ok"), 4),
    }


def _tie_aurc(groups: list[list[dict[str, Any]]], key: str, digits: int) -> dict[str, float]:
    # At fixed confidence, smaller errors first/last bound every possible prefix.
    errors = [np.sort([row[key] for row in group]) for group in groups]
    n = sum(map(len, errors))
    ranks = np.arange(1, n + 1, dtype=float)
    coverages = ranks / n
    grid = np.r_[0.5, coverages[coverages > 0.5]]

    def area(order: list[np.ndarray]) -> float:
        risk = np.cumsum(np.concatenate(order)) / ranks
        return round(float(np.trapezoid(np.interp(grid, coverages, risk), grid) / 0.5), digits)

    return {
        "expected": area([np.full(len(group), group.mean()) for group in errors]),
        "best_tie_order": area(errors),
        "worst_tie_order": area([group[::-1] for group in errors]),
    }


def _evaluate_uncertainty_comparator(rows: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    """Evaluate tie-aware Risk-Coverage and Spearman correlation ascending by uncertainty."""
    ordered = sorted(rows, key=lambda r: float(r[score_key]))
    groups = [list(group) for _, group in groupby(ordered, key=lambda r: float(r[score_key]))]
    tied_groups = [group for group in groups if len(group) > 1]

    def subset_at(target_q: float) -> dict[str, Any]:
        k = max(1, int(round(target_q * len(ordered))))
        weights: list[float] = []
        remaining = k
        for group in groups:
            if not remaining:
                break
            take = min(remaining, len(group))
            weights.extend([take / len(group)] * len(group))
            remaining -= take
        return _summarize_subset(ordered[: len(weights)], weights)

    aurc_main = _tie_aurc(groups, "main_cobb_abs_err_deg", 4)
    aurc_nme = _tie_aurc(groups, "nme", 6)
    vals = np.array([float(r[score_key]) for r in rows], dtype=np.float64)
    err_main = np.array([float(r["main_cobb_abs_err_deg"]) for r in rows], dtype=np.float64)
    err_nme = np.array([float(r["nme"]) for r in rows], dtype=np.float64)
    rho_main = _spearman_corr(vals, err_main)
    rho_nme = _spearman_corr(vals, err_nme)
    cov80 = subset_at(0.80)
    cov95 = subset_at(0.95)
    return {
        "tied_scans_count": int(sum(map(len, tied_groups))),
        "tied_group_count": int(len(tied_groups)),
        "unique_score_count": int(len(groups)),
        "spearman_vs_main_cobb_err": round(rho_main, 4) if rho_main is not None else None,
        "spearman_vs_nme": round(rho_nme, 4) if rho_nme is not None else None,
        "aurc_main_cobb_mae_50_to_100_deg": aurc_main,
        "aurc_nme_50_to_100": aurc_nme,
        "coverage_80_main_cobb_mae_deg": cov80["main_cobb_mae_deg"],
        "coverage_80_convexity_acc_pct": cov80["convexity_acc_pct"],
        "coverage_95_main_cobb_mae_deg": cov95["main_cobb_mae_deg"],
        "coverage_95_convexity_acc_pct": cov95["convexity_acc_pct"],
    }


def evaluate_holdout(model_path: Path, out_path: Path) -> dict[str, Any]:
    bundle = load_aasce(AASCE_ROOT, SPLIT_PATH)
    holdout_set = set(bundle["holdout"])
    runner = XRayLandmarkOnnx(model_path=model_path)

    rows: list[dict[str, Any]] = []
    tta_extra_ms_list: list[float] = []
    for idx, fname in enumerate(bundle["filenames"]):
        if fname not in holdout_set:
            continue
        img_path = bundle["image_paths"][idx]
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or not gray.size:
            raise RuntimeError(f"Failed reading holdout image {img_path}")
        h, w = gray.shape[:2]
        work = apply_clahe_xray(gray)
        xy_px, conf = runner.predict(work)
        xy_norm = np.column_stack((np.clip(xy_px[:, 0] / w, 0.0, 1.0), np.clip(xy_px[:, 1] / h, 0.0, 1.0))).astype(np.float32)

        true_norm = bundle["landmarks"][idx].reshape(136)
        true_xy_norm = np.column_stack((true_norm[:68], true_norm[68:])).astype(np.float32)
        true_px = np.column_stack((true_xy_norm[:, 0] * w, true_xy_norm[:, 1] * h))
        diag = max(1e-6, float(np.linalg.norm(true_px.max(axis=0) - true_px.min(axis=0))))
        nme = float(np.linalg.norm(xy_px - true_px, axis=-1).mean() / diag)

        scope = evaluate_film_scope(xy_px, conf)
        full_spine_ok = scope["film_scope_status"] is FilmScopeStatus.FULL_SPINE_OK

        pred_cobb = compute_cobb_output(xy_norm, width=w, height=h)
        true_cobb = compute_cobb_output(true_xy_norm, width=w, height=h)
        ang = pred_cobb["cobb_angles_deg"]
        gt_main, gt_pt, gt_tl = map(float, bundle["angles"][idx])
        p_vec = np.array([ang["main_thoracic"], ang["proximal_thoracic"], ang["thoracolumbar_lumbar"]], dtype=np.float64)
        t_vec = np.array([gt_main, gt_pt, gt_tl], dtype=np.float64)
        smape = float(np.mean(np.abs(p_vec - t_vec) / (np.abs(p_vec) + np.abs(t_vec) + 1e-6)) * 100.0)

        t0 = time.perf_counter()
        tta = estimate_xray_tta_uncertainty(work, runner, xy_orig=xy_px, conf_orig=conf)
        tta_extra_ms_list.append((time.perf_counter() - t0) * 1000.0)

        mean_conf = float(np.mean(conf, dtype=np.float64))
        rows.append(
            {
                "filename": str(fname),
                "mean_landmark_confidence": mean_conf,
                "confidence_uncertainty": float(1.0 - mean_conf),
                "tta_flip_disagreement_norm": float(tta["mean_flip_disagreement_norm"]),
                "tta_flip_cobb_diff_deg": float(tta["flip_cobb_diff_deg"]),
                "tta_spatial_std_norm": float(tta["mean_tta_spatial_std_norm"]),
                "tta_cobb_std_deg": float(tta["tta_cobb_std_deg"]),
                "cobb_mc_std_deg": float(tta["cobb_mc_std_deg"]),
                "min_landmark_confidence": round(float(np.min(conf)), 6),
                "detected_vertebrae_count": int(scope["detected_vertebrae_count"]),
                "full_spine_ok": bool(full_spine_ok),
                "nme": round(nme, 6),
                "main_cobb_abs_err_deg": round(abs(float(p_vec[0] - gt_main)), 4),
                "pt_cobb_abs_err_deg": round(abs(float(p_vec[1] - gt_pt)), 4),
                "tl_cobb_abs_err_deg": round(abs(float(p_vec[2] - gt_tl)), 4),
                "cobb_smape_pct": round(smape, 4),
                "convexity_correct": bool(pred_cobb["convexity_direction"] == true_cobb["convexity_direction"]),
                "utv_label": pred_cobb["utv_label"],
                "ltv_label": pred_cobb["ltv_label"],
                "apex_label": pred_cobb["apex_label"],
            }
        )

    if len(rows) != 97:
        raise RuntimeError(f"Expected 97 AASCE holdout images, got {len(rows)}")

    # Sort descending by mean_landmark_confidence
    ordered = sorted(rows, key=lambda r: r["mean_landmark_confidence"], reverse=True)
    groups = [list(group) for _, group in groupby(ordered, key=lambda r: r["mean_landmark_confidence"])]
    tied_groups = [group for group in groups if len(group) > 1]
    quantiles = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
    rc_curve = []
    for q in quantiles:
        k = max(1, int(round(q * len(ordered))))
        weights = []
        remaining = k
        for group in groups:
            if not remaining:
                break
            take = min(remaining, len(group))
            weights.extend([take / len(group)] * len(group))
            remaining -= take
        stats = _summarize_subset(ordered[:len(weights)], weights)
        rc_curve.append(
            {
                "target_coverage": float(q),
                "coverage": round(k / len(ordered), 4),
                "min_mean_conf": ordered[k - 1]["mean_landmark_confidence"],
                **stats,
            }
        )

    aurc_main_cobb = _tie_aurc(groups, "main_cobb_abs_err_deg", 4)
    aurc_nme = _tie_aurc(groups, "nme", 6)

    unc = np.array([1.0 - r["mean_landmark_confidence"] for r in rows], dtype=np.float64)
    err_main = np.array([r["main_cobb_abs_err_deg"] for r in rows], dtype=np.float64)
    err_nme = np.array([r["nme"] for r in rows], dtype=np.float64)
    rho_main = _spearman_corr(unc, err_main)
    rho_nme = _spearman_corr(unc, err_nme)

    comparators = {
        key: _evaluate_uncertainty_comparator(rows, key)
        for key in (
            "confidence_uncertainty",
            "tta_flip_disagreement_norm",
            "tta_flip_cobb_diff_deg",
            "tta_spatial_std_norm",
            "tta_cobb_std_deg",
        )
    }

    tta_std_arr = np.array([r["tta_cobb_std_deg"] for r in rows], dtype=np.float64)
    mc_std_arr = np.array([r["cobb_mc_std_deg"] for r in rows], dtype=np.float64)
    tta_extra_arr = np.array(tta_extra_ms_list, dtype=np.float64)
    tta_interval_calibration = {
        "within_1_00_tta_std_rate": round(float(np.mean(err_main <= tta_std_arr)), 4),
        "within_1_96_tta_std_rate": round(float(np.mean(err_main <= 1.96 * tta_std_arr)), 4),
        "within_1_00_mc_std_rate": round(float(np.mean(err_main <= mc_std_arr)), 4),
        "within_1_96_mc_std_rate": round(float(np.mean(err_main <= 1.96 * mc_std_arr)), 4),
        "median_tta_cobb_std_deg": round(float(np.median(tta_std_arr)), 4),
        "mean_tta_cobb_std_deg": round(float(np.mean(tta_std_arr)), 4),
        "median_cobb_mc_std_deg": round(float(np.median(mc_std_arr)), 4),
        "mean_flip_disagreement_norm": round(float(np.mean([r["tta_flip_disagreement_norm"] for r in rows])), 6),
        "mean_flip_cobb_diff_deg": round(float(np.mean([r["tta_flip_cobb_diff_deg"] for r in rows])), 4),
        "tta_extra_ms_mean": round(float(np.mean(tta_extra_arr)), 2),
        "tta_extra_ms_p95": round(float(np.percentile(tta_extra_arr, 95)), 2),
        "diagnostic_note": "Empirical TTA dispersion across 3 extra passes (hflip, gamma 0.85, gamma 1.15) on frozen HRNet-W18 ONNX; evaluated diagnostics-only without holdout fitting.",
    }

    report = {
        "schema": "Tab2RiskCoverageReport",
        "protocol": "Frozen AASCE 384/97 Holdout (clean clinical images, apply_clahe=True matching train_tab2_cloud & WebApp default, apply_pii_redaction=False)",
        "model_path": str(model_path.relative_to(REPO_ROOT).as_posix()),
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "holdout_count": len(rows),
        "full_coverage_metrics": _summarize_subset(ordered),
        "tied_scans_count": sum(map(len, tied_groups)),
        "tied_confidence_group_count": len(tied_groups),
        "unique_confidence_count": len(groups),
        "confidence_range": [ordered[-1]["mean_landmark_confidence"], ordered[0]["mean_landmark_confidence"]],
        "tie_handling": "Rank unrounded float64 scores; use average ranks for Spearman and uniform selection within ties for expected risk. Integrate over 50–100% coverage on the empirical prefix grid with linear interpolation at 50%. Bounds sort tied cases by ascending/descending error for each metric separately.",
        "aurc_main_cobb_mae_50_to_100_deg": aurc_main_cobb["expected"],
        "aurc_main_cobb_mae_tie_bounds_deg": aurc_main_cobb,
        "aurc_nme_50_to_100": aurc_nme["expected"],
        "aurc_nme_tie_bounds": aurc_nme,
        "uncertainty_spearman_vs_main_cobb_err": round(rho_main, 4) if rho_main is not None else None,
        "uncertainty_spearman_vs_nme": round(rho_nme, 4) if rho_nme is not None else None,
        "risk_coverage_curve": rc_curve,
        "uncertainty_comparators": comparators,
        "tta_interval_calibration": tta_interval_calibration,
        "scope_note": "Clean 97-image internal holdout; phone recapture remains a technical simulation. Sigmoid(peak) confidence saturates near 1.0, motivating non-saturated 4-pass TTA geometric equivariance/photometric comparators without modifying frozen Gate C ONNX.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "risk_coverage_curve"}, indent=2))
    print("Risk-Coverage Quantiles:")
    for item in rc_curve:
        print(
            f"  cov={item['coverage']:.2f} (n={item['n_scans']}) "
            f"min_conf={item['min_mean_conf']:.4f} "
            f"MAE={item['main_cobb_mae_deg']:.2f} deg "
            f"SMAPE={item['cobb_smape_pct']:.2f}% "
            f"ConvAcc={item['convexity_acc_pct']:.2f}% "
            f"NME={item['mean_nme']:.4f}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Tab 2 HRNet-W18 FP32 Risk-Coverage on 97 AASCE holdout scans.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    evaluate_holdout(args.model, args.output)


if __name__ == "__main__":
    main()
