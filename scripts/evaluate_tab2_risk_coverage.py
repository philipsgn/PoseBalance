"""Empirical Risk-Coverage and uncertainty calibration audit for Tab 2 HRNet-W18 FP32 on 97 AASCE holdout scans."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_tab2_cloud import ROOT as AASCE_ROOT, SPLIT_PATH, load_aasce
from src.tab2_xray.cobb_solver import compute_cobb_output
from src.tab2_xray.landmark_inference import XRayLandmarkOnnx, apply_clahe_xray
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


def evaluate_holdout(model_path: Path, out_path: Path) -> dict[str, Any]:
    bundle = load_aasce(AASCE_ROOT, SPLIT_PATH)
    holdout_set = set(bundle["holdout"])
    runner = XRayLandmarkOnnx(model_path=model_path)

    rows: list[dict[str, Any]] = []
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

        rows.append(
            {
                "filename": str(fname),
                "mean_landmark_confidence": float(np.mean(conf, dtype=np.float64)),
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
        "tie_handling": "Rank unrounded float64 mean confidence; use average ranks for Spearman and uniform selection within ties for expected risk. Integrate over 50–100% coverage on the empirical prefix grid with linear interpolation at 50%. Bounds sort tied cases by ascending/descending error for each metric separately.",
        "aurc_main_cobb_mae_50_to_100_deg": aurc_main_cobb["expected"],
        "aurc_main_cobb_mae_tie_bounds_deg": aurc_main_cobb,
        "aurc_nme_50_to_100": aurc_nme["expected"],
        "aurc_nme_tie_bounds": aurc_nme,
        "uncertainty_spearman_vs_main_cobb_err": round(rho_main, 4) if rho_main is not None else None,
        "uncertainty_spearman_vs_nme": round(rho_nme, 4) if rho_nme is not None else None,
        "risk_coverage_curve": rc_curve,
        "scope_note": "Clean 97-image internal holdout; phone recapture remains a technical simulation. Sigmoid(peak) confidence saturates near 1.0. The holdout does not establish the benefit of selection by this confidence score.",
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
