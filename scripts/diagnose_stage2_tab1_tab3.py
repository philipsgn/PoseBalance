"""Stage 2 Diagnostics: Tab 1 (D-T1-07 3-Split Replication) + Tab 3 (Post-Patch rec["pixel"] E=12,30,60).

CHẾ ĐỘ: CHẨN ĐOÁN — ZERO TEST 749 / Holdout 97 / 130-view outer scoring, ZERO models/*.onnx overwrite,
ZERO candidate ONNX export, ZERO SD_fold/SD_seed ratio emitted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, log_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import diagnose_cv_epochs_tab1_tab3 as s1  # noqa: E402
from scripts import train_tab1_phase8_cv as p8  # noqa: E402

SPLIT_SEEDS = (42, 777, 2026)
TAB1_SEEDS = (42, 43, 777)

TAB1_REP_CONFIGS: tuple[dict[str, Any], ...] = (
    {"id": "A2_E12_CONTROL", "role": "control", "sched": "const", "epochs": 12},
    {"id": "D-T1-07", "role": "primary", "sched": "warmup_cosine", "epochs": 30, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0},
    {"id": "D-T1-S20", "role": "sensitivity", "sched": "warmup_cosine", "epochs": 20, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0},
    {"id": "D-T1-S25", "role": "sensitivity", "sched": "warmup_cosine", "epochs": 25, "warmup_lr": 3, "eta_min": 1e-5, "clip_norm": 1.0},
)

TAB3_POSTPATCH_CONFIGS: tuple[dict[str, Any], ...] = (
    {"id": "D-T3-01", "mode": "fixed", "epochs": 12},
    {"id": "D-T3-03", "mode": "fixed", "epochs": 30},
    {"id": "D-T3-05", "mode": "fixed", "epochs": 60},
)


def _mean_logit_probs(logits_by_seed: dict[int, np.ndarray]) -> np.ndarray:
    """Exact Phase 8 ensembling rule (train_tab1_phase8_cv.py:642): average raw logits, then softmax(T=1)."""
    ens_logits = np.mean([logits_by_seed[s] for s in sorted(logits_by_seed)], axis=0)
    probs, _ = p8.logits_to_probs(ens_logits, head_mode="3class", temperature=1.0)
    return probs


def _tab1_pooled_3split_bootstrap(
    split_records: dict[int, dict[str, Any]],
    cand_id: str,
    base_id: str = "A2_E12_CONTROL",
    *,
    n_boot: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Coherent 32-cluster paired bootstrap across all 3 split seeds (same clusters resampled in each split)."""
    seeds_sorted = sorted(split_records)
    # Verify identical cluster ids across all 3 splits (same 595 FIT bone-ratio groups)
    ref_groups = split_records[seeds_sorted[0]]["groups"]
    ref_y = split_records[seeds_sorted[0]]["y"]
    for sp in seeds_sorted[1:]:
        if not np.array_equal(split_records[sp]["groups"], ref_groups):
            raise ValueError("Cluster groups mismatch across splits")
        if not np.array_equal(split_records[sp]["y"], ref_y):
            raise ValueError("Labels mismatch across splits")

    uniq = sorted(set(ref_groups.tolist()))
    g_idx = [np.flatnonzero(ref_groups == g) for g in uniq]
    metrics = ("auroc_pos_vs_rest", "sens_at_spec90", "macro_f1", "neutral_recall", "ece15", "nll3")
    deltas: dict[str, list[float]] = {k: [] for k in metrics}

    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([g_idx[i] for i in draw])
        if len(np.unique((ref_y[idx] == 2).astype(np.int64))) < 2 or not np.any(ref_y[idx] == 1):
            continue
        per_split_diff = {k: [] for k in metrics}
        ok = True
        for sp in seeds_sorted:
            cp = split_records[sp]["probs"][cand_id][idx]
            bp = split_records[sp]["probs"][base_id][idx]
            mc = s1._tab1_metrics_from_probs(cp, ref_y[idx])
            mb = s1._tab1_metrics_from_probs(bp, ref_y[idx])
            for k in metrics:
                if mc[k] is None or mb[k] is None:
                    ok = False
                    break
                per_split_diff[k].append(float(mc[k] - mb[k]))
            if not ok:
                break
        if ok:
            for k in metrics:
                deltas[k].append(float(np.mean(per_split_diff[k])))

    # Point estimates: mean across the 3 splits
    out: dict[str, Any] = {"splits": seeds_sorted, "n_clusters": len(uniq), "n_boot": n_boot, "metrics": {}}
    per_split_delta_auroc = {}
    for sp in seeds_sorted:
        mc = s1._tab1_metrics_from_probs(split_records[sp]["probs"][cand_id], ref_y)
        mb = s1._tab1_metrics_from_probs(split_records[sp]["probs"][base_id], ref_y)
        per_split_delta_auroc[str(sp)] = round(float(mc["auroc_pos_vs_rest"] - mb["auroc_pos_vs_rest"]), 4)
    for k in metrics:
        pt_c = float(np.mean([s1._tab1_metrics_from_probs(split_records[sp]["probs"][cand_id], ref_y)[k] for sp in seeds_sorted]))
        pt_b = float(np.mean([s1._tab1_metrics_from_probs(split_records[sp]["probs"][base_id], ref_y)[k] for sp in seeds_sorted]))
        arr = np.asarray(deltas[k], dtype=np.float64)
        out["metrics"][k] = {
            "point_cand_3split_mean": round(pt_c, 4),
            "point_base_3split_mean": round(pt_b, 4),
            "delta_3split_mean": round(pt_c - pt_b, 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)] if len(arr) else None,
            "se_cluster": round(float(np.std(arr, ddof=1)), 5) if len(arr) > 1 else None,
            "valid_replicates": int(len(arr)),
        }
    d_auroc_ci_low = out["metrics"]["auroc_pos_vs_rest"]["ci95"][0] if out["metrics"]["auroc_pos_vs_rest"]["ci95"] else None
    all_pos = all(v > 0.0 for v in per_split_delta_auroc.values())
    nll_ok = out["metrics"]["nll3"]["point_cand_3split_mean"] <= out["metrics"]["nll3"]["point_base_3split_mean"]
    ece_ok = out["metrics"]["ece15"]["point_cand_3split_mean"] <= out["metrics"]["ece15"]["point_base_3split_mean"]
    out["per_split_delta_auroc"] = per_split_delta_auroc
    out["replicated_primary_rule"] = bool(all_pos and d_auroc_ci_low is not None and d_auroc_ci_low > 0.0)
    out["calibration_guard_pass"] = bool(nll_ok and ece_ok)
    return out


def run_tab1_replication(
    data_root: Path,
    out_dir: Path,
    *,
    device: str,
    smoke: bool = False,
) -> dict[str, Any]:
    fit_ids, fit_rows, x_all, p_all, y_all, data_meta = s1.load_tab1_fit595_only(data_root)
    split_seeds = (42,) if smoke else SPLIT_SEEDS
    seeds = (42,) if smoke else TAB1_SEEDS
    cfgs = (TAB1_REP_CONFIGS[0], TAB1_REP_CONFIGS[1]) if smoke else TAB1_REP_CONFIGS

    jsonl_path = out_dir / "epoch_history_tab1_rep.jsonl"
    split_records: dict[int, dict[str, Any]] = {}
    per_split_reports: dict[str, Any] = {}
    metrics_to_agg = (
        "train_running_loss", "train_eval_ce_unweighted", "train_eval_ce_class_balanced",
        "train_auroc_pos_vs_rest", "train_macro_f1", "val_eval_ce_unweighted", "val_nll3",
        "val_auroc_pos_vs_rest", "val_ece15", "val_macro_f1", "val_neutral_recall", "val_sens_at_spec90",
    )

    with jsonl_path.open("w", encoding="utf-8") as jh:
        for sp in split_seeds:
            groups, folds = p8.build_stratified_group_folds(fit_ids, fit_rows, n_splits=5, random_state=sp)
            active_folds = folds[:1] if smoke else folds
            probs_map: dict[str, np.ndarray] = {}
            configs_sp: dict[str, Any] = {}
            for c in cfgs:
                cid = c["id"]
                e_cap = 2 if smoke else int(c["epochs"])
                cfg_eff = {**c, "epochs": e_cap}
                oof_logits = {s: np.full((len(fit_ids), 3), np.nan, np.float32) for s in seeds}
                raw_rows: list[dict[str, Any]] = []
                for f in active_folds:
                    fid = int(f["fold"])
                    tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
                    va_idx = np.asarray(f["val_idx"], dtype=np.int64)
                    for s in seeds:
                        # EXACT Phase 8 seeding rule: seed = s + fold * 1000
                        run_seed = int(s) + fid * 1000
                        t0 = time.perf_counter()
                        res = s1._train_tab1_trajectory(
                            x_all, p_all, y_all, tr_idx, va_idx,
                            cfg=cfg_eff, seed=run_seed, max_epochs=e_cap, device=device, capture_epochs={e_cap},
                        )
                        oof_logits[s][va_idx] = res["captured_logits"][e_cap]
                        for r in res["rows"]:
                            row = {
                                "tab": "tab1_rep", "split_seed": sp, "config_id": cid, "role": c["role"],
                                "fold": fid, "base_seed": s, "seed": run_seed, **r,
                            }
                            raw_rows.append(row)
                            s1._append_jsonl(jh, row)
                        print(f"[Tab1-Rep split={sp}] {cid} f={fid} s={s} (run_seed={run_seed}, {e_cap}ep) {time.perf_counter()-t0:.1f}s", flush=True)
                for srow in s1._aggregate_epoch_rows(raw_rows, tab="tab1_rep", config_id=f"s{sp}_{cid}", fold_key="fold", metrics=metrics_to_agg):
                    srow["split_seed"] = sp
                    srow["config_base"] = cid
                    s1._append_jsonl(jh, srow)
                jh.flush()
                if not smoke:
                    # Exact Phase 8 logit-mean ensemble
                    probs_map[cid] = _mean_logit_probs(oof_logits)
                    m_ens = s1._tab1_metrics_from_probs(probs_map[cid], y_all)
                    seed_aucs = [
                        s1._tab1_metrics_from_probs(_mean_logit_probs({s: oof_logits[s]}), y_all)["auroc_pos_vs_rest"]
                        for s in seeds
                    ]
                    configs_sp[cid] = {
                        "role": c["role"],
                        "oof_logit_mean_metrics": {k: round(float(v), 4) if v is not None else None for k, v in m_ens.items()},
                        "per_seed_auroc": [round(float(v), 4) for v in seed_aucs],
                        "sd_between_seeds_auroc": round(float(np.std(seed_aucs, ddof=1)), 5) if len(seed_aucs) > 1 else None,
                    }
            if not smoke:
                paired_sp = {}
                for c in cfgs:
                    if c["id"] == "A2_E12_CONTROL":
                        continue
                    paired_sp[c["id"]] = s1._tab1_cluster_paired_bootstrap(
                        probs_map[c["id"]], probs_map["A2_E12_CONTROL"], y_all, groups, n_boot=2000, seed=20261221
                    )
                split_records[sp] = {"groups": groups, "y": y_all, "probs": probs_map}
                per_split_reports[str(sp)] = {
                    "n_clusters": int(len(set(groups.tolist()))),
                    "configs": configs_sp,
                    "paired_vs_a2_e12": paired_sp,
                }

    pooled = {}
    if not smoke:
        for c in cfgs:
            if c["id"] == "A2_E12_CONTROL":
                continue
            pooled[c["id"]] = _tab1_pooled_3split_bootstrap(split_records, c["id"], "A2_E12_CONTROL", n_boot=2000, seed=20261221)

    report = {
        "schema": "PoseBalanceStage2Tab1Replication",
        "mode": "CHẨN_ĐOÁN_CV_ONLY",
        "smoke": smoke,
        "protocol_match": "seed = s + fold * 1000; raw-logit mean ensemble (train_tab1_phase8_cv.py:637,642)",
        "primary_config": "D-T1-07",
        "sensitivity_configs": ["D-T1-S20", "D-T1-S25"],
        "split_seeds": list(split_seeds),
        "endpoint_selection_disclosure": (
            "Tiêu chí điểm cuối chính (ΔAUROC và ΔSens@Spec90 so với A2 E=12, guard NLL3/ECE-15 không xấu hơn, "
            "Neutral recall là điểm cuối phụ đánh đổi) được chốt SAU khi đã quan sát kết quả split 42 của Stage 1."
        ),
        "deployment_note": (
            "Không đổi model đang triển khai, không xuất ứng viên ONNX. Nếu D-T1-07 tái lập, việc thay thế model "
            "vẫn đòi hỏi refit trên 595 FIT, khóa lại ngưỡng trên 149 VAL, SHA-256 mới và cập nhật ModelRegistry — "
            "chờ quyết định riêng của người dùng."
        ),
        "data_meta": data_meta,
        "per_split": per_split_reports,
        "pooled_3split_bootstrap": pooled,
        "candidate_exported": False,
        "test_749_scored": False,
    }
    s1._save_json(out_dir / "tab1_replication_report.json", report)
    return report


def render_tab3_postpatch_plot(jsonl_path: Path, out_png: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t3_sum = [r for r in rows if r.get("tab") == "tab3_postpatch" and r.get("phase") == "outer_epoch_summary"]
    if not t3_sum:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Tab 3 (Phase 7d Inner 18-Fit) — POST-PATCH (rec["pixel"]) — Full-Epoch Mean Loss')
    for cid, label in (("D-T3-01", "Cosine E=12"), ("D-T3-03", "Cosine E=30"), ("D-T3-05", "Cosine E=60")):
        sub = sorted([r for r in t3_sum if r["config_id"] == cid], key=lambda x: x["epoch"])
        if not sub:
            continue
        eps = [r["epoch"] for r in sub]
        axes[0, 0].plot(eps, [r["train_eval_mse_deg2"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
        axes[0, 0].plot(eps, [r["val_eval_mse_deg2"]["mean"] for r in sub], label=f"{label} val")
        axes[0, 1].plot(eps, [r["train_mae_full_deg"]["mean"] for r in sub], linestyle="--", label=f"{label} train")
        axes[0, 1].plot(eps, [r["val_mae_full_deg"]["mean"] for r in sub], label=f"{label} val")
        axes[1, 0].plot(eps, [r["val_mae_alpha05_ft1_deg"]["mean"] for r in sub], label=label)
        if sub[0].get("val_clean_macro_f1_ft1") is not None:
            axes[1, 1].plot(eps, [r["val_clean_macro_f1_ft1"]["mean"] for r in sub], label=f"{label} FT-1")
    for ax, title, yl in (
        (axes[0, 0], 'Clean-Frame Residual MSE (deg²) — POST-PATCH', "MSE (deg²)"),
        (axes[0, 1], '3D Angle MAE (α=1.0, rec["pixel"]) — POST-PATCH', "MAE (deg)"),
        (axes[1, 0], 'Val 3D Angle MAE (α=0.50, rec["pixel"]) — POST-PATCH', "MAE (deg)"),
        (axes[1, 1], 'Val Cross-View Clean Macro-F1 (FT-1, rec["pixel"]) — POST-PATCH', "Macro-F1"),
    ):
        ax.axvline(12, color="gray", linestyle=":", label="E=12 ref")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return str(out_png)


def run_tab3_postpatch(
    data_dir: Path,
    cache_path: Path,
    controls_dir: Path,
    out_dir: Path,
    *,
    device: str,
    smoke: bool = False,
) -> dict[str, Any]:
    import tempfile
    from scripts import train_tab3_phase7d_inner as p7d

    jsonl_path = out_dir / "epoch_history_tab3_postpatch.jsonl"
    metrics_to_agg = (
        "train_running_mse_deg2", "train_eval_mse_deg2", "train_mae_full_deg", "train_mae_alpha05_ft1_deg",
        "val_eval_mse_deg2", "val_mae_full_deg", "val_mae_alpha05_ft1_deg",
        "val_clean_macro_f1_parent", "val_clean_macro_f1_ft1",
    )
    configs_out: dict[str, Any] = {}
    person_sums: dict[str, dict[str, list[float]]] = {}
    rep_rows_map: dict[str, list[dict[str, Any]]] = {}

    with tempfile.TemporaryDirectory() as td, jsonl_path.open("w", encoding="utf-8") as jh:
        ns = argparse.Namespace(data=data_dir, cache=cache_path, controls=controls_dir, preflight=True, smoke_test=False)
        ids, bundle, _ = p7d.load_inputs(ns, Path(td))
        all_specs = list(p7d.fit_jobs(ids))
        active_specs = all_specs[:1] if smoke else all_specs
        cfgs = (TAB3_POSTPATCH_CONFIGS[0],) if smoke else TAB3_POSTPATCH_CONFIGS
        for c in cfgs:
            cid = c["id"]
            e_cap = 2 if smoke else int(c["epochs"])
            cfg_eff = {**c, "epochs": e_cap}
            raw_rows: list[dict[str, Any]] = []
            person_sums[cid] = {}
            rep_rows_map[cid] = []
            for spec in active_specs:
                job, _, src, dst, seed, _, _ = spec
                fold_dir_id = job.split("_s")[0]
                fit_recs, val_recs = p7d.partition(bundle, spec)
                t0 = time.perf_counter()
                res = s1._train_tab3_trajectory(
                    fit_recs, val_recs, cfg=cfg_eff, seed=seed,
                    schedule_t_max=e_cap, run_epochs=e_cap, device=device,
                    early_stop=False, record_f1_every_epoch=not smoke,
                )
                for r in res["rows"]:
                    row = {
                        "tab": "tab3_postpatch", "config_id": cid, "phase": "outer_fixed",
                        "job": job, "fold": fold_dir_id, "src": src, "dst": dst, "seed": seed, **r,
                    }
                    raw_rows.append(row)
                    s1._append_jsonl(jh, row)
                detail = res["final_val_detail"]
                if detail is not None:
                    for pid, triple in detail["per_person_mae_sums"].items():
                        slot = person_sums[cid].setdefault(pid, [0.0, 0.0, 0.0])
                        slot[0] += triple[0]
                        slot[1] += triple[1]
                        slot[2] += triple[2]
                    rep_rows_map[cid].extend(detail["rep_rows"])
                print(f"[Tab3-PostPatch] {cid} {job} ({e_cap}ep) {time.perf_counter()-t0:.1f}s", flush=True)
            for srow in s1._aggregate_epoch_rows(raw_rows, tab="tab3_postpatch", config_id=cid, fold_key="fold", metrics=metrics_to_agg):
                s1._append_jsonl(jh, srow)
            jh.flush()
            ps = person_sums[cid]
            tot_cnt = max(1.0, sum(v[2] for v in ps.values()))
            rr = rep_rows_map[cid]
            configs_out[cid] = {
                "spec": c,
                "angle_base": "rec['pixel']",
                "final_metrics_pooled_18fits": {
                    "val_mae_full_deg": round(sum(v[0] for v in ps.values()) / tot_cnt, 4),
                    "val_mae_alpha05_ft1_deg": round(sum(v[1] for v in ps.values()) / tot_cnt, 4),
                    "val_clean_macro_f1_parent": round(float(f1_score([r["truth"] for r in rr], [r["parent"] for r in rr], labels=[0, 1], average="macro", zero_division=0)), 4) if rr else None,
                    "val_clean_macro_f1_ft1": round(float(f1_score([r["truth"] for r in rr], [r["ft1"] for r in rr], labels=[0, 1], average="macro", zero_division=0)), 4) if rr else None,
                },
            }
        if not smoke:
            for cid in ("D-T3-03", "D-T3-05"):
                configs_out[cid]["paired_10_participant_bootstrap_vs_d_t3_01"] = s1._tab3_participant_bootstrap(
                    person_sums, rep_rows_map, "D-T3-01", cid, n_boot=2000, seed=42
                )

    plot_path = render_tab3_postpatch_plot(jsonl_path, out_dir / "plots/tab3_epoch_curves_postpatch.png")
    report = {
        "schema": "PoseBalanceStage2Tab3PostPatch",
        "mode": "CHẨN_ĐOÁN_CV_ONLY",
        "angle_base": "rec['pixel']",
        "smoke": smoke,
        "configs": configs_out,
        "plot": plot_path,
        "outer_130_views_scored": False,
        "candidate_exported": False,
    }
    s1._save_json(out_dir / "tab3_postpatch_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-tab1", type=Path, default=p8.PKL_ROOT)
    parser.add_argument("--data-tab3", type=Path, default=s1.DEFAULT_TAB3_DATA)
    parser.add_argument("--cache-tab3", type=Path, default=s1.DEFAULT_TAB3_CACHE)
    parser.add_argument("--controls-tab3", type=Path, default=s1.DEFAULT_TAB3_CONTROLS)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/diagnostics_cv/stage2_tab1_tab3")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    guards_pre = s1.verify_freeze_guards()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        fit_ids, _, _ = s1._assert_zero_test_overlap(p8.SPLIT_PATH, p8.SEQUENCE_SPLIT_PATH)
        s1._save_json(args.out / "preflight.json", {
            "status": "PREFLIGHT_OK", "guards_pre": guards_pre, "tab1_fit_count": len(fit_ids),
            "split_seeds": list(SPLIT_SEEDS), "primary_config": "D-T1-07",
            "candidate_exported": False, "test_749_scored": False, "outer_130_views_scored": False,
        })
        print("PREFLIGHT_S2_A_OK", flush=True)
        return

    import torch
    device = "cpu" if args.smoke_cpu else ("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    t0 = time.monotonic()
    r1 = run_tab1_replication(args.data_tab1, args.out, device=device, smoke=bool(args.smoke_cpu))
    r3 = run_tab3_postpatch(args.data_tab3, args.cache_tab3, args.controls_tab3, args.out, device=device, smoke=bool(args.smoke_cpu))
    guards_post = s1.verify_freeze_guards()
    s1._save_json(args.out / "stage2_a_manifest.json", {
        "schema": "PoseBalanceStage2AManifest",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "device": device, "smoke": bool(args.smoke_cpu),
        "guards_pre": guards_pre, "guards_post": guards_post,
        "tab1_replicated_d_t1_07": r1["pooled_3split_bootstrap"].get("D-T1-07", {}).get("replicated_primary_rule"),
        "tab3_plot": r3.get("plot"),
        "test_749_scored": False, "holdout_97_scored": False, "outer_130_views_scored": False, "candidate_exported": False,
    })
    print(f"STAGE2_A_DONE device={device} smoke={args.smoke_cpu} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
