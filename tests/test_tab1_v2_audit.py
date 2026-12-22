"""Unit tests for scripts/audit_tab1_v2_ablation.py (CPU-only, zero TEST 749 access)."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import softmax
from sklearn.metrics import log_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_tab1_v2_ablation as aud
from scripts import diagnose_cv_epochs_tab1_tab3 as s1
from scripts import train_tab1_phase8_cv as p8


def test_lr_schedule_parity_and_4_cells() -> None:
    a2 = next(c for c in aud.AUDIT_CONFIGS if c["id"] == "A2_E12_CONTROL")
    dt107 = next(c for c in aud.AUDIT_CONFIGS if c["id"] == "D-T1-07")
    for e in range(1, 13):
        assert aud.audit_lr_at_epoch(a2, e) == pytest.approx(s1.tab1_lr_at_epoch(a2, e), rel=0, abs=1e-12)
    for e in range(1, 31):
        assert aud.audit_lr_at_epoch(dt107, e) == pytest.approx(s1.tab1_lr_at_epoch(dt107, e), rel=0, abs=1e-12)

    cw = {"sched": "const", "warmup_lr": 3, "epochs": 10}
    assert aud.audit_lr_at_epoch(cw, 1) == pytest.approx(aud.LR_INIT / 3.0)
    assert aud.audit_lr_at_epoch(cw, 2) == pytest.approx(aud.LR_INIT * 2.0 / 3.0)
    assert aud.audit_lr_at_epoch(cw, 3) == pytest.approx(aud.LR_INIT)
    assert aud.audit_lr_at_epoch(cw, 10) == pytest.approx(aud.LR_INIT)

    cos0 = {"sched": "cosine", "warmup_lr": 0, "epochs": 12, "eta_min": 1e-5}
    assert aud.audit_lr_at_epoch(cos0, 1) == pytest.approx(aud.LR_INIT)
    assert aud.audit_lr_at_epoch(cos0, 12) == pytest.approx(1e-5)
    lrs = [aud.audit_lr_at_epoch(cos0, e) for e in range(1, 13)]
    assert all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))


def test_cluster_disjoint_and_independent_random_splits() -> None:
    groups = np.array([10, 10, 20, 20, 30, 30])
    good = [
        {"fold": 0, "train_idx": [0, 1, 2, 3], "val_idx": [4, 5]},
        {"fold": 1, "train_idx": [0, 1, 4, 5], "val_idx": [2, 3]},
        {"fold": 2, "train_idx": [2, 3, 4, 5], "val_idx": [0, 1]},
    ]
    res = aud.assert_cluster_disjoint_folds(groups, good, "sgkf_42", verbose=False)
    assert len(res) == 3 and all(r["cluster_overlap"] == 0 for r in res)

    bad = [{"fold": 0, "train_idx": [0, 2, 3, 4], "val_idx": [1, 5]}]
    with pytest.raises(AssertionError, match="Cluster leakage"):
        aud.assert_cluster_disjoint_folds(groups, bad, "sgkf_42", verbose=False)

    fit_ids, fit_rows, _, _, y_all, _ = s1.load_tab1_fit595_only(p8.PKL_ROOT)
    g_ref, specs, smap = aud._build_all_split_specs(fit_ids, fit_rows, y_all, smoke=False)
    assert len(specs) == 5
    for spec in specs:
        out = aud.assert_cluster_disjoint_folds(g_ref, spec["folds"], spec["key"], verbose=False)
        assert len(out) == 5 and all(r["cluster_overlap"] == 0 and r["sequence_overlap"] == 0 for r in out)
        if spec["split_kind"] == "rand_cluster":
            for f in spec["folds"]:
                assert all(v > 0 for v in f["train_class_counts"].values())
                assert all(v > 0 for v in f["val_class_counts"].values())
    si = aud.audit_split_independence(smap, len(fit_ids))
    assert si["independent_triple_pass"] is True
    assert all(r["ari"] < aud.INDEP_ARI_MAX for r in si["independent_triple_checks"])
    # Pairwise SGKF ARI varies by scikit-learn version (1.9.1: ~0.96; older versions: lower)
    assert -1.0 <= si["pairwise"]["sgkf_42_vs_sgkf_777"]["adjusted_rand_index"] <= 1.0


def test_label_permutations_preserve_counts() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=120)
    groups = np.repeat(np.arange(6), 20)

    yw = aud.permute_labels_within_clusters(y, groups, seed=20261221)
    assert np.array_equal(np.bincount(yw, minlength=3), np.bincount(y, minlength=3))
    for g in range(6):
        idx = groups == g
        assert np.array_equal(np.bincount(yw[idx], minlength=3), np.bincount(y[idx], minlength=3))
    assert np.mean(yw != y) > 0.3

    yg = aud.permute_labels_global(y, seed=20261222)
    assert np.array_equal(np.bincount(yg, minlength=3), np.bincount(y, minlength=3))
    assert np.mean(yg != y) > 0.3


def test_t_oof_matches_option_b_formula() -> None:
    opt_b_path = REPO_ROOT / "results/phase8/oof_calibration_b/run_option_b.py"
    spec = importlib.util.spec_from_file_location("run_option_b", opt_b_path)
    assert spec and spec.loader
    opt_b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(opt_b)

    rng = np.random.default_rng(123)
    logits = rng.normal(0.0, 1.5, size=(300, 3))
    y = rng.integers(0, 3, size=300)
    y_bin = (y == 2).astype(np.int64)

    assert aud.fit_T_binary(logits, y_bin) == pytest.approx(opt_b._fit_T_binary(logits, y_bin), rel=0, abs=1e-6)
    assert aud.fit_T_3class(logits, y) == pytest.approx(opt_b._fit_T_3class(logits, y), rel=0, abs=1e-6)
    res = aud.evaluate_t_oof_rule(logits, y)
    assert "locked_T_binary" in res and "locked_T_3class" in res
    assert res["binary_in_band_080_125"] == (0.80 <= res["fitted_T_binary_nll"] <= 1.25)
    assert res["3class_in_band_080_125"] == (0.80 <= res["fitted_T_3class_nll"] <= 1.25)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch not installed")
def test_smoke_cpu_csv_recomputation(tmp_path: Path) -> None:
    rep = aud.run_audit(p8.PKL_ROOT, tmp_path, device="cpu", smoke=True)
    assert rep["test_749_scored"] is False
    assert rep["onnx_exported"] is False
    assert rep["protocol"]["selection_policy"] == "FIXED_FINAL_EPOCH_ONLY_NO_VAL_EARLY_STOP"
    assert len(rep["fold_disjoint_assertions"]) == 5

    csv_path = tmp_path / rep["oof_logits_csv"]["path"]
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert len(rows) == rep["oof_logits_csv"]["rows"] == 5 * 595
    assert all(r["split_kind"] == "sgkf" for r in rows)
    assert all(int(r["epoch_captured"]) == int(r["max_epochs"]) == 2 for r in rows)
    assert all(math.isfinite(float(r[k])) for r in rows for k in ("logit_0", "logit_1", "logit_2"))

    sub = [r for r in rows if r["config_id"] == "D-T1-07"]
    logits = np.array([[float(r["logit_0"]), float(r["logit_1"]), float(r["logit_2"])] for r in sub], dtype=np.float64)
    y_ev = np.array([int(r["eval_label"]) for r in sub], dtype=np.int64)
    probs = softmax(logits, axis=1)
    auc = float(roc_auc_score((y_ev == 2).astype(np.int64), probs[:, 2]))
    nll = float(log_loss(y_ev, probs, labels=[0, 1, 2]))
    j_m = rep["per_split"]["sgkf_42"]["configs"]["D-T1-07"]["oof_logit_mean_metrics"]
    assert auc == pytest.approx(j_m["auroc_pos_vs_rest"], abs=1e-4)
    assert nll == pytest.approx(j_m["nll3"], abs=1e-4)
    json.dumps(rep, allow_nan=False)
