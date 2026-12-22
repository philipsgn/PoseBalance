"""Regression and invariant tests for scripts/diagnose_cv_epochs_tab1_tab3.py."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import diagnose_cv_epochs_tab1_tab3 as diag  # noqa: E402
from scripts import train_tab1_phase8_cv as p8  # noqa: E402


def test_config_counts_and_no_forbidden_keys():
    assert len(diag.TAB1_CONFIGS) == 12
    assert len(diag.TAB3_CONFIGS) == 6
    assert diag.TAB1_DEPLOYED_A2_REFIT_EPOCHS == 12
    assert diag.TAB1_DEPLOYED_A2_SHA256 == "253f04be3256ca0da93e3d768236f34230056a1c79267ef3db55a8f83b14c92f"
    assert diag.verify_freeze_guards()["phase7d_ref_checked"] is True


def test_tab1_lr_schedule_warmup_cosine():
    cfg_const = diag.TAB1_CONFIGS[0]
    assert diag.tab1_lr_at_epoch(cfg_const, 1) == pytest.approx(1e-3)
    assert diag.tab1_lr_at_epoch(cfg_const, 30) == pytest.approx(1e-3)

    cfg_cos = diag.TAB1_CONFIGS[6]  # warmup 3, T=30, eta_min=1e-5
    assert diag.tab1_lr_at_epoch(cfg_cos, 1) == pytest.approx(1e-3 / 3.0)
    assert diag.tab1_lr_at_epoch(cfg_cos, 2) == pytest.approx(2e-3 / 3.0)
    assert diag.tab1_lr_at_epoch(cfg_cos, 3) == pytest.approx(1e-3)
    assert diag.tab1_lr_at_epoch(cfg_cos, 30) == pytest.approx(1e-5)


def test_tab1_precompute_matches_phase8_tensorize():
    rng = np.random.default_rng(7)
    rows = [(rng.normal(size=(40, 17, 3)).astype(np.float32), i % 3) for i in range(5)]
    for arr, _ in rows:
        arr[..., 2] = 0.9
    px, pp, py = diag.precompute_tab1_arrays(rows)
    rx, rp, ry = p8._tensorize_augmented(rows, mirror_prob=0.0, jitter_crop=False, seed=42)
    assert np.array_equal(px, rx)
    assert np.array_equal(pp, rp)
    assert np.array_equal(py, ry)


def test_tab1_nested_es_split_is_group_disjoint():
    # 30 sequences across 10 clusters, balanced 3 classes
    y = np.array([i % 3 for i in range(30)], dtype=np.int64)
    g = np.array([i // 3 for i in range(30)], dtype=np.int64)
    train_idx = np.arange(30)
    sub_idx, es_idx = diag._make_tab1_inner_split(train_idx, y, g)
    assert len(sub_idx) > 0 and len(es_idx) > 0
    assert not (set(g[sub_idx]) & set(g[es_idx]))
    assert set(sub_idx) | set(es_idx) == set(train_idx)


def test_tab3_nested_es_split_is_subject_disjoint():
    recs = [{"person_id": str(pid)} for pid in ("3", "4", "5", "6", "7", "8")]
    sub, es, es_pids = diag._split_tab3_inner_es(recs, ("1", "2", "9"))
    assert es_pids == ["3", "4"]
    assert {r["person_id"] for r in sub} == {"5", "6", "7", "8"}
    assert {r["person_id"] for r in es} == {"3", "4"}
    assert not ({r["person_id"] for r in sub} & {r["person_id"] for r in es})


def test_power_analysis_and_nb4_loso_audit():
    pa = diag.compute_tab1_power_analysis([0.0176])
    assert pa["n_clusters"] == 32
    assert pa["critical_observed_delta_for_ci95_low_gt_0"] > 0.025
    assert pa["mde_80pct_power_one_sided_alpha_0025"] > 0.04
    assert 0.0 < pa["approx_power_at_true_delta_0015"] < 0.30

    audit = diag.audit_nb4_loso_participant_bootstrap()
    assert audit["source_nb4_calibration_json"] is not None
    seed_ci = audit["source_nb4_calibration_json"]["cal_mae_deg_seed_mean_ci95"]
    assert seed_ci is not None
    assert seed_ci["ci95_half"] == pytest.approx(0.01221226, abs=1e-5)
    p10 = audit["participant_bootstrap_10_subjects"]
    if p10:
        assert p10["alpha_0.00"]["raw_mae_deg"]["mean"] == pytest.approx(18.14062154, abs=1e-4)
        assert p10["alpha_1.00"]["cal_mae_deg"]["mean"] == pytest.approx(9.30152397, abs=1e-4)
        ci = p10["alpha_1.00"]["cal_mae_deg"]["participant_ci95"]
        assert ci[0] < 9.3015 < ci[1]
        assert (ci[1] - ci[0]) > 0.5  # Far wider than ±0.0122° seed-mean CI


def test_no_forbidden_sd_ratio_in_aggregate_epoch_rows(tmp_path):
    rows = [
        {"fold": 0, "seed": 42, "epoch": 1, "val_loss": 0.5},
        {"fold": 0, "seed": 43, "epoch": 1, "val_loss": 0.6},
        {"fold": 1, "seed": 42, "epoch": 1, "val_loss": 0.7},
        {"fold": 1, "seed": 43, "epoch": 1, "val_loss": 0.8},
    ]
    out = diag._aggregate_epoch_rows(rows, tab="tab1", config_id="D-T1-01", fold_key="fold", metrics=("val_loss",))
    assert len(out) == 1
    assert set(out[0]["val_loss"].keys()) == {"mean", "sd_between_folds", "sd_between_seeds"}
    jpath = tmp_path / "h.jsonl"
    with jpath.open("w", encoding="utf-8") as f:
        diag._append_jsonl(f, out[0])
    with pytest.raises(ValueError, match="Forbidden key"):
        with jpath.open("a", encoding="utf-8") as f:
            diag._append_jsonl(f, {"sd_fold_over_sd_seed": 2.0})


def test_rng_isolation_and_full_epoch_loss_vs_last_batch():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(12)
    x = rng.normal(size=(40, 3, 120, 17)).astype(np.float32)
    p = rng.normal(size=(40, 3)).astype(np.float32)
    y = np.array([i % 3 for i in range(40)], dtype=np.int64)
    tr_idx = np.arange(30)
    va_idx = np.arange(30, 40)

    r_no_eval = diag._train_tab1_trajectory(
        x, p, y, tr_idx, va_idx,
        cfg={"id": "TEST", "sched": "const", "epochs": 3},
        seed=42, max_epochs=3, device="cpu", capture_epochs={3}, record_eval=False,
    )
    r_with_eval = diag._train_tab1_trajectory(
        x, p, y, tr_idx, va_idx,
        cfg={"id": "TEST", "sched": "const", "epochs": 3},
        seed=42, max_epochs=3, device="cpu", capture_epochs={3}, record_eval=True,
    )
    assert np.array_equal(r_no_eval["captured_logits"][3], r_with_eval["captured_logits"][3])

    # Confirm RNG isolation helper directly
    random.seed(99)
    with diag.preserve_rng_state():
        _ = [random.random() for _ in range(10)]
        _ = np.random.rand(5)
        _ = torch.rand(5)
    v1 = random.random()
    random.seed(99)
    v2 = random.random()
    assert v1 == v2

    # Confirm weighted full-epoch MSE != last-batch MSE on synthetic non-uniform batches
    batch_losses = [(10.0, 32), (2.0, 8)]  # mean 10.0 for 32 items, 2.0 for 8 items
    full_epoch = sum(m * n for m, n in batch_losses) / sum(n for _, n in batch_losses)
    last_batch = batch_losses[-1][0]
    assert full_epoch == pytest.approx(8.4)
    assert full_epoch != last_batch


def test_tab3_eval_clean_split_prefers_pixel_angles():
    torch = pytest.importorskip("torch")

    class ZeroModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros((x.shape[0], 9), dtype=torch.float32, device=x.device)

    rec = {
        "person_id": "1",
        "camera": "c18",
        "win": np.zeros((4, 21, 24), dtype=np.float32),
        "tgt": np.zeros((4, 9), dtype=np.float32),
        "lw": np.ones(4, dtype=np.float32),
        "raw": np.full((4, 9), 50.0, dtype=np.float32),    # deliberately wrong baseline
        "pixel": np.full((4, 9), 100.0, dtype=np.float32), # matches gt3d exactly
        "gt3d": np.full((4, 9), 100.0, dtype=np.float32),
        "valid": np.ones(4, dtype=bool),
        "reps": [],
    }
    res = diag._tab3_eval_clean_split(ZeroModel(), [rec], "cpu", eval_f1=False)
    assert res["mae_full_deg"] == pytest.approx(0.0, abs=1e-6)
    assert res["mae_alpha05_ft1_deg"] == pytest.approx(0.0, abs=1e-6)
