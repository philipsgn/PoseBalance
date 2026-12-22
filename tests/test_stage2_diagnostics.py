"""Regression and invariant tests for Stage 2 diagnostic scripts."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import diagnose_stage2_tab1_tab3 as s2a  # noqa: E402
from scripts import diagnose_cv_epochs_tab2 as s2b  # noqa: E402


def test_tab1_rep_configs_and_mean_logit_probs():
    assert s2a.SPLIT_SEEDS == (42, 777, 2026)
    roles = {c["id"]: c["role"] for c in s2a.TAB1_REP_CONFIGS}
    assert roles == {
        "A2_E12_CONTROL": "control",
        "D-T1-07": "primary",
        "D-T1-S20": "sensitivity",
        "D-T1-S25": "sensitivity",
    }
    l1 = np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    l2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    probs = s2a._mean_logit_probs({42: l1, 43: l2})
    # Mean logits = [[0, 0, 1], [1, 0, 0]]
    exp_0 = np.exp([0.0, 0.0, 1.0]) / np.sum(np.exp([0.0, 0.0, 1.0]))
    assert np.allclose(probs[0], exp_0, atol=1e-6)


def test_tab1_pooled_3split_bootstrap_replication_rule():
    rng = np.random.default_rng(123)
    y = np.array([0] * 40 + [1] * 10 + [2] * 10, dtype=np.int64)
    groups = np.repeat(np.arange(12), 5)

    def _make_probs(strength: float):
        logits = rng.normal(scale=0.3, size=(len(y), 3))
        logits[y == 2, 2] += strength
        logits[y == 1, 1] += 0.5
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        return ex / ex.sum(axis=1, keepdims=True)

    # Strong positive gain on all 3 splits -> replicated=True
    rec_pass = {
        sp: {"groups": groups, "y": y, "probs": {"A2_E12_CONTROL": _make_probs(0.5), "D-T1-07": _make_probs(3.0)}}
        for sp in s2a.SPLIT_SEEDS
    }
    res_pass = s2a._tab1_pooled_3split_bootstrap(rec_pass, "D-T1-07", n_boot=200, seed=7)
    assert res_pass["replicated_primary_rule"] is True

    # Negative on one split -> replicated=False even if others are positive
    rec_fail = {
        42: {"groups": groups, "y": y, "probs": {"A2_E12_CONTROL": _make_probs(0.5), "D-T1-07": _make_probs(3.0)}},
        777: {"groups": groups, "y": y, "probs": {"A2_E12_CONTROL": _make_probs(3.0), "D-T1-07": _make_probs(0.2)}},
        2026: {"groups": groups, "y": y, "probs": {"A2_E12_CONTROL": _make_probs(0.5), "D-T1-07": _make_probs(3.0)}},
    }
    res_fail = s2a._tab1_pooled_3split_bootstrap(rec_fail, "D-T1-07", n_boot=200, seed=7)
    assert res_fail["replicated_primary_rule"] is False


def test_tab2_e100_skip_rule():
    n30 = {0: 0.010, 1: 0.011, 2: 0.012, 3: 0.010, 4: 0.013}
    # 2/5 worse -> do NOT skip
    skip_no, worse_no = s2b.should_skip_e100(n30, {0: 0.011, 1: 0.012, 2: 0.011, 3: 0.009, 4: 0.012})
    assert skip_no is False and worse_no == [0, 1]
    # 3/5 worse -> SKIP E=100
    skip_yes, worse_yes = s2b.should_skip_e100(n30, {0: 0.011, 1: 0.012, 2: 0.013, 3: 0.009, 4: 0.012})
    assert skip_yes is True and worse_yes == [0, 1, 2]
