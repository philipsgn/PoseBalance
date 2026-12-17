"""Preflight contracts for the frozen FT-1 full-cohort deployment refit."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_tab3_ft1_deployment import make_probe
from scripts.tab3_ft1_deployment_fit import check_deployment_lock, validate_locked_roster


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/2026-12-14/ft1_aspect_inner"
_LOCK_FILES_PRESENT = (
    (RESULTS / "deployment_refit/deployment_lock.json").is_file()
    and (RESULTS / "outer_checkpoint_fallback/locked_protocol.json").is_file()
)


def test_export_probe_has_contract_shape_and_one_hot_exercise():
    probe = make_probe()
    assert probe.shape == (257, 21, 24)
    assert np.isfinite(probe).all()
    np.testing.assert_allclose(probe[:, :, 18:24].sum(axis=2), 1.0)
    assert ((probe[:, :, :18] >= 0) & (probe[:, :, :18] <= 1)).all()


@pytest.mark.skipif(not _LOCK_FILES_PRESENT, reason="Local ignored Phase 4 FT-1 lock artifacts unavailable")
def test_deployment_recipe_lock_is_exact():
    lock = check_deployment_lock(
        RESULTS / "deployment_refit/deployment_lock.json",
        RESULTS / "outer_checkpoint_fallback/locked_protocol.json",
    )
    assert lock["training"] == {
        "seeds": [42, 123, 777], "deploy_seed": 42, "epochs": 12, "batch_size": 512,
        "people": 10, "views": 130, "fit_count": 3, "eligible_frames_per_fit": 253563,
        "steps_per_fit": 5952, "samples_per_fit": 3042756,
    }
    assert lock["outer_rescore_allowed"] is False


@pytest.mark.skipif(not _LOCK_FILES_PRESENT, reason="Local ignored Phase 4 FT-1 lock artifacts unavailable")
def test_deployment_recipe_rejects_seed_or_fit_budget_drift(tmp_path):
    original = json.loads((RESULTS / "deployment_refit/deployment_lock.json").read_text())
    outer = RESULTS / "outer_checkpoint_fallback/locked_protocol.json"
    altered = json.loads(json.dumps(original))
    altered["training"]["seeds"] = [42]
    candidate = tmp_path / "bad_lock.json"
    candidate.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="freeze"):
        check_deployment_lock(candidate, outer)


def test_locked_roster_counts_people_not_recordings():
    ids = {f"recording-{i:02d}": f"person-{i % 10}" for i in range(65)}
    validate_locked_roster(ids, list(range(60)), 10)
    with pytest.raises(ValueError, match="ten people"):
        validate_locked_roster(ids, list(range(60)), 11)
