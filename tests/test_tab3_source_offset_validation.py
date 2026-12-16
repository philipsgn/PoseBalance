import numpy as np

from scripts.tab3_source_offset_validation import WINDOW_SIZE, project_with_offset
from scripts.tab3_multiview_validation import project_views
from src.tab3_coach.angles_2d import compute_angles_rehab2d


def test_source_offset_is_added_and_clipped_with_no_tail_fabrication():
    xyz = np.random.default_rng(19).normal(size=(80, 26, 3))
    clean = np.ones(80, dtype=bool)
    oracle = xyz[:70, :, :2].copy()
    raw = np.zeros((80, 9), dtype=np.float32)
    raw[:70] = compute_angles_rehab2d(oracle) + 22
    baseline, _ = project_views(xyz, clean)
    angles, eligible = project_with_offset(xyz, raw, clean, oracle)
    np.testing.assert_allclose(angles[:70], np.clip(baseline[:70] + 22, 0, 180), atol=1e-4)
    assert eligible[WINDOW_SIZE - 1:70].all() and not eligible[70:].any()


def test_source_offset_blocks_bad_frame_history_and_missing_source():
    xyz = np.random.default_rng(20).normal(size=(80, 26, 3))
    clean = np.ones(80, dtype=bool)
    clean[27] = False
    oracle = xyz[:, :, :2].copy()
    raw = compute_angles_rehab2d(oracle)
    oracle[35, 4] = np.nan
    angles, eligible = project_with_offset(xyz, raw, clean, oracle)
    assert np.isfinite(angles).all() and eligible[26].all() and eligible[56:].all()
    assert not eligible[27:35 + WINDOW_SIZE].any()
    assert not project_with_offset(xyz, raw, clean, None)[1].any()
