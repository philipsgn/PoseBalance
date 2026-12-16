import io
import json

import numpy as np

from scripts.tab3_multiview_validation import BatchYawReplacement, WINDOW_SIZE, project_views


def test_projection_masks_entire_causal_history():
    xyz = np.random.default_rng(4).normal(size=(80, 26, 3))
    clean = np.ones(80, dtype=bool)
    clean[32] = False
    angles, eligible = project_views(xyz, clean)
    assert angles.shape == (80, 4, 9)
    assert not eligible[:WINDOW_SIZE - 1].any()
    assert not eligible[32:32 + WINDOW_SIZE].any()
    assert eligible[32 + WINDOW_SIZE:].all()
    assert np.isfinite(angles).all()
    assert not project_views(np.zeros_like(xyz), clean)[1].any()


def test_batch_replacement_keeps_size_confidence_and_unchanged_rows():
    n = 50
    projected = np.zeros((n, 4, 9), dtype=np.float32)
    projected[:, 2] = 90
    eligible = np.zeros((n, 4), dtype=bool)
    eligible[20:, 2] = True
    ground_truth = np.full((n, 9), 140, dtype=np.float32)
    ledger = io.StringIO()
    replace = BatchYawReplacement(projected, eligible, ground_truth, 42, ledger)
    ids = np.arange(20, 32)
    x = np.ones((len(ids), WINDOW_SIZE, 24), dtype=np.float32)
    y = np.zeros((len(ids), 9), dtype=np.float32)
    replace(ids, x, y)
    changed = y[:, 0] != 0
    np.testing.assert_equal(y[changed], np.full((3, 9), 50, dtype=np.float32))
    assert np.all(x[changed, :, :9] == 0.5)
    assert np.all(x[:, :, 9:] == 1) and np.all(x[~changed] == 1)
    replace.save_stats("job")
    assert json.loads(ledger.getvalue()) == {"job": "job", "steps": 1, "samples": 12,
                                             "replaced": 3, "yaw_counts": [0, 0, 3, 0]}
