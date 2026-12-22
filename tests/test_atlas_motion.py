"""Regression checks for the offline Blender Studio exercise rig."""

from pathlib import Path
import importlib

import numpy as np
import pytest


@pytest.fixture
def atlas(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    if not (root / ".ruff_cache/studio/raw.npz").exists():
        pytest.skip("The local Blender Studio cage has not been extracted")
    pytest.importorskip("scipy")
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root / "scripts"))
    return importlib.import_module("atlas_m93")


@pytest.mark.parametrize("move", range(1, 12))
def test_atlas_loop_seam(atlas, move):
    from atlas_pose import cycle_frames

    first = atlas.rig(move, 0)[0]
    np.testing.assert_allclose(first, atlas.rig(move, 1)[0], atol=1e-6)
    prev = atlas.rig(move, 1 - 1 / cycle_frames(move))[0]
    assert np.linalg.norm(prev - first, axis=1).max() < 0.005


@pytest.mark.parametrize("move", [7, 8])
def test_contralateral_reach_without_pelvis_spike(atlas, move):
    initial = atlas.rig(move, 0)[0]
    for t, side in [(0.25, 1), (0.75, -1)]:
        peak = atlas.rig(move, t)[0]
        for part, direction in [
            (atlas.leg & (atlas.y < 0.1), side),
            (atlas.arm & (atlas.y < 0.88), -side),
        ]:
            travel = np.linalg.norm((peak - initial)[part], axis=1)
            moving = atlas.x[part] * direction > 0
            assert travel[moving].mean() > travel[~moving].mean() + 0.25
    for t in np.arange(16) / 16:
        v = atlas.rig(move, t)[0]
        left, right = atlas.edges
        assert np.linalg.norm(v[left] - v[right], axis=1).max() < 0.2


def test_pushup_both_hands_on_top_face(atlas):
    from atlas_pose import BENCH

    for t in np.arange(12) / 12:
        v = atlas.rig(3, t)[0]
        for side in (-1, 1):
            palm = v[atlas.arm & (atlas.y < 0.88) & (side * atlas.x > 0)]
            x, y, z = palm[palm[:, 1].argmin()]
            assert abs(y - BENCH) < 0.001
            assert abs(x) < 0.36 and abs(z - 0.72) < 0.191
