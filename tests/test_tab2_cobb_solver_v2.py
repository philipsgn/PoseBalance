"""Unit tests for versioned Tab 2 cobb_solver_v2 (centerline spline w=7, p=3 + geom warning)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts import audit_tab2_solver_cv384 as solv
from src.tab2_xray.cobb_solver_v2 import (
    MODE_BASELINE,
    MODE_SPLINE,
    SOLVER_ENV_VAR,
    compute_cobb_v2_output,
    count_geom_violations,
    resolve_cobb_solver_mode,
    solve_centerline_spline_cobb,
)


def _synthetic_spine(curve_amp_px: float = 0.0) -> np.ndarray:
    """Create clean 17x4 vertebral corners forming a smooth S/C curve."""
    ys = np.linspace(40.0, 460.0, 17)
    xs = 128.0 + curve_amp_px * np.sin(np.linspace(0.0, np.pi, 17))
    pts = np.zeros((17, 4, 2), dtype=np.float64)
    for i, (cx, cy) in enumerate(zip(xs, ys)):
        pts[i, 0] = [cx - 12.0, cy - 8.0]  # TL
        pts[i, 1] = [cx + 12.0, cy - 8.0]  # TR
        pts[i, 2] = [cx - 12.0, cy + 8.0]  # BL
        pts[i, 3] = [cx + 12.0, cy + 8.0]  # BR
    return pts.reshape(68, 2)


def test_spline_matches_cv384_audit_implementation():
    pts = _synthetic_spine(curve_amp_px=28.0)
    expected = solv.solve_cobb_variant(pts, "centerline_spline_inflection")
    actual = solve_centerline_spline_cobb(pts)
    assert actual == pytest.approx(expected, abs=1e-9)


def test_geom_violations_clean_vs_corrupted():
    clean = _synthetic_spine(curve_amp_px=12.0)
    gc = count_geom_violations(clean)
    assert gc["total_violations"] == 0
    assert gc["warning_triggered"] is False
    assert gc["warning_vi"] is None

    # Swap vertical order of two vertebrae
    bad = clean.reshape(17, 4, 2).copy()
    bad[5], bad[6] = bad[6].copy(), bad[5].copy()
    gb = count_geom_violations(bad.reshape(68, 2))
    assert gb["n_order_inv"] >= 1
    assert gb["total_violations"] >= 1
    assert gb["warning_triggered"] is True
    assert gb["warning_vi"] is not None


def test_mode_resolution_env_and_invalid(monkeypatch):
    monkeypatch.delenv(SOLVER_ENV_VAR, raising=False)
    # Default must remain baseline_raw_max until centerline spline is explicitly approved for production.
    assert resolve_cobb_solver_mode() == MODE_BASELINE

    monkeypatch.setenv(SOLVER_ENV_VAR, MODE_SPLINE)
    assert resolve_cobb_solver_mode() == MODE_SPLINE

    monkeypatch.setenv(SOLVER_ENV_VAR, "unknown_mode")
    with pytest.raises(ValueError, match=SOLVER_ENV_VAR):
        resolve_cobb_solver_mode()


def test_compute_cobb_v2_output_labels_and_fallback():
    pts = _synthetic_spine(curve_amp_px=20.0)
    out_sp = compute_cobb_v2_output(pts, width=256, height=512, mode=MODE_SPLINE)
    assert out_sp["solver_version"] == "cobb_solver_v2"
    assert out_sp["classical_cobb"] is False
    assert out_sp["cobb_definition_label_vi"] == "Cobb ước lượng theo đường tâm"
    assert out_sp["spline_params"] == {"window_length": 7, "polyorder": 3, "mode": "interp"}
    assert "geom_check" in out_sp

    out_bl = compute_cobb_v2_output(pts, width=256, height=512, mode=MODE_BASELINE)
    assert out_bl["solver_mode"] == MODE_BASELINE
    assert out_bl["classical_cobb"] is True
    assert "geom_check" in out_bl
