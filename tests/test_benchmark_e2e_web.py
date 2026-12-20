"""Unit and smoke tests for scripts/benchmark_e2e_web.py (Branch 5C harness)."""
from __future__ import annotations

import json
import os

import pytest

from scripts import benchmark_e2e_web as bench


def test_strict_gate_boundaries():
    assert not bench.summarize_latencies([35.0], gate_type="pass1")["gate_pass"]
    assert not bench.summarize_latencies([30.0] * 18 + [45.0] * 2, gate_type="pass1")["gate_pass"]
    assert bench.summarize_latencies([1000.0], gate_type="tab2")["gate_pass"]
    assert not bench.summarize_latencies([1000.001], gate_type="tab2")["gate_pass"]
    with pytest.raises(ValueError):
        bench.summarize_latencies([float("nan")], gate_type="pass1")


def test_private_session_and_missing_files(tmp_path):
    from types import SimpleNamespace
    sess = SimpleNamespace(get_session_options=lambda: SimpleNamespace(intra_op_num_threads=1))
    assert bench._ort_threads(SimpleNamespace(_session=sess)) == 1
    with pytest.raises(ValueError):
        bench._discover_xray_inputs([tmp_path / "missing.png"])


def test_xray_read_per_call_and_rejection(tmp_path, monkeypatch):
    from tests.test_web_api import _build_test_registry
    path = tmp_path / "sample.jpg"
    path.write_bytes(b"bad upload")
    items, synthetic = bench._discover_xray_inputs([path])
    assert not synthetic
    reads = []
    read = type(path).read_bytes

    def observe(p):
        if p == path:
            reads.append(p)
        return read(p)

    monkeypatch.setattr(type(path), "read_bytes", observe)
    report = bench.benchmark_tab2_http(_build_test_registry(tmp_path), xray_items=items, warmup=1, runs=2)
    assert len(reads) == 4  # warmup + two timed reads + provenance hash
    assert report["error_runs"] == 2 and report["warmup_errors"] == 1
    assert report["cobb_runs"] == 0 and not report["full_path_observed"]


def test_summarize_latencies_pass1_and_tab2_boundaries():
    empty = bench.summarize_latencies([], gate_type="pass1")
    assert empty["n"] == 0
    assert empty["gate_pass"] is False

    pass1_ok = bench.summarize_latencies([28.0, 30.0, 32.0, 34.0, 40.0], gate_type="pass1")
    assert pass1_ok["n"] == 5
    assert pass1_ok["median_ms"] == 32.0
    assert pass1_ok["mean_ms"] == 32.8
    assert pass1_ok["p95_ms"] < 45.0
    assert pass1_ok["gate_pass"] is True

    pass1_fail_p95 = bench.summarize_latencies([20.0] * 18 + [60.0, 60.0], gate_type="pass1")
    assert pass1_fail_p95["median_ms"] == 20.0
    assert pass1_fail_p95["mean_ms"] == 24.0
    assert pass1_fail_p95["p95_ms"] > 45.0
    assert pass1_fail_p95["gate_pass"] is False

    tab2_ok = bench.summarize_latencies([400.0, 500.0, 1000.0], gate_type="tab2")
    assert tab2_ok["gate_pass"] is True

    tab2_fail = bench.summarize_latencies([900.0, 1050.0], gate_type="tab2")
    assert tab2_fail["gate_pass"] is False


def test_get_process_rss_mb_positive_on_windows():
    rss = bench.get_process_rss_mb()
    if os.name == "nt":
        assert isinstance(rss, float)
        assert rss > 0.0
    else:
        assert rss is None or rss > 0.0


def test_benchmark_pass1_and_tab2_smoke_with_mock_registry(tmp_path):
    from tests.test_web_api import _build_test_registry, _make_webcam_jpeg_bytes

    reg = _build_test_registry(tmp_path)
    frame_jpeg = _make_webcam_jpeg_bytes()

    t1 = bench.benchmark_pass1_ws(
        reg,
        ws_path="/ws/tab1/posture",
        config_msg={"type": "config", "debug_timing": True},
        frame_jpeg=frame_jpeg,
        warmup=1,
        frames=3,
        synthetic_input=True,
        input_label="fixture.jpg",
    )
    t3 = bench.benchmark_pass1_ws(
        reg,
        ws_path="/ws/tab3/coach",
        config_msg={
            "type": "config",
            "exercise_id": 2,
            "target_reps": 8,
            "cobb_deg": 22.0,
            "use_calibrator": False,
            "advisory_acknowledged": True,
        },
        frame_jpeg=frame_jpeg,
        warmup=1,
        frames=3,
        synthetic_input=True,
        input_label="fixture.jpg",
    )
    xray_items = [bench._make_synthetic_xray_png(width=256, height=512)]
    t2 = bench.benchmark_tab2_http(reg, xray_items=xray_items, warmup=1, runs=2, synthetic_input=True)
    assert not t2["file_read_timed"] and not t2["full_path_observed"]
    assert t3["completed_frames"] == 3

    for sec, expected_n in ((t1, 3), (t3, 3), (t2, 2)):
        assert sec["n"] == expected_n
        assert isinstance(sec["mean_ms"], float)
        assert isinstance(sec["median_ms"], float)
        assert isinstance(sec["p95_ms"], float)
        assert isinstance(sec["gate_pass"], bool)
        assert sec["synthetic_input"] is True
        json.dumps(sec)
