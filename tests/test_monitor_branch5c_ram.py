"""Tests for Branch 5C app-wide RAM monitor and Tab 3 WebSocket debug_timing parity."""
from __future__ import annotations

import os

from scripts import monitor_branch5c_ram as ram


def test_summarize_samples_empty_and_peaks():
    empty = ram.summarize_samples([])
    assert empty["n_samples"] == 0
    assert empty["total_peak_rss_mb"] is None
    assert empty["python_server_seen"] is False

    samples = [
        {"elapsed_s": 0.0, "python_rss_mb": 250.0, "browser_rss_mb": 400.0, "total_rss_mb": 650.0, "python_alive": 1, "browser_alive": 4},
        {"elapsed_s": 1.0, "python_rss_mb": 420.5, "browser_rss_mb": 520.5, "total_rss_mb": 941.0, "python_alive": 1, "browser_alive": 5},
        {"elapsed_s": 2.0, "python_rss_mb": 300.0, "browser_rss_mb": 550.0, "total_rss_mb": 850.0, "python_alive": 1, "browser_alive": 5},
    ]
    summary = ram.summarize_samples(samples)
    assert summary["n_samples"] == 3
    assert summary["duration_s"] == 2.0
    assert summary["python_peak_rss_mb"] == 420.5
    assert summary["browser_peak_rss_mb"] == 550.0
    assert summary["total_peak_rss_mb"] == 941.0
    assert summary["total_mean_rss_mb"] == round((650.0 + 941.0 + 850.0) / 3.0, 2)
    assert summary["python_server_seen"] is True
    assert summary["browser_seen"] is True


def test_sample_once_explicit_current_pid_reports_positive_rss_on_windows():
    row = ram.sample_once(elapsed_s=0.5, server_pids=[os.getpid()], browser_exe="msedge.exe")
    assert row["python_match_mode"] == "explicit_pid"
    assert row["python_pids"] == [os.getpid()]
    if os.name == "nt":
        assert row["python_alive"] == 1
        assert row["python_rss_mb"] > 0.0
        assert row["total_rss_mb"] >= row["python_rss_mb"]


def test_ws_tab3_debug_timing_emits_stage_ms_only_when_strictly_true(tmp_path):
    from fastapi.testclient import TestClient
    from tests.test_web_api import _build_test_registry, _make_webcam_jpeg_bytes
    from web.app import create_app

    reg = _build_test_registry(tmp_path)
    jpeg_bytes = _make_webcam_jpeg_bytes()
    with TestClient(create_app(reg)) as client, client.websocket_connect("/ws/tab3/coach") as ws:
        guest = client.post("/api/auth/guest").json()
        tok, pid = guest["session_token"], guest["profile_id"]
        reg.store.save_screening_run(pid, "tab2_xray", {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 22.0})
        # Non-boolean string "true" must NOT enable debug_timing.
        ws.send_json(
            {
                "type": "config",
                "session_token": tok,
                "exercise_id": 2,
                "target_reps": 8,
                "use_calibrator": False,
                "advisory_acknowledged": True,
                "debug_timing": "true",
            }
        )
        _ = ws.receive_json()
        ws.send_bytes(jpeg_bytes)
        frame_off = ws.receive_json()
        assert frame_off["type"] == "tab3_frame"
        assert "stage_ms" not in frame_off

        # Explicit boolean True enables stage breakdown including calib_ms on full-path frame.
        ws.send_json(
            {
                "type": "config",
                "session_token": tok,
                "exercise_id": 2,
                "target_reps": 8,
                "use_calibrator": False,
                "advisory_acknowledged": True,
                "debug_timing": True,
            }
        )
        _ = ws.receive_json()
        ws.send_bytes(jpeg_bytes)
        frame_on = ws.receive_json()
        assert frame_on["type"] == "tab3_frame"
        stages = frame_on["stage_ms"]
        for key in ("decode", "pose", "calib", "rules"):
            assert key in stages
            assert stages[key] >= 0.0

        reg.store.save_screening_run(pid, "tab2_xray", {"film_scope_status": "FULL_SPINE_OK", "cobb_max_deg": 42.0})
        for config, image, paused in [
            ({"advisory_acknowledged": False}, jpeg_bytes, True),
            ({}, None, False),
        ]:
            import cv2
            import numpy as np
            ws.send_json({"type": "config", "session_token": tok, "debug_timing": True, **config})
            ws.receive_json()
            ws.send_bytes(image or cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes())
            frame = ws.receive_json()
            assert frame.get("coaching_paused_for_ack", False) is paused
            assert frame["quality_gate"]["accepted"] is paused
            assert "calib" not in frame["stage_ms"]
            for sample in (frame, frame_on):
                total = sum(sample["stage_ms"].get(k, 0) for k in ("decode", "pose", "rules", "calib"))
                assert abs(total - sample["latency_ms"]) <= 0.00051
        ws.send_json({"type": "config", "session_token": tok})
        ws.receive_json()
        ws.send_bytes(jpeg_bytes)
        assert "stage_ms" not in ws.receive_json()


def test_reload_worker_tree_and_browser(monkeypatch):
    monkeypatch.setattr(ram, "_win_list_processes", lambda: [
        (1, "uvicorn.exe", 0), (3, "python.exe", 2), (2, "python.exe", 1),
        (5, "python.exe", 0), (6, "msedge.exe", 0), (7, "msedge.exe", 6)])
    monkeypatch.setattr(ram, "_discover_uvicorn_pids_windows", lambda: [1])
    assert ram.discover_targets() == ([1, 2, 3], [6, 7], "uvicorn_cmdline")
