"""Unit and round-trip tests for Branch 5C preflight and export ingestion tools."""
from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import ingest_branch5c_exports as ingest
from scripts import preflight_branch5c as preflight


def test_preflight_isolated_db_and_aasce_non_holdout(tmp_path: Path) -> None:
    empty_db = tmp_path / "clean.db"
    assert preflight.check_isolated_db(empty_db)["ok"] is True

    dirty_db = tmp_path / "dirty.db"
    with sqlite3.connect(dirty_db) as conn:
        conn.execute("CREATE TABLE users (user_id TEXT)")
        conn.execute("INSERT INTO users VALUES ('u1')")
    dirty = preflight.check_isolated_db(dirty_db)
    assert dirty["ok"] is False and dirty["row_counts"]["users"] == 1

    aasce = preflight.check_aasce_dev_images(REPO_ROOT)
    assert aasce["holdout_overlap"] == []
    assert isinstance(aasce["found"], list)

    pack = preflight.check_session_pack(REPO_ROOT / "results" / "branch5c" / "session_pack")
    assert pack["ok"] is True


def test_preflight_ac_power_and_git_web_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(preflight, "check_ac_power", lambda: {"ok": False, "status": "BATTERY"})
    monkeypatch.setattr(preflight, "check_git_web_clean", lambda _r: {"ok": True, "ui_commit": "a" * 40, "dirty_web_files": []})
    res = preflight.run_preflight(
        session_pack=REPO_ROOT / "results" / "branch5c" / "session_pack",
        db_path=tmp_path / "fresh.db",
        repo_root=REPO_ROOT,
    )
    assert res["ok"] is False
    assert res["checks"]["ac_power"]["ok"] is False
    assert res["checks"]["git_web_clean"]["ok"] is True


def test_ingest_tab1_tab3_missing_latency_duplicate_and_roundtrip(tmp_path: Path) -> None:
    csv_path = tmp_path / "latency_summary.csv"
    t1_json = tmp_path / "t1_s1.json"
    t1_json.write_text(
        json.dumps(
            {
                "rows": [
                    {"accepted": True, "gait_score": False, "server_ms": 18.5, "capture_to_paint_proxy_ms": 42.1},
                    {"accepted": True, "gait_score": True, "server_ms": 99.0, "capture_to_paint_proxy_ms": 120.0},
                    {"accepted": False, "gait_score": False, "server_ms": 12.2, "capture_to_paint_proxy_ms": 30.4},
                ]
            }
        ),
        encoding="utf-8",
    )
    t3_json = tmp_path / "t3_s1.json"
    t3_json.write_text(
        json.dumps(
            {
                "rows": [
                    {"accepted": True, "full_path": True, "server_ms": 21.0, "capture_to_paint_proxy_ms": 48.0},
                    {"accepted": False, "full_path": False, "server_ms": 10.5, "capture_to_paint_proxy_ms": 25.5},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Dry run does not write file.
    dry = ingest.ingest_files([t1_json], participant="1", tab="1", csv_path=csv_path, ui_commit="b" * 40, dry_run=True)
    assert dry["rows_added"] == 2 and not csv_path.exists()

    # Tab 1 skips gait_score=True and sets full_path=accepted.
    r1 = ingest.ingest_files([t1_json], participant="1", tab="1", csv_path=csv_path, ui_commit="b" * 40)
    assert r1["rows_added"] == 2 and r1["missing_latency_rows"] == 0

    # Duplicate session raises ValueError.
    with pytest.raises(ValueError, match="Duplicate"):
        ingest.ingest_files([t1_json], participant="1", tab="1", csv_path=csv_path, ui_commit="b" * 40)

    # Tab 3 keeps rejected frames & reads full_path directly.
    r3 = ingest.ingest_files([t3_json], participant="1", tab="3", csv_path=csv_path, ui_commit="b" * 40)
    assert r3["rows_added"] == 2

    # Missing latency stays blank (never fabricated 0).
    miss_rows, miss_cnt = ingest.convert_export_to_rows(
        {"rows": [{"accepted": True, "full_path": True, "server_ms": None, "capture_to_paint_proxy_ms": 15.0}]},
        participant="2",
        session="s_miss",
        tab="3",
        ui_commit="b" * 40,
    )
    assert miss_cnt == 1 and miss_rows[0]["server_ms"] == ""

    # Round-trip with analyze_branch5c_repeatability.py (requires 3 participants, >=5 scans each, Squats + Arm V-W).
    for pid in ("2", "3"):
        ingest.ingest_files([t1_json], participant=pid, tab="1", csv_path=csv_path, ui_commit="b" * 40)
        ingest.ingest_files([t3_json], participant=pid, tab="3", csv_path=csv_path, ui_commit="b" * 40)

    scan_lines = ["participant,scan_index,shd_norm,phd_norm,trunk_tilt,abstained,signal_state"]
    for p_idx, pid in enumerate(("1", "2", "3")):
        for s_idx in range(1, 6):
            scan_lines.append(f"{pid},{s_idx},{0.02 + p_idx * 0.01 + s_idx * 0.001:.4f},{0.01 + s_idx * 0.001:.4f},{1.0 + p_idx * 0.5 + s_idx * 0.1:.2f},0,NO_SIGNAL")
    (tmp_path / "tab1_scans.csv").write_text("\n".join(scan_lines) + "\n", encoding="utf-8")
    (tmp_path / "tab3_reps.csv").write_text(
        "participant,exercise,self_count,system_count\n"
        "1,Squats,8,8\n1,Arm V-W,9,9\n"
        "2,Squats,9,8\n2,Arm V-W,8,8\n"
        "3,Squats,8,9\n3,Arm V-W,10,9\n",
        encoding="utf-8",
    )
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12
    assert [r["full_path"] for r in rows if r["participant"] == "1" and r["tab"] == "1"] == ["1", "0"]
    assert [r["full_path"] for r in rows if r["participant"] == "1" and r["tab"] == "3"] == ["1", "0"]

    proc = subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / "scripts" / "analyze_branch5c_repeatability.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert "1Full" in parsed["latency"] and "3Full" in parsed["latency"]
    assert parsed["latency"]["1Full"]["gate_pass"] is True
    assert parsed["latency"]["3Full"]["gate_pass"] is True
