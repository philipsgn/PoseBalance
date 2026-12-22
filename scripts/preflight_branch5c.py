"""Pre-flight check for the exploratory Branch 5C AC n=3 measurement session."""
from __future__ import annotations

import argparse
import ctypes
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSION_PACK = REPO_ROOT / "results" / "branch5c" / "session_pack"
DEFAULT_DB_PATH = REPO_ROOT / "exports" / "branch5c_live.db"
DEFAULT_AASCE_IMAGES = (
    "sunhl-1th-02-Jan-2017-162 A AP.jpg",
    "sunhl-1th-20-Jul-2016-20 C AP.jpg",
    "sunhl-1th-30-Dec-2016-161 A AP.jpg",
)
EXPECTED_CSV_HEADERS = {
    "tab1_scans.csv": "participant,scan_index,shd_norm,phd_norm,trunk_tilt,abstained,signal_state",
    "tab3_reps.csv": "participant,exercise,self_count,system_count",
    "latency_summary.csv": "participant,session,frame,tab,model,power,source,ui_commit,accepted,full_path,server_ms,capture_to_paint_proxy_ms",
}


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def check_ac_power() -> dict[str, Any]:
    if sys.platform != "win32":
        return {"ok": False, "detail": f"Unsupported platform for AC probe: {sys.platform}"}
    status = _SystemPowerStatus()
    ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    if not ok:
        return {"ok": False, "detail": "GetSystemPowerStatus failed"}
    ac = int(status.ACLineStatus)
    label = {1: "AC_ONLINE", 0: "BATTERY"}.get(ac, f"UNKNOWN({ac})")
    return {"ok": ac == 1, "status": label, "battery_pct": int(status.BatteryLifePercent)}


def check_git_web_clean(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    dirty = subprocess.check_output(
        ["git", "status", "--short", "--", "web/"],
        cwd=repo_root,
        text=True,
    ).splitlines()
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        text=True,
    ).strip()
    return {
        "ok": len(dirty) == 0 and len(head) == 40,
        "ui_commit": head,
        "dirty_web_files": dirty,
    }


def check_isolated_db(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {"ok": True, "exists": False, "db_path": str(db_path), "row_counts": {}}
    counts: dict[str, int] = {}
    with sqlite3.connect(str(db_path)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for tbl in ("users", "spine_profiles", "screening_runs", "workout_sets"):
            if tbl in tables:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    total = sum(counts.values())
    return {"ok": total == 0, "exists": True, "db_path": str(db_path), "row_counts": counts}


def check_aasce_dev_images(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    splits_path = repo_root / "splits" / "aasce_group_splits.json"
    if not splits_path.is_file():
        return {"ok": False, "detail": f"Missing split file: {splits_path}"}
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    holdout = set(splits.get("holdout_filenames", []))
    overlap = [name for name in DEFAULT_AASCE_IMAGES if name in holdout]
    found: list[str] = []
    missing: list[str] = []
    candidate_roots = (repo_root / "dataset" / "AASCE" / "train", repo_root / "data" / "aasce")
    for fname in DEFAULT_AASCE_IMAGES:
        hit = next((base / fname for base in candidate_roots if (base / fname).is_file()), None)
        if hit is not None:
            found.append(str(hit))
        else:
            missing.append(fname)
    return {
        "ok": len(overlap) == 0 and len(missing) == 0,
        "found": found,
        "missing": missing,
        "holdout_overlap": overlap,
    }


def check_session_pack(session_pack: Path) -> dict[str, Any]:
    missing: list[str] = []
    bad_headers: dict[str, dict[str, str]] = {}
    for req in ("checklist.txt", "consent_vi.txt"):
        if not (session_pack / req).is_file():
            missing.append(req)
    for csv_name, expected in EXPECTED_CSV_HEADERS.items():
        path = session_pack / csv_name
        if not path.is_file():
            missing.append(csv_name)
            continue
        first = path.read_text(encoding="utf-8").splitlines()[0].strip() if path.read_text(encoding="utf-8").strip() else ""
        if first != expected:
            bad_headers[csv_name] = {"expected": expected, "actual": first}
    return {"ok": not missing and not bad_headers, "missing": missing, "bad_headers": bad_headers}


def check_server_health(server_url: str) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/api/health"
    try:
        with urlopen(url, timeout=5) as resp:
            status = int(resp.status)
            payload = json.loads(resp.read().decode("utf-8"))
        return {
            "ok": status == 200 and payload.get("status") == "ok",
            "url": url,
            "http_status": status,
            "models": payload.get("models"),
        }
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return {"ok": False, "url": url, "detail": str(exc)}


def run_preflight(
    *,
    session_pack: Path = DEFAULT_SESSION_PACK,
    db_path: Path = DEFAULT_DB_PATH,
    check_server: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {
        "ac_power": check_ac_power(),
        "git_web_clean": check_git_web_clean(repo_root),
        "isolated_db": check_isolated_db(db_path),
        "aasce_dev_images": check_aasce_dev_images(repo_root),
        "session_pack": check_session_pack(session_pack),
    }
    if check_server:
        checks["server_health"] = check_server_health(check_server)
    all_ok = all(bool(item.get("ok")) for item in checks.values())
    return {"ok": all_ok, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight checks for Branch 5C AC n=3 session.")
    parser.add_argument("--session-pack", type=Path, default=DEFAULT_SESSION_PACK)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--check-server", default=None, help="Optional base URL e.g. http://127.0.0.1:8765")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_preflight(
        session_pack=args.session_pack,
        db_path=args.db_path,
        check_server=args.check_server,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, item in report["checks"].items():
        tag = "PASS" if item.get("ok") else "FAIL"
        print(f"[{tag}] {name}: {json.dumps(item, ensure_ascii=False)}")
    print(f"PREFLIGHT: {'PASS' if report['ok'] else 'FAIL'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
