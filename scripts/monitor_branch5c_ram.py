"""Whole-app RAM monitor for Branch 5C live Focus Studio sessions (Windows / stdlib).

Samples WorkingSetSize (RSS) for the PoseBalance Python/uvicorn server process(es)
and all ``msedge.exe`` browser processes at a fixed interval, recording per-process
sums, peak totals, and elapsed timestamps to JSON. Windows ctypes only.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import math
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TH32CS_SNAPPROCESS = 0x00000002


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def _win_rss_bytes(pid: int) -> int | None:
    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    mem_fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
    mem_fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    mem_fn.restype = wintypes.BOOL

    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        if not mem_fn(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize)
    finally:
        k32.CloseHandle(handle)


def _win_list_processes() -> list[tuple[int, str, int]]:
    if os.name != "nt":
        return []
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    invalid = ctypes.c_void_p(-1).value
    if not snap or snap == invalid:
        return []
    items: list[tuple[int, str, int]] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            items.append((int(entry.th32ProcessID), str(entry.szExeFile).lower(), int(entry.th32ParentProcessID)))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return items


def _discover_uvicorn_pids_windows() -> list[int]:
    if os.name != "nt":
        return []
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe' OR Name='uvicorn.exe'\" "
        "| Where-Object { $_.CommandLine -match 'uvicorn' -and $_.CommandLine -match 'web\\.app:app\\b' } "
        "| Select-Object -ExpandProperty ProcessId",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, encoding='ascii', timeout=5,
                                      creationflags=subprocess.CREATE_NO_WINDOW)
        pids: list[int] = []
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit():
                pids.append(int(line))
        return sorted(set(pids))
    except Exception:
        return []


def discover_targets(
    *,
    server_pids: list[int] | None = None,
    match_all_python: bool = False,
    browser_exe: str = "msedge.exe",
) -> tuple[list[int], list[int], str]:
    """Return (python_pids, browser_pids, python_match_mode)."""
    browser_target = browser_exe.lower()
    processes = _win_list_processes()
    if server_pids:
        py_pids = sorted(set(int(p) for p in server_pids))
        py_mode = "explicit_pid"
    elif match_all_python:
        py_pids = sorted(pid for pid, name, _ in processes if name in ("python.exe", "pythonw.exe"))
        py_mode = "all_python_processes"
    else:
        py_pids = _discover_uvicorn_pids_windows()
        py_mode = "uvicorn_cmdline"

    # Reload workers can have only multiprocessing.spawn in their command line.
    family = set(py_pids)
    while True:
        children = {pid for pid, name, parent in processes
                    if parent in family and name in ("python.exe", "pythonw.exe", "uvicorn.exe")}
        if children <= family:
            break
        family.update(children)
    py_pids = sorted(family)
    br_pids = sorted(pid for pid, name, _ in processes if name == browser_target)
    return py_pids, br_pids, py_mode


def _sum_rss_mb(pids: list[int]) -> tuple[float, int]:
    total = 0
    alive = 0
    for pid in pids:
        rss = _win_rss_bytes(pid)
        if rss is not None:
            total += rss
            alive += 1
    return round(total / (1024.0 * 1024.0), 2), alive


def sample_once(
    *,
    elapsed_s: float,
    server_pids: list[int] | None = None,
    match_all_python: bool = False,
    browser_exe: str = "msedge.exe",
) -> dict[str, Any]:
    """Capture one app-wide RSS sample in MiB."""
    py_pids, br_pids, py_mode = discover_targets(
        server_pids=server_pids,
        match_all_python=match_all_python,
        browser_exe=browser_exe,
    )
    py_mb, py_alive = _sum_rss_mb(py_pids)
    br_mb, br_alive = _sum_rss_mb(br_pids)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(float(elapsed_s), 2),
        "python_match_mode": py_mode,
        "python_pids": py_pids,
        "python_alive": py_alive,
        "python_rss_mb": py_mb,
        "browser_exe": browser_exe,
        "browser_pids": br_pids,
        "browser_alive": br_alive,
        "browser_rss_mb": br_mb,
        "total_rss_mb": round(py_mb + br_mb, 2),
    }


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate peak and mean RSS across collected samples."""
    if not samples:
        return {
            "n_samples": 0,
            "duration_s": 0.0,
            "python_peak_rss_mb": None,
            "browser_peak_rss_mb": None,
            "total_peak_rss_mb": None,
            "total_mean_rss_mb": None,
            "python_server_seen": False,
            "browser_seen": False,
        }
    py_vals = [float(s["python_rss_mb"]) for s in samples]
    br_vals = [float(s["browser_rss_mb"]) for s in samples]
    tot_vals = [float(s["total_rss_mb"]) for s in samples]
    return {
        "n_samples": len(samples),
        "duration_s": round(float(samples[-1]["elapsed_s"]), 2),
        "python_peak_rss_mb": round(max(py_vals), 2),
        "browser_peak_rss_mb": round(max(br_vals), 2),
        "total_peak_rss_mb": round(max(tot_vals), 2),
        "total_mean_rss_mb": round(sum(tot_vals) / len(tot_vals), 2),
        "python_server_seen": any(int(s.get("python_alive", 0)) > 0 for s in samples),
        "browser_seen": any(int(s.get("browser_alive", 0)) > 0 for s in samples),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Branch 5C Whole-App RAM Monitor (uvicorn + Edge).")
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--duration-s", type=float, default=0.0, help="0 = run until Ctrl+C")
    parser.add_argument("--server-pid", type=int, nargs="*", default=None)
    parser.add_argument("--match-all-python", action="store_true")
    parser.add_argument("--browser-exe", type=str, default="msedge.exe")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "results" / "branch5c" / "ram_session.json",
    )
    args = parser.parse_args(argv)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    if not math.isfinite(args.interval_s) or args.interval_s < 0.1 or not math.isfinite(args.duration_s) or args.duration_s < 0:
        parser.error("Require interval >= 0.1 and duration >= 0, both finite")
    auto = not args.server_pid and not args.match_all_python
    roots = _discover_uvicorn_pids_windows() if auto else args.server_pid
    started = time.monotonic()
    print(f"Monitoring RAM (browser={args.browser_exe}, interval={args.interval_s}s). Press Ctrl+C to stop and save...")
    try:
        while True:
            elapsed = time.monotonic() - started
            row = sample_once(
                elapsed_s=elapsed,
                server_pids=roots,
                match_all_python=args.match_all_python,
                browser_exe=args.browser_exe,
            )
            if auto:
                row["python_match_mode"] = "uvicorn_cmdline"
                if not row["python_alive"]:
                    roots = None
                elif not roots:
                    roots = row["python_pids"]
            samples.append(row)
            print(
                f"  t={row['elapsed_s']:6.1f}s | python={row['python_rss_mb']:6.1f} MiB "
                f"({row['python_alive']}) | {args.browser_exe}={row['browser_rss_mb']:6.1f} MiB "
                f"({row['browser_alive']}) | total={row['total_rss_mb']:6.1f} MiB",
                flush=True,
            )
            if args.duration_s > 0.0 and elapsed >= args.duration_s:
                break
            deadline = elapsed + args.interval_s
            if args.duration_s:
                deadline = min(deadline, args.duration_s)
            time.sleep(max(0, started + deadline - time.monotonic()))
    except KeyboardInterrupt:
        print("\nStopping monitor and saving report...")

    summary = summarize_samples(samples)
    report = {
        "schema_version": "branch5c_ram_v1",
        "started_utc": samples[0]["timestamp_utc"] if samples else datetime.now(timezone.utc).isoformat(),
        "interval_s": args.interval_s,
        "browser_exe": args.browser_exe,
        "note": "WorkingSetSize sum across matched Python uvicorn/web.app PIDs and all browser processes; includes OS shared pages.",
        "summary": summary,
        "samples": samples,
    }
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Saved RAM report: {args.output_json} | total_peak={summary['total_peak_rss_mb']} MiB "
        f"(python_peak={summary['python_peak_rss_mb']} MiB, browser_peak={summary['browser_peak_rss_mb']} MiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
