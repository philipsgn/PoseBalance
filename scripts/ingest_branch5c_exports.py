"""Ingest exported Tab 1 / Tab 3 browser JSON timing logs into latency_summary.csv."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "results" / "branch5c" / "session_pack" / "latency_summary.csv"
CSV_COLUMNS = [
    "participant",
    "session",
    "frame",
    "tab",
    "model",
    "power",
    "source",
    "ui_commit",
    "accepted",
    "full_path",
    "server_ms",
    "capture_to_paint_proxy_ms",
]


def _format_num(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(num) or num < 0:
        return ""
    return f"{num:.6g}"


def _resolve_ui_commit(explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    dirty = subprocess.check_output(
        ["git", "status", "--short", "--", "web/"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    if dirty:
        raise RuntimeError(f"web/ has uncommitted changes; commit UI first or pass --ui-commit explicitly: {dirty}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def convert_export_to_rows(
    payload: dict[str, Any],
    *,
    participant: str,
    session: str,
    tab: str,
    ui_commit: str,
    model: str = "Full",
    power: str = "AC",
    source: str = "REAL",
) -> tuple[list[dict[str, str]], int]:
    if str(tab) not in ("1", "3"):
        raise ValueError(f"tab must be '1' or '3', got {tab!r}")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Export JSON must contain a non-empty 'rows' list")

    out: list[dict[str, str]] = []
    missing_latency_count = 0
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if str(tab) == "1":
            if bool(row.get("gait_score")):
                continue
            accepted = 1 if row.get("accepted") is True else 0
            full_path = accepted
        else:
            accepted = 1 if row.get("accepted") is True else 0
            full_path = 1 if row.get("full_path") is True else 0
            if full_path == 1 and accepted != 1:
                raise ValueError(f"Contradictory Tab 3 row {idx}: full_path=True but accepted!=True")

        srv = _format_num(row.get("server_ms"))
        pxy = _format_num(row.get("capture_to_paint_proxy_ms"))
        if srv == "" or pxy == "":
            missing_latency_count += 1
        out.append(
            {
                "participant": str(participant),
                "session": str(session),
                "frame": str(idx),
                "tab": str(tab),
                "model": str(model),
                "power": str(power),
                "source": str(source),
                "ui_commit": str(ui_commit),
                "accepted": str(accepted),
                "full_path": str(full_path),
                "server_ms": srv,
                "capture_to_paint_proxy_ms": pxy,
            }
        )
    if not out:
        raise ValueError("No eligible Pass 1 rows remained after filtering")
    return out, missing_latency_count


def ingest_files(
    inputs: list[Path],
    *,
    participant: str,
    tab: str,
    csv_path: Path = DEFAULT_CSV,
    session: str | None = None,
    ui_commit: str | None = None,
    model: str = "Full",
    power: str = "AC",
    source: str = "REAL",
    allow_duplicate: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    commit = _resolve_ui_commit(ui_commit)
    existing_keys: set[tuple[str, str, str]] = set()
    has_header = False
    if csv_path.is_file() and csv_path.read_text(encoding="utf-8").strip():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != CSV_COLUMNS:
                raise ValueError(f"CSV header mismatch in {csv_path}: expected {CSV_COLUMNS}, got {reader.fieldnames}")
            has_header = True
            for row in reader:
                existing_keys.add((row["participant"], row["session"], row["tab"]))

    staged: list[dict[str, str]] = []
    missing_total = 0
    for inp in inputs:
        sess = session if (session and len(inputs) == 1) else inp.stem
        key = (str(participant), str(sess), str(tab))
        if not allow_duplicate and (key in existing_keys or any((r["participant"], r["session"], r["tab"]) == key for r in staged)):
            raise ValueError(f"Duplicate (participant, session, tab) entry: {key}")
        payload = json.loads(inp.read_text(encoding="utf-8"))
        rows, missing = convert_export_to_rows(
            payload,
            participant=participant,
            session=sess,
            tab=str(tab),
            ui_commit=commit,
            model=model,
            power=power,
            source=source,
        )
        staged.extend(rows)
        missing_total += missing

    if not dry_run:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if has_header else "w"
        with csv_path.open(mode, encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if not has_header:
                writer.writeheader()
            writer.writerows(staged)

    return {
        "written": not dry_run,
        "rows_added": len(staged),
        "missing_latency_rows": missing_total,
        "ui_commit": commit,
        "csv_path": str(csv_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest browser timing JSON exports into latency_summary.csv.")
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--participant", required=True)
    parser.add_argument("--tab", choices=("1", "3"), required=True)
    parser.add_argument("--session", default=None)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--ui-commit", default=None)
    parser.add_argument("--model", choices=("Full", "Lite"), default="Full")
    parser.add_argument("--power", default="AC")
    parser.add_argument("--source", default="REAL")
    parser.add_argument("--allow-duplicate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    summary = ingest_files(
        args.input,
        participant=args.participant,
        tab=args.tab,
        csv_path=args.csv,
        session=args.session,
        ui_commit=args.ui_commit,
        model=args.model,
        power=args.power,
        source=args.source,
        allow_duplicate=args.allow_duplicate,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False))
    if summary["missing_latency_rows"] > 0:
        print(f"WARNING: {summary['missing_latency_rows']} rows had missing/non-finite latency values (left blank, never filled with 0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
