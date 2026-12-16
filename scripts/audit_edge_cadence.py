"""Validate saved Branch 5C Edge A/B reports and summarize their measured arms."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median


ORDER = (34, 55, 55, 34, 55, 34, 34, 55)
BUILD_ORDERS = (
    ("old34", "new34", "old55", "new55", "new34", "old34", "new55", "old55"),
    ("new55", "old55", "new34", "old34", "old55", "new55", "old34", "new34"),
    ("old55", "new55", "old34", "new34", "new55", "old55", "new34", "old34"),
)
LATENCY = "capture_to_paint_proxy_ms"
STAGES = (LATENCY, "capture_interval_ms", "capture_admission_ms", "encode_ms", "capture_draw_ms", "capture_snapshot_ms",
          "worker_roundtrip_ms", "worker_draw_ms", "jpeg_ms", "pose_prepare_ms", "pose_inference_ms",
          "browser_ui_ms", "paint_wait_ms", "paint_first_raf_ms", "paint_second_raf_gap_ms")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def stats(values):
    values = sorted(value for value in values if finite(value))
    if not values:
        return {"n": 0}
    return {
        "n": len(values), "median": median(values), "mean": mean(values),
        "p95": values[math.ceil(.95 * len(values)) - 1],
    }


def audit(report, cpu_samples):
    protocol = report.get("render_ab", {})
    build_comparison = protocol.get("factor") == "build_and_capture_period_ms"
    raf_comparison = protocol.get("factor") == "capture_schedule_and_period_ms"
    order = tuple(protocol.get("order") or ()) if build_comparison or raf_comparison else ORDER
    rows = report.get("rows", [])
    blocks = [
        [row for row in rows if row.get("render_block") == index
         and row.get("render_arm") == arm and row.get("render_warmup") is False
         and not row.get("gait_score") and finite(row.get(LATENCY))
         and finite(row.get("capture_epoch_ms"))]
        for index, arm in enumerate(order)
    ]
    camera = report.get("camera_settings", {})
    issues = []
    if "Edg/" not in report.get("browser", ""):
        issues.append("browser_not_edge")
    expected_order = order in BUILD_ORDERS if build_comparison or raf_comparison else (
        protocol.get("factor") == "capture_period_ms" and protocol.get("order") == list(ORDER)
    )
    if not expected_order or (protocol.get("block_ms"), protocol.get("warmup_ms")) != (5000, 900):
        issues.append("unexpected_protocol")
    if protocol.get("completed") is not True or not all(blocks):
        issues.append("incomplete_or_unscored_blocks")
    if any(not finite(camera.get(key)) or camera[key] <= 0 for key in ("width", "height", "fps")):
        issues.append("camera_negotiation_missing")
    if build_comparison and expected_order and any(
        row.get("reuse_rgb_buffer") is not arm.startswith("new")
        for arm, block in zip(order, blocks) for row in block
    ):
        issues.append("build_state_mismatch")
    if raf_comparison and expected_order and any(
        row.get("capture_scheduler") != ("raf" if arm.startswith("new") else "timer")
        or not finite(row.get("capture_admission_ms")) or not finite(row.get("encode_ms"))
        or not 0 <= row["capture_admission_ms"] <= row["encode_ms"]
        or (arm.startswith("old") and row["capture_admission_ms"] != 0)
        or row.get("reuse_rgb_buffer") is not False
        for arm, block in zip(order, blocks) for row in block
    ):
        issues.append("capture_scheduler_mismatch")
    result = {"issues": issues, "camera_settings": camera, "block_sample_counts": list(map(len, blocks))}
    if issues:
        return result

    result["first_scored_capture_epoch_ms"] = blocks[0][0]["capture_epoch_ms"]
    result["arms"] = {}
    cpu_timestamps = [timestamp for timestamp, _ in cpu_samples]
    for arm in sorted(set(order)):
        arm_blocks = [block for cadence, block in zip(order, blocks) if cadence == arm]
        scored = [row for block in arm_blocks for row in block]
        metrics = {stage: stats(row.get(stage) for row in scored) for stage in STAGES}
        slowest = sorted(scored, key=lambda row: row[LATENCY], reverse=True)[:math.ceil(.05 * len(scored))]
        total = metrics[LATENCY]
        cpu_percent = []
        for block in arm_blocks:
            timestamps = [row["capture_epoch_ms"] for row in block]
            lo = bisect_left(cpu_timestamps, min(timestamps))
            hi = bisect_right(cpu_timestamps, max(timestamps))
            cpu_percent.extend(value for _, value in cpu_samples[lo:hi])
        result["arms"][str(arm)] = {
            "stages_ms": metrics,
            "slowest_five_percent_stages_ms": {stage: stats(row.get(stage) for row in slowest) for stage in STAGES},
            "jpeg_paths": dict(Counter(row.get("jpeg_path", "legacy_uninstrumented") for row in scored)),
            "accepted_latency_ms": stats(row[LATENCY] for row in scored if row.get("accepted") is True),
            "block_latency_ms": [stats(row[LATENCY] for row in block) for block in arm_blocks],
            "host_cpu_busy_pct": stats(cpu_percent),
            "latency_gate_pass": total["median"] < 35 and total["mean"] < 35 and total["p95"] < 45,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--cpu-jsonl", type=Path)
    args = parser.parse_args()
    samples = []
    if args.cpu_jsonl:
        # The final line can be in progress while the live sampler appends to the file.
        complete_lines = args.cpu_jsonl.read_text(encoding="utf-8-sig").splitlines(keepends=True)
        for line in complete_lines:
            if line.strip() and line.endswith("\n"):
                sample = json.loads(line)
                samples.append((sample["end_epoch_ms"], sample["busy_percent"]))
    samples.sort()
    sessions = []
    starts = set()
    for path in args.reports:
        content = path.read_bytes()
        run = audit(json.loads(content), samples)
        start = run.get("first_scored_capture_epoch_ms")
        if start in starts:
            run["issues"].append("duplicate_session_export")
        elif start is not None:
            starts.add(start)
        sessions.append({"report": path.name, "sha256": sha256(content).hexdigest(), **run})
    print(json.dumps({"scored_sessions": len(starts), "required_sessions": 3, "sessions": sessions}, indent=2))


if __name__ == "__main__":
    main()
