"""Fixed FT-1 source-view offset augmentation on inner training data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import BATCH, EPOCHS, validate_plan
from scripts.tab3_multiview_validation import EPS, SEGMENTS, YAWS, compare, fit, project_views
from scripts.train_tab3_cloud import SPLITS, WINDOW_SIZE
from src.tab3_coach.angles_2d import compute_angles_rehab2d


def project_with_offset(xyz, raw, clean, oracle):
    """Anchor yaw as before; replace only windows with usable paired source frames."""
    angles, eligible = project_views(xyz, clean)
    if oracle is None or oracle.ndim != 3 or oracle.shape[1] < 24 or oracle.shape[2] < 2:
        return angles, np.zeros_like(eligible)
    n = min(len(raw), len(oracle), len(angles))
    p = oracle[:n, :, :2]
    matched = clean[:n] & np.isfinite(p).all(axis=(1, 2)) & np.isfinite(raw[:n]).all(axis=1)
    for a, b in SEGMENTS:
        matched &= np.linalg.norm(p[:, a] - p[:, b], axis=-1) > EPS
    trunk = (p[:, 7] + p[:, 12] - p[:, 16] - p[:, 21]) * 0.5
    matched &= np.linalg.norm(trunk, axis=-1) > EPS
    by_frame = np.flatnonzero(matched)
    if by_frame.size:
        offset = raw[by_frame] - compute_angles_rehab2d(p[by_frame])
        angles[by_frame] = np.clip(angles[by_frame] + offset[:, None, :], 0, 180)
    aligned_end = np.zeros(len(angles), dtype=bool)
    if n >= WINDOW_SIZE:
        aligned_end[WINDOW_SIZE - 1:n] = np.lib.stride_tricks.sliding_window_view(matched, WINDOW_SIZE).all(axis=1)
    return angles, eligible & aligned_end[:, None]


def fit_source_offset(data, cache, out, recordings):
    audit = {}
    with ZipFile(data / "2d_joints.zip") as oracle_zip:
        members = set(oracle_zip.namelist())

        def project_recording(xyz, rec):
            v, cam = rec["video_id"], rec["camera"]
            exercise = rec["reps"][0]["exercise_id"]
            member = f"Ex{exercise}/{v}-{cam}-30fps.npy"
            oracle = None
            if member in members:
                with oracle_zip.open(member) as stream:
                    oracle = np.load(stream, allow_pickle=False)
            angles, eligible = project_with_offset(xyz, rec["raw"], rec["lw"] > 0, oracle)
            audit[f"{v}/{cam}"] = {"person": rec["person_id"], "source_frames": len(xyz),
                                  "oracle_frames": len(oracle) if oracle is not None else None,
                                  "eligible_windows": int(eligible.any(axis=1).sum())}
            return angles, eligible

        fit(data, cache, out, recordings, project_recording=project_recording)
    with (out / "source_offset_inputs.json").open("x", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "report"))
    for name in ("plan", "out", "data", "cache", "controls", "yaw-controls"):
        p.add_argument(f"--{name}", type=Path, required=name in {"plan", "out"})
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    projection = plan["projection"]
    if (projection["yaw_degrees_relative_to_heading"] != list(YAWS) or projection["pitch_degrees"] != 0
            or projection["roll_degrees"] != 0 or plan["training"]["epochs"] != EPOCHS
            or plan["training"]["batch_size"] != BATCH or plan["outer_test_scored"]):
        raise ValueError("Source-offset settings changed")
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": plan["training"]["new_fit_cap"],
                                "test_scored": plan["outer_test_scored"]},
                               SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    if args.mode == "fit":
        if args.data is None or args.cache is None:
            p.error("fit requires --data and --cache")
        fit_source_offset(args.data, args.cache, args.out, recordings)
    else:
        if args.controls is None or args.yaw_controls is None:
            p.error("report requires --controls and --yaw-controls")
        report = compare(args.out, args.controls, recordings, plan, yaw_controls=args.yaw_controls)
        with (args.out / "offset_comparison.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print("Compared 18 source-offset fits against three archived controls; outer test was not scored", flush=True)


if __name__ == "__main__":
    main()
