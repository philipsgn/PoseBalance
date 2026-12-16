"""Score one dimension-aware Gate B candidate on frozen FT-1 inner rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_lunge_validation import DIRECTIONS, f1_summary, validate_plan
from scripts.tab3_multiview_validation import paired_inner_rows, summarize_inner_comparison
from scripts.tab3_oracle_checkpoint_audit import evaluate
from scripts.train_tab3_cloud import SPLITS
from src.tab3_coach.angles_2d import EXERCISE_META, compute_angles_coco17


def video_dimensions(videos, member, temp):
    with videos.open(member) as source, temp.open("wb") as target:
        shutil.copyfileobj(source, target)
    capture = cv2.VideoCapture(str(temp))
    try:
        dimensions = tuple(int(capture.get(key)) for key in
                           (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        rotation = capture.get(cv2.CAP_PROP_ORIENTATION_META)
        if not capture.isOpened() or min(dimensions) <= 0 or rotation % 360:
            raise ValueError(f"Invalid upright video metadata for {member}")
        return dimensions
    finally:
        capture.release()


def angle_inputs(pose, dimensions):
    if pose.ndim != 3 or pose.shape[1:] != (17, 3) or min(dimensions) <= 0:
        raise ValueError("Expected COCO-17 with positive upright dimensions")
    normalized = pose.astype(np.float32)
    pixel = normalized.copy()
    pixel[..., :2] *= np.asarray(dimensions, dtype=np.float32)
    return compute_angles_coco17(normalized), compute_angles_coco17(pixel)


def compare_views(rows, frozen, cache_path, video_path, output):
    views = defaultdict(dict)
    for row in rows:
        key = row["video"], row["camera"], row["lo"], row["hi"]
        views[key[:2]].setdefault(key, []).append(row)
    if len(frozen) != 2144 or len(views) != 130 or sum(map(len, views.values())) != len(frozen):
        raise ValueError("Frozen inner rep-view coverage changed")
    if any(sum(row["mocap_erroneous"] for key, row in frozen.items() if key[1] == cam) != 15
           for cam in ("c17", "c18")):
        raise ValueError("Frozen erroneous rep mask changed")

    suffixes = {"c17": "Camera17-30fps.mp4", "c18": "Camera18-30fps-transposed.mp4"}
    dimension_log, errors, changes = {}, defaultdict(list), []
    reconstruction_differences = Counter()
    with (ZipFile(cache_path) as cache, ZipFile(video_path) as videos,
          TemporaryDirectory(dir=output) as staging):
        members = {Path(name).name: name for name in videos.namelist() if name.endswith(".mp4")}
        for (video, camera), reps in sorted(views.items()):
            suffix = f"{video}-{suffixes[camera]}"
            member = members[suffix]
            dimensions = video_dimensions(videos, member, Path(staging)/"metadata.mp4")
            dimension_log[f"{video}/{camera}"] = {"member": member, "width_height": dimensions}
            with np.load(BytesIO(cache.read(f"{video}-{camera}.npz")), allow_pickle=False) as data:
                pose, raw, mask = data["coco17"], data["angles9"], data["valid_mask"]
            if len(pose) != len(raw) or raw.shape != (len(mask), 9) or not np.isin(mask, [0, 1]).all():
                raise ValueError(f"Malformed cache for {video}/{camera}")
            if not np.isfinite(pose).all() or not np.isfinite(raw).all():
                raise ValueError(f"Non-finite cache for {video}/{camera}")
            normalized, pixel = angle_inputs(pose, dimensions)
            for key, seeds in reps.items():
                record = frozen[key]
                _, _, lo, hi = key
                exercise, subtype = record["exercise_id"], record["subtype"]
                frame_mask = mask[lo:hi].astype(bool)
                if not 0 <= lo < hi <= len(mask) or int(frame_mask.sum()) != record["archived_valid_frames"]:
                    raise ValueError(f"Frame support changed for {key}")
                archived, rebuilt, candidate = [evaluate(exercise, subtype, a[lo:hi][frame_mask])
                                                for a in (raw, normalized, pixel)]
                if (archived != record["archived_gate_b"] or len(seeds) != 3
                        or any(any(r[k] != record[k] for k in
                                   ("raw", "person", "exercise_id", "subtype", "correctness", "mocap_erroneous"))
                               for r in seeds)):
                    raise ValueError(f"Archived label, seed or metadata differs for {key}")
                errors[camera].append(np.abs(normalized[lo:hi][frame_mask] - raw[lo:hi][frame_mask]).ravel())
                reconstruction_differences[camera] += rebuilt["label"] != archived["label"]
                for row in seeds:
                    row["augmented"] = candidate["label"]
                if exercise in (1, 6) and candidate["label"] != archived["label"]:
                    changes.append({
                        **{k: record[k] for k in ("person", "video", "camera", "lo", "hi", "rep",
                                                 "subtype", "exercise_id", "correctness", "mocap_erroneous")},
                        "raw": archived["label"], "pixel_metric": candidate["label"],
                        "outcome": "fixed" if candidate["label"] == record["correctness"] else "harmed",
                        "raw_checkpoints": "".join(str(int(v)) for v in archived["checks"]),
                        "pixel_checkpoints": "".join(str(int(v)) for v in candidate["checks"]),
                        "parent_by_seed": {str(r["seed"]): r["parent"] for r in seeds},
                    })
    quantization = {}
    for camera, blocks in errors.items():
        err = np.concatenate(blocks)
        quantization[camera] = {"angle_mae_deg": float(err.mean()), "angle_p95_deg": float(np.percentile(err, 95)),
                                "rep_label_disagreements": reconstruction_differences[camera]}
    return dimension_log, quantization, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "frozen", "archive", "parent", "cache", "videos", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    if plan["outer_test_scored"] or plan["new_gpu_fits"]:
        raise ValueError("Expected zero-GPU inner-only protocol")
    recordings = validate_plan({**plan, "distinct_inner_fits_cap": 18, "test_scored": False},
                               SPLITS.read_bytes().replace(b"\r\n", b"\n"))
    rows = paired_inner_rows(args.archive, args.parent, recordings)
    frozen_rows = [json.loads(line) for line in args.frozen.read_text(encoding="utf-8").splitlines()]
    frozen = {(r["video"], r["camera"], r["lo"], r["hi"]): r for r in frozen_rows}
    if len(frozen_rows) != len(frozen):
        raise ValueError("Duplicate archived rep-view")
    args.out.mkdir(parents=True, exist_ok=False)
    dims, quantization, changes = compare_views(rows, frozen, args.cache, args.videos, args.out)
    methods = ("raw", "parent", "augmented")
    report = summarize_inner_comparison(rows, plan, methods)
    report["archived_control_fit_count"] = report.pop("fit_count")
    report.update(candidate="pixel_metric_9_angles", new_gpu_fits=0, split_sha256=plan["split_sha256"],
                  archive_sha256=sha256(args.frozen.read_bytes()).hexdigest(),
                  dimensions=dims, normalized_float16_reconstruction=quantization,
                  by_exercise_by_direction={
                      f"{src}_to_{dst}": {
                          meta["name"]: f1_summary([r for r in rows if r["camera"] == dst and r["exercise_id"] == ex],
                                                   methods) for ex, meta in EXERCISE_META.items()
                      } for src, dst in DIRECTIONS
                  })
    with (args.out/"comparison.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
    with (args.out/"arm_squat_flips.csv").open("x", encoding="utf-8", newline="") as fp:
        fields = ("person", "video", "camera", "lo", "hi", "rep", "subtype", "exercise_id", "correctness",
                  "mocap_erroneous", "raw", "pixel_metric", "outcome", "raw_checkpoints", "pixel_checkpoints",
                  "parent_by_seed")
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in changes:
            writer.writerow({**row, "parent_by_seed": json.dumps(row["parent_by_seed"])})
    print(f"Scored {len(frozen)} unique inner rep-views on CPU; {len(changes)} Arm Abduction/Squats flips.")


if __name__ == "__main__":
    main()

