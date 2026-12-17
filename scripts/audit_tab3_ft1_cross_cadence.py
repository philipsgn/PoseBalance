"""Full 130-view offline cross-cadence replay audit for Tab 3 FT-1 (pad_mode='edge').

Replays every locked REHAB24-6 Gate B cache view across native 30 fps, 34 ms, and 55 ms
simulated sampling using the production 1-thread ORT FT-1 ONNX runtime and unchanged
ExerciseCoach thresholds. Strictly read-only diagnostic (0 GPU, 0 training).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tab3_coach.angles_2d import EXERCISE_META
from src.tab3_coach.calibrator import WINDOW_SIZE, coco17_joint_confidences_to_angles9
from src.tab3_coach.ft1_checkpoint_onnx import score_ft1_rep
from src.tab3_coach.web_runtime import Ft1WebCoachAdapter, WebExerciseCoach, WebFt1CheckpointOnnx

DEFAULT_CACHE = REPO_ROOT / "results/2026-12-12/nb1/rehab24_gate_b_cache.zip"
DEFAULT_DIMS = REPO_ROOT / "results/2026-12-14/ft1_aspect_inner/deployment_refit/deployment_dimensions.json"
DEFAULT_GEOM = REPO_ROOT / "results/2026-12-14/ft1_aspect_ratio/locked_geometry.onnx"
DEFAULT_RESID = (
    REPO_ROOT
    / "results/2026-12-14/ft1_aspect_inner/deployment_refit/kaggle_output_download/ft1_deployment_refit/export/tab3_ft1_residual.onnx"
)
DEFAULT_OUT = REPO_ROOT / "results/2026-12-17/final_acceptance/tab3_ft1_cross_cadence_130views.json"


def _sample_indices(n_frames: int, period_ms: int | None, phase_ms: int = 0) -> list[int]:
    if period_ms is None:
        return list(range(n_frames))
    picked: list[int] = []
    prev = None
    elapsed_ms = phase_ms
    while True:
        idx = int(np.floor(elapsed_ms * 30.0 / 1000.0))
        if idx >= n_frames:
            break
        if idx != prev:
            picked.append(idx)
            prev = idx
        elapsed_ms += period_ms
    return picked


def _make_1thread_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _replay_pair_stats(rows: list[dict[str, Any]], key_a: str, key_b: str) -> dict[str, Any]:
    diffs = [abs(int(r[key_a]) - int(r[key_b])) for r in rows]
    exact = sum(1 for d in diffs if d == 0)
    within1 = sum(1 for d in diffs if d <= 1)
    n = max(1, len(rows))
    return {
        "exact_match_count": exact,
        "exact_match_rate": round(exact / n, 4),
        "within_1_rep_count": within1,
        "within_1_rep_rate": round(within1 / n, 4),
        "mean_abs_rep_diff": round(float(np.mean(diffs)), 4),
        "max_abs_rep_diff": int(max(diffs)) if diffs else 0,
    }


def _exercise_name(ex_id: int) -> str:
    meta = EXERCISE_META.get(int(ex_id))
    if isinstance(meta, dict):
        return str(meta.get("name", f"Ex{ex_id}"))
    if isinstance(meta, (tuple, list)) and meta:
        return str(meta[0])
    return f"Ex{ex_id}"


def _build_windows_batched(
    angles_9: np.ndarray,
    conf_9: np.ndarray,
    exercise_id: int,
    *,
    pad_mode: str = "edge",
    window_size: int = WINDOW_SIZE,
) -> np.ndarray:
    """Vectorized causal (T, window_size, 24) windows matching build_calibrator_window."""
    n = len(angles_9)
    feats = np.zeros((n, 24), dtype=np.float32)
    feats[:, :9] = np.clip(angles_9.astype(np.float32) / 180.0, 0.0, 1.0)
    feats[:, 9:18] = np.clip(conf_9.astype(np.float32), 0.0, 1.0)
    feats[:, 18 + (int(exercise_id) - 1)] = 1.0

    pad_len = window_size - 1
    if pad_mode == "edge":
        padded = np.pad(feats, ((pad_len, 0), (0, 0)), mode="edge")
    else:
        padded = np.zeros((n + pad_len, 24), dtype=np.float32)
        padded[pad_len:] = feats
        padded[:pad_len, 18 + (int(exercise_id) - 1)] = 1.0
    # sliding_window_view returns (n, 24, window_size); transpose to (n, window_size, 24)
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(padded, window_size, axis=0).transpose(0, 2, 1))


def _replay_coach_loop(
    exercise_id: int,
    pixel_seq: np.ndarray,
    integrated_seq: np.ndarray,
) -> tuple[int, int, int]:
    coach = WebExerciseCoach(exercise_id)
    rep_pixel: list[np.ndarray] = []
    rep_integrated: list[np.ndarray] = []
    for t in range(len(pixel_seq)):
        p = pixel_seq[t]
        integ = integrated_seq[t]
        was_active = coach._active
        prev_total = coach.total_reps
        prev_correct = coach.correct_reps
        out = coach.update(integ, latency_ms=0.0)
        if not was_active and coach._active:
            rep_pixel = [p]
            rep_integrated = [integ]
        elif coach._active:
            if len(coach._rep_frames) == 1:
                rep_pixel = [p]
                rep_integrated = [integ]
            else:
                rep_pixel.append(p)
                rep_integrated.append(integ)
        elif out["total_reps"] > prev_total:
            rep_pixel.append(p)
            rep_integrated.append(integ)
            if rep_pixel:
                ft1_eval = score_ft1_rep(
                    coach.exercise_id,
                    np.asarray(rep_pixel, dtype=np.float32),
                    np.asarray(rep_integrated, dtype=np.float32),
                )
                if ft1_eval is not None:
                    base_correct = coach.correct_reps > prev_correct
                    ft1_correct = bool(ft1_eval["correct"])
                    if ft1_correct != base_correct:
                        if ft1_correct:
                            coach.correct_reps += 1
                            coach.wrong_reps = max(0, coach.wrong_reps - 1)
                        else:
                            coach.correct_reps = max(0, coach.correct_reps - 1)
                            coach.wrong_reps += 1
            rep_pixel.clear()
            rep_integrated.clear()
        elif not coach._active:
            rep_pixel.clear()
            rep_integrated.clear()
    return int(coach.total_reps), int(coach.correct_reps), int(coach.wrong_reps)


def run_audit(
    cache_zip: Path,
    dims_path: Path,
    geom_onnx: Path,
    resid_onnx: Path,
    out_path: Path,
    pad_mode: str = "edge",
    batch_size: int = 512,
) -> dict[str, Any]:
    for p in (cache_zip, dims_path, geom_onnx, resid_onnx):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    dims_doc = json.loads(dims_path.read_text(encoding="utf-8"))
    dims_map: dict[str, dict[str, Any]] = dims_doc["dimensions"]
    geom_sess = _make_1thread_session(geom_onnx)
    resid_sess = _make_1thread_session(resid_onnx)

    per_view_rows: list[dict[str, Any]] = []
    cadence_specs = (("native_30fps", None), ("paced_34ms", 34), ("paced_55ms", 55))
    total_frames_processed = 0
    total_elapsed_ms = 0.0
    parity_checks: list[dict[str, Any]] = []

    with ZipFile(cache_zip) as archive:
        for view_idx, dim_key in enumerate(sorted(dims_map.keys())):
            video_id, camera = dim_key.split("/")
            entry_name = f"{video_id}-{camera}.npz"
            info = dims_map[dim_key]
            m = re.search(r"Ex([1-6])/", str(info["member"]))
            if not m:
                raise ValueError(f"Cannot parse exercise_id from member path {info['member']}")
            exercise_id = int(m.group(1))
            dims_wh = tuple(int(v) for v in info["width_height"])

            with np.load(io.BytesIO(archive.read(entry_name)), allow_pickle=False) as entry:
                coco17 = entry["coco17"].astype(np.float32)
                valid_mask = entry["valid_mask"].astype(bool)
            n_frames = len(coco17)

            runner = WebFt1CheckpointOnnx(geom_sess, resid_sess, exercise_id, dims_wh, pad_mode=pad_mode)
            pix_chunks = [runner.pixel_angles(coco17[i : i + batch_size]) for i in range(0, n_frames, batch_size)]
            pixel_all = np.concatenate(pix_chunks, axis=0).astype(np.float32)
            conf_all = np.stack([coco17_joint_confidences_to_angles9(p) for p in coco17], axis=0).astype(np.float32)
            conf_all[~valid_mask] = 0.0

            view_row: dict[str, Any] = {
                "view_key": dim_key,
                "exercise_id": exercise_id,
                "exercise_name": _exercise_name(exercise_id),
                "camera": camera,
                "width_height": list(dims_wh),
                "native_frames": int(n_frames),
            }
            for label, period_ms in cadence_specs:
                indices = _sample_indices(n_frames, period_ms, phase_ms=0)
                t0 = time.perf_counter()
                px_sub = pixel_all[indices]
                cf_sub = conf_all[indices]
                windows = _build_windows_batched(px_sub, cf_sub, exercise_id, pad_mode=pad_mode)
                integ_chunks = [
                    runner.calibrated_angles(px_sub[i : i + batch_size], windows[i : i + batch_size])
                    for i in range(0, len(indices), batch_size)
                ]
                integ_sub = np.concatenate(integ_chunks, axis=0).astype(np.float32)
                total_reps, ok_reps, wrong_reps = _replay_coach_loop(exercise_id, px_sub, integ_sub)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                total_frames_processed += len(indices)
                total_elapsed_ms += elapsed_ms

                if dim_key in ("PM_000/c17", "PM_003/c17") and label == "paced_55ms":
                    step_adapter = Ft1WebCoachAdapter(
                        geom_sess, resid_sess, exercise_id, dimensions=dims_wh, pad_mode=pad_mode
                    )
                    step_integ = np.empty_like(integ_sub)
                    ts0 = time.perf_counter()
                    for pos, idx in enumerate(indices):
                        _, step_i, _ = step_adapter.update(coco17[idx], use_calibrator=True, valid=bool(valid_mask[idx]))
                        step_integ[pos] = step_i
                    step_ms = (time.perf_counter() - ts0) * 1000.0
                    max_abs_diff = float(np.max(np.abs(step_integ - integ_sub)))
                    step_counts = (
                        int(step_adapter.coach.total_reps),
                        int(step_adapter.coach.correct_reps),
                        int(step_adapter.coach.wrong_reps),
                    )
                    batch_counts = (total_reps, ok_reps, wrong_reps)
                    if max_abs_diff >= 1e-4 or step_counts != batch_counts:
                        raise RuntimeError(
                            f"Parity failed on {dim_key}: max_abs_diff={max_abs_diff}, step={step_counts}, batch={batch_counts}"
                        )
                    parity_checks.append(
                        {
                            "view_key": dim_key,
                            "exercise_id": exercise_id,
                            "cadence": label,
                            "frames": int(len(indices)),
                            "max_abs_angle_diff_deg": round(max_abs_diff, 7),
                            "counts_match": True,
                            "stepwise_counts": list(step_counts),
                            "mean_ms_per_frame_stepwise": round(step_ms / max(1, len(indices)), 4),
                        }
                    )

                view_row[f"reps_{label}"] = total_reps
                view_row[f"ok_{label}"] = ok_reps
                view_row[f"wrong_{label}"] = wrong_reps
                view_row[f"frames_{label}"] = int(len(indices))
                view_row[f"ms_per_frame_{label}"] = round(elapsed_ms / max(1, len(indices)), 4)

            per_view_rows.append(view_row)

    by_ex: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in per_view_rows:
        by_ex[row["exercise_id"]].append(row)

    exercise_summaries: dict[str, Any] = {}
    for ex_id in sorted(by_ex.keys()):
        erows = by_ex[ex_id]
        exercise_summaries[f"Ex{ex_id}_{_exercise_name(ex_id)}"] = {
            "views": len(erows),
            "total_reps_native_30fps": int(sum(r["reps_native_30fps"] for r in erows)),
            "total_reps_paced_34ms": int(sum(r["reps_paced_34ms"] for r in erows)),
            "total_reps_paced_55ms": int(sum(r["reps_paced_55ms"] for r in erows)),
            "native_vs_34ms": _replay_pair_stats(erows, "reps_native_30fps", "reps_paced_34ms"),
            "native_vs_55ms": _replay_pair_stats(erows, "reps_native_30fps", "reps_paced_55ms"),
            "paced_34ms_vs_55ms": _replay_pair_stats(erows, "reps_paced_34ms", "reps_paced_55ms"),
        }

    pooled = {
        "views": len(per_view_rows),
        "total_reps_native_30fps": int(sum(r["reps_native_30fps"] for r in per_view_rows)),
        "total_reps_paced_34ms": int(sum(r["reps_paced_34ms"] for r in per_view_rows)),
        "total_reps_paced_55ms": int(sum(r["reps_paced_55ms"] for r in per_view_rows)),
        "native_vs_34ms": _replay_pair_stats(per_view_rows, "reps_native_30fps", "reps_paced_34ms"),
        "native_vs_55ms": _replay_pair_stats(per_view_rows, "reps_native_30fps", "reps_paced_55ms"),
        "paced_34ms_vs_55ms": _replay_pair_stats(per_view_rows, "reps_paced_34ms", "reps_paced_55ms"),
    }

    report = {
        "schema": "Tab3Ft1CrossCadence130ViewsReport",
        "runtime_class": "src.tab3_coach.web_runtime.Ft1WebCoachAdapter",
        "pad_mode": pad_mode,
        "ort_threads": 1,
        "cache_zip": str(cache_zip.relative_to(REPO_ROOT).as_posix()),
        "cache_zip_sha256": sha256(cache_zip.read_bytes()).hexdigest(),
        "geometry_onnx_sha256": sha256(geom_onnx.read_bytes()).hexdigest(),
        "residual_onnx_sha256": sha256(resid_onnx.read_bytes()).hexdigest(),
        "total_views": len(per_view_rows),
        "total_frames_processed": int(total_frames_processed),
        "total_adapter_update_ms": round(total_elapsed_ms, 2),
        "mean_ms_per_frame_batched": round(total_elapsed_ms / max(1, total_frames_processed), 4),
        "stepwise_parity_checks": parity_checks,
        "pooled_summary": pooled,
        "by_exercise": exercise_summaries,
        "views_with_diff_native_vs_55ms": [
            {
                "view_key": r["view_key"],
                "exercise_id": r["exercise_id"],
                "reps_native_30fps": r["reps_native_30fps"],
                "reps_paced_34ms": r["reps_paced_34ms"],
                "reps_paced_55ms": r["reps_paced_55ms"],
            }
            for r in per_view_rows
            if r["reps_native_30fps"] != r["reps_paced_55ms"]
        ],
        "scope_note": "Offline cached-pose replay across all 130 REHAB24-6 views (0 live webcam). Evaluates Ft1WebCoachAdapter + WebExerciseCoach rep-count stability across native 30 fps, 34 ms, and 55 ms sampling under unchanged ExerciseCoach thresholds. Invalid-mask frames enter the coach with zero confidence (whereas live WebSocket skips quality-gate-rejected frames); parity checks verify angle arrays and (total, correct, wrong) counts, leaving full live WebSocket payload parity UNVERIFIED.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "total_views": report["total_views"],
                "total_frames_processed": report["total_frames_processed"],
                "mean_ms_per_frame_batched": report["mean_ms_per_frame_batched"],
                "stepwise_parity_checks": report["stepwise_parity_checks"],
                "pooled_summary": report["pooled_summary"],
                "diff_count_native_vs_55ms": len(report["views_with_diff_native_vs_55ms"]),
            },
            indent=2,
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit FT-1 edge-pad rep-count stability across all 130 REHAB24-6 views.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--dims", type=Path, default=DEFAULT_DIMS)
    parser.add_argument("--geom", type=Path, default=DEFAULT_GEOM)
    parser.add_argument("--resid", type=Path, default=DEFAULT_RESID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pad-mode", default="edge", choices=("zero", "edge"))
    args = parser.parse_args()
    run_audit(args.cache, args.dims, args.geom, args.resid, args.output, pad_mode=args.pad_mode)


if __name__ == "__main__":
    main()
