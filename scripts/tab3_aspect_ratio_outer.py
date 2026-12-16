"""One locked FT-1 outer-fold replay with a separate label-free ONNX probe."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_aspect_ratio_validation import angle_inputs
from scripts.tab3_residual_study import (
    EXPERIMENT, RAW_TRUNK_CANDIDATE, RAW_TRUNK_SCALES, _read, _summary, fold_jobs,
)
from scripts.train_tab3_cloud import SPLITS, _score_bundle_slices
from src.tab3_coach.angles_2d import COCO17_TRIPLETS

RESULTS = ROOT / "results/2026-12-14/ft1_aspect_ratio"
NB4 = ROOT / "results/2026-12-13/nb4_13_12"
CACHE = ROOT / "results/2026-12-12/nb1/rehab24_gate_b_cache.zip"
FROZEN = RESULTS.parent / "ft1_rep_balance/oracle_checkpoint_rep_rows.jsonl"
SPLIT_HASH = "e746a901e69af5a80f63765b5e31615ec822c1a3a6ad69ba88b89f6f0d7695a5"
LOCK = {
    "scripts/tab3_aspect_ratio_validation.py": "cd4f5a523af8901c4e4b557366d63a7560e6409e7d1c6430a7a8a3b2a4f95064",
    "src/tab3_coach/angles_2d.py": "72ccc3d44f352ce55221266d06b65d143c5421c0510914468ff358892f18839d",
    "src/tab3_coach/exercise_fsm.py": "e16e29123a16f446ef02fff4206d6fc80e42bb026c6d1143f33e72744a362a23",
}
PARITY_LIMIT = 1e-4
LATENCY_LIMIT_MS = 2.0
DIRECTIONS = ("c17_to_c18", "c18_to_c17")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(value, fp, indent=2, allow_nan=False)


def export_probe(path):
    import torch

    class Geometry(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("joints", torch.tensor(COCO17_TRIPLETS).T.contiguous())

        @staticmethod
        def length(vector):
            return (vector.square().sum(dim=-1)).sqrt()

        def forward(self, pose, dimensions):
            pixel = pose[..., :2] * dimensions[:, None, :]
            a, b, c = (pixel.index_select(1, idx) for idx in self.joints.unbind())
            u, v = a - b, c - b
            dot = (u * v).sum(dim=-1)
            denominator = self.length(u) * self.length(v)
            valid = denominator > 1e-8
            safe_denominator = torch.where(valid, denominator, torch.ones_like(denominator))
            ratio = torch.where(valid, dot / safe_denominator, torch.zeros_like(dot)).double()
            # Cast the small argument after the square root in the half-angle identity.
            half = ((1 - ratio.abs().clamp(max=1)) * 0.5).sqrt().float()
            acute = half.asin() * (360 / np.pi)
            joint_angles = torch.where(ratio >= 0, acute, 180 - acute)
            trunk = (pixel[:, 5] + pixel[:, 6]) * 0.5 - (pixel[:, 11] + pixel[:, 12]) * 0.5
            den = self.length(trunk)
            valid = den > 1e-8
            tilt = torch.where(valid, -trunk[:, 1] / torch.where(valid, den, torch.ones_like(den)), torch.ones_like(den))
            trunk_angle = tilt.clamp(-1, 1).acos() * (180 / np.pi)
            return torch.cat((joint_angles, trunk_angle[:, None]), dim=1)

    graph = Geometry().eval()
    pose = np.random.default_rng(42).uniform(0.1, 0.9, (24, 17, 3)).astype(np.float32)
    dims = np.tile(np.array([1080, 1920], np.float32), (len(pose), 1))
    torch.onnx.export(graph, (torch.from_numpy(pose), torch.from_numpy(dims)), str(path),
                      input_names=["pose", "dimensions"], output_names=["angles_deg"], opset_version=17,
                      dynamic_axes={name: {0: "frames"} for name in ("pose", "dimensions", "angles_deg")})
    graph.eval()
    session, version = load_session(path)
    _, expected = angle_inputs(pose, (1080, 1920))
    outputs = inference(session, pose, dims)
    error = float(np.abs(outputs - expected).max())
    if not np.isfinite(outputs).all() or inference(session, pose[:1], dims[:1]).shape != (1, 9):
        raise ValueError("Synthetic export failed shape or finite-output validation")
    parity_status = "PASS" if error <= PARITY_LIMIT else "FAIL"
    print(f"Label-free probe loads, ORT {version}, synthetic parity {parity_status}, max abs {error:.8g}", flush=True)


def load_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return session, ort.__version__


def inference(session, pose, dimensions):
    return session.run(["angles_deg"], {"pose": pose, "dimensions": dimensions})[0]


def load_protocol():
    split_bytes = SPLITS.read_bytes().replace(b"\r\n", b"\n")
    inner = json.loads((RESULTS/"comparison.json").read_text(encoding="utf-8"))
    if any(digest(ROOT/name) != expected for name, expected in LOCK.items()):
        raise ValueError("Frozen FT-1 source mismatch")
    if sha256(split_bytes).hexdigest() != SPLIT_HASH or inner["split_sha256"] != SPLIT_HASH:
        raise ValueError("Frozen split mismatch")
    if digest(FROZEN) != inner["archive_sha256"] or inner["outer_test_scored"]:
        raise ValueError("Archived inner identity evidence mismatch")
    return json.loads(split_bytes), inner


def prepare_folds(split):
    bundle = NB4/"nb4_residual_study"
    audited = json.loads((NB4/"verified_folds.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle/"manifest.json").read_text(encoding="utf-8"))
    if manifest != {**EXPERIMENT, "split_sha256": SPLIT_HASH}:
        raise ValueError("Wrong archived parent manifest")
    recordings = {r["video_id"]: r for r in split["recordings"]}
    folds = []
    for name, seed, index, direction, src, dst, fold in fold_jobs(split):
        if src is None:
            continue
        subject = str(fold["test_subject"])
        train_ids, test_ids = set(fold["train_recordings"]), set(fold["test_recordings"])
        if train_ids & test_ids or subject in {str(recordings[v]["person_id"]) for v in train_ids}:
            raise ValueError(f"Outer training overlap: {name}")
        archive, checkpoint = bundle/f"{name}.npz", bundle/f"{name}.pt"
        entry = audited[name]
        if ((seed, index, direction, src, dst, subject) !=
                tuple(entry[k] for k in ("seed", "fold_index", "protocol", "train_camera", "test_camera", "test_subject"))
                or digest(checkpoint) != entry["checkpoint_sha256"] or digest(archive) != entry["residual_sha256"]):
            raise ValueError(f"Outer artifact identity mismatch: {name}")
        folds.append((name, seed, direction, _read(archive, checkpoint, fold, dst, recordings)))
    if Counter(d for _, _, d, _ in folds) != dict.fromkeys(DIRECTIONS, 30):
        raise ValueError("Expected 60 verified Cross-View folds")
    return folds


def prepare_geometry(folds, inner, session):
    rows = [json.loads(line) for line in FROZEN.read_text(encoding="utf-8").splitlines()]
    known = {(r["video"], r["camera"], r["lo"], r["hi"]): r for r in rows}
    if len(known) != 2144 or len(rows) != len(known):
        raise ValueError("Wrong frozen inner rep identities")
    cache_views, parity_by_view, examples = {}, {}, {}
    with ZipFile(CACHE) as cache:
        for _, _, _, items in folds:
            for rec, _ in items:
                view = video, camera = rec["video_id"], rec["camera"]
                if view not in cache_views:
                    with np.load(BytesIO(cache.read(f"{video}-{camera}.npz")), allow_pickle=False) as values:
                        count = len(rec["raw"])
                        pose = values["coco17"][:count].astype(np.float32)
                        base, mask = values["angles9"][:count], values["valid_mask"][:count].astype(bool)
                    dims = inner["dimensions"][f"{video}/{camera}"]["width_height"]
                    _, angles = angle_inputs(pose, dims)
                    dims_batch = np.tile(np.asarray(dims, dtype=np.float32), (int(mask.sum()), 1))
                    converted = inference(session, pose[mask], dims_batch)
                    if not np.isfinite(converted).all():
                        raise ValueError(f"Non-finite ONNX geometry for {view}")
                    parity_by_view[f"{video}/{camera}"] = float(np.abs(converted - angles[mask]).max())
                    examples[view] = (pose[np.flatnonzero(mask)[len(converted)//2]], tuple(dims))
                    cache_views[view] = (base, mask, angles)
                base, mask, _ = cache_views[view]
                if not (np.array_equal(base, rec["raw"]) and np.array_equal(mask, rec["valid"])):
                    raise ValueError(f"Archive/cache frame or angle mismatch: {view}")
                for rep in rec["reps"]:
                    key = (*view, rep["lo"], rep["hi"])
                    old = known[key]
                    if (rep["subtype"] != old["subtype"] or str(rec["person_id"]) != old["person"]
                            or any(rep[k] != old[k] for k in ("exercise_id", "correctness", "mocap_erroneous"))
                            or int(mask[rep["lo"]:rep["hi"]].sum()) != old["archived_valid_frames"]):
                        raise ValueError(f"Archive rep annotation mismatch: {key}")
    if len(cache_views) != 130 or len(examples) != 130:
        raise ValueError("Bad view coverage")
    reuse = len(known)
    by_camera = {camera: sum(row["camera"] == camera and row["mocap_erroneous"] for row in rows)
                 for camera in ("c17", "c18")}
    if by_camera != {"c17": 15, "c18": 15}:
        raise ValueError("Invalid erroneous rep count")
    return cache_views, parity_by_view, examples, reuse


def timings(session, examples):
    feeds = [(p[None, ...], np.asarray(d, dtype=np.float32)[None, ...]) for p, d in examples.values()]
    for pose, dims in feeds:
        inference(session, pose, dims)
    runtime = []
    for _ in range(10):
        for pose, dims in feeds:
            start = perf_counter_ns()
            inference(session, pose, dims)
            runtime.append((perf_counter_ns() - start) / 1e6)
    return {"samples": len(runtime), "warmup": len(feeds), "threads": 4, "logical_cpus": os.cpu_count(),
            "processor_identifier": os.getenv("PROCESSOR_IDENTIFIER"),
            "median_ms": float(np.median(runtime)), "mean_ms": float(np.mean(runtime)),
            "p95_ms": float(np.percentile(runtime, 95)), "max_ms": max(runtime)}


def score_outer(folds, geometry, inner, reuse):
    result = defaultdict(list)
    scales = np.asarray(RAW_TRUNK_SCALES, np.float32)
    for name, seed, direction, items in folds:
        for variant in ("parent", "pixel_metric"):
            predictions = [(rec, np.clip(rec["raw"] + scales * residual, 0, 180) if variant == "parent"
                            else geometry[rec["video_id"], rec["camera"]][2]) for rec, residual in items]
            _score_bundle_slices(predictions, rep_evidence=lambda r: result[variant, direction].append(
                {**r, "seed": seed, "job": name}))
    reference = json.loads((NB4/"nb4_residual_study/cpu_report_raw_trunk.json").read_text(encoding="utf-8"))
    archived = reference["scores"][RAW_TRUNK_CANDIDATE]
    scores = {}
    for direction in (*DIRECTIONS, "cross_view"):
        block = {}
        for variant in ("parent", "pixel_metric"):
            reps = (result[variant, direction] if direction in DIRECTIONS else
                    result[variant, DIRECTIONS[0]] + result[variant, DIRECTIONS[1]])
            block[variant] = _summary(reps)
            if variant == "pixel_metric" and direction == "cross_view":
                unique = {(r["video_id"], r["camera"], r["lo"], r["hi_exclusive"]) for r in reps}
                if len(unique) != reuse:
                    raise ValueError("Unexpected inner/outer rep overlap")
        view_scope = inner["pooled" if direction == "cross_view" else "by_direction"]
        if direction != "cross_view":
            view_scope = view_scope[direction]
        for scope in ("all", "clean"):
            metric = f"macro_f1_{scope}"
            for kind in ("raw", "cal"):
                np.testing.assert_allclose(block["parent"][kind][metric]["mean"],
                                           archived[direction]["overall"][kind][metric]["mean"], atol=1e-12)
            np.testing.assert_allclose(block["pixel_metric"]["cal"][metric]["mean"],
                                       view_scope[scope]["augmented"]["mean"], atol=1e-12)
        if block["parent"]["confusion_by_seed"] != archived[direction]["overall"]["confusion_by_seed"]:
            raise ValueError("Parent/raw confusion differs from archived NB4 results")
        scores[direction] = block
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "score"))
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "probe":
        export_probe(args.onnx)
        return
    if args.out is None:
        parser.error("score requires --out")
    if args.out.exists():
        raise SystemExit("One-shot output directory already exists")
    split, inner = load_protocol()
    session, ort_version = load_session(args.onnx)
    folds = prepare_folds(split)
    geometry, parity, examples, shared = prepare_geometry(folds, inner, session)
    latency = timings(session, examples)
    parity_max = max(parity.values())
    args.out.mkdir(parents=True, exist_ok=False)
    lock = {"split_sha256": SPLIT_HASH, "source_sha256": LOCK, "evaluator_sha256": digest(Path(__file__)),
            "inner_replay_sha256": digest(RESULTS/"comparison.json"), "onnx_sha256": digest(args.onnx),
            "cross_view_folds": len(folds)}
    write_json(args.out/"one_shot_started.json", lock)
    results = score_outer(folds, geometry, inner, shared)
    quality = {
        d: results[d]["pixel_metric"]["cal"]["macro_f1_clean"]["mean"] >
        max(0.4983, results[d]["pixel_metric"]["raw"]["macro_f1_clean"]["mean"]) for d in DIRECTIONS
    }
    write_json(args.out/"report.json", {
        **lock, "outer_fold_scored_once": True, "outer_rep_views_already_seen_across_inner": shared,
        "independent_external_holdout": False, "results": results,
        "parity": {"max_abs_deg": parity_max, "limit": PARITY_LIMIT,
                   "pass": parity_max <= PARITY_LIMIT, "by_view": parity},
        "angle_stage_latency": {**latency, "budget_ms": LATENCY_LIMIT_MS,
                                "pass": latency["p95_ms"] < LATENCY_LIMIT_MS,
                                "ort": ort_version, "provider": "CPUExecutionProvider"},
        "directional_f1_pass_on_reused_benchmark": quality,
    })
    print(f"Outer replay complete: {len(folds)} folds, {shared} rep-views shared with inner; parity {parity_max:.8g}")


if __name__ == "__main__":
    main()





