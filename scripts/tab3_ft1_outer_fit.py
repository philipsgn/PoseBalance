"""Fit the frozen FT-1 outer models on source-camera training subjects only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_aspect_ratio_inner import check_recordings, prepare_recording
from scripts.tab3_residual_study import fold_jobs
from scripts.train_tab3_cloud import SPLITS, _load_source_bundle, release_cuda, train_one
from src.tab3_coach.ft1_checkpoint_onnx import PIXEL_CHECKPOINTS


def digest(path, *, lf=False):
    data = path.read_bytes()
    return sha256(data.replace(b"\r\n", b"\n") if lf else data).hexdigest()


def read_lock(path):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if (lock["outer_test_scored"] or not lock["one_score_run"]
            or lock["split_sha256"] != digest(SPLITS, lf=True)
            or {int(k): v for k, v in lock["checkpoints_zero_based"].items()} != PIXEL_CHECKPOINTS
            or (lock["limb_alpha"], lock["trunk_alpha"], lock["causal_frames"], lock["mask_erroneous_per_view"])
            != (0.5, 0.0, 21, 15)
            or any(digest(ROOT/file, lf=True) != value for file, value in lock["source_sha256_lf"].items())):
        raise ValueError("Frozen FT-1 sources, split, mask or configuration differ")
    fit = lock["fit_budget"]
    if (fit["fits"], fit["epochs"], fit["batch_size"], fit["seeds"]) != (60, 12, 512, [42, 123, 777]):
        raise ValueError("Frozen training budget differs")
    return lock


def jobs_for_lock():
    split = json.loads(SPLITS.read_text(encoding="utf-8"))
    ids = {r["video_id"]: str(r["person_id"]) for r in split["recordings"]}
    jobs = []
    for name, seed, index, direction, source, target, fold in fold_jobs(split):
        if source is None:
            continue
        train, held = sorted(fold["train_recordings"]), sorted(fold["test_recordings"])
        subject = str(fold["test_subject"])
        if (set(train) & set(held) or {ids[v] for v in held} != {subject}
                or {ids[v] for v in train} != set(ids.values()) - {subject}
                or source == target):
            raise ValueError(f"Bad split membership for {name}")
        jobs.append((name, seed, index, direction, source, target, subject, train, held))
    if len(jobs) != 60:
        raise ValueError("Expected 60 outer Cross-View jobs")
    return ids, jobs


def fit(lock_path, dims, expected, data, cache, out):
    import torch

    lock = read_lock(lock_path)
    if not torch.cuda.is_available():
        raise RuntimeError("Outer fits require the private GPU notebook")
    ids, jobs = jobs_for_lock()
    bundle = _load_source_bundle("gate_b", data, cache, with_training_windows=False)
    check_recordings(bundle, ids)
    if set(dims) != {"/".join(key) for key in bundle}:
        raise ValueError("Incomplete frozen dimensions")
    for key, rec in bundle.items():
        _, _, _, rec["win"], rec["tgt"] = prepare_recording(rec, cache, dims["/".join(key)]["width_height"])

    budget = lock["fit_budget"]
    epochs, batch = budget["epochs"], budget["batch_size"]
    actual = {}
    for name, _, _, _, source, _, _, train, _ in jobs:
        n = sum(int(np.count_nonzero(bundle[v, source]["lw"] > 0)) for v in train)
        actual[name] = {"eligible_source_frames": n, "samples": epochs * n,
                        "steps": epochs * ((n + batch - 1) // batch)}
    if actual != expected:
        raise ValueError("Source frame mask/budget differs from the frozen local preflight")
    out.mkdir(parents=True, exist_ok=False)
    (out/"checkpoints").mkdir()
    with (out/"fit_ledger.jsonl").open("x", encoding="utf-8") as ledger:
        for count, (name, seed, index, direction, source, target, subject, train, held) in enumerate(jobs, 1):
            print(f"[{count}/60] {name}", flush=True)
            fit_items = [bundle[v, source] for v in train]
            info = {"job": name, "seed": seed, "index": index, "direction": direction, "src": source, "dst": target,
                    "held_subject": subject, "fit_ids": train, "held_ids": held,
                    "lock_sha256": digest(lock_path, lf=True)}
            arrays = [np.concatenate([r[key] for r in fit_items]) for key in ("win", "tgt", "lw")]
            eligible = int((arrays[2] > 0).sum())
            steps = epochs * ((eligible + batch - 1) // batch)
            stat = {}
            model = train_one("residual_mlp", *arrays, epochs, batch, seed, training_stats=stat)
            del arrays
            if stat != {"samples": epochs * eligible, "steps": steps}:
                raise ValueError(f"Unexpected training budget for {name}")
            checkpoint = out/"checkpoints"/f"{name}.pt"
            torch.save({**info, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, checkpoint)
            ledger.write(json.dumps({**info, **stat, "eligible_source_frames": eligible,
                                     "checkpoint_sha256": digest(checkpoint)}) + "\n")
            ledger.flush()
            del model
            release_cuda()
    print("60 fixed outer source fits completed; no held-out scoring", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "dimensions", "budget", "data", "cache", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    fit(args.lock, json.loads(args.dimensions.read_text(encoding="utf-8"))["dimensions"],
        json.loads(args.budget.read_text(encoding="utf-8")), args.data, args.cache, args.out)

