"""Refit deployment FT-1 without choosing checkpoints from evaluation scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_aspect_ratio_inner import check_recordings, prepare_recording
from hashlib import sha256
from scripts.tab3_ft1_outer_fit import digest, jobs_for_lock, read_lock
from scripts.train_tab3_cloud import _load_source_bundle, release_cuda, train_one


def check_deployment_lock(path, outer_path):
    lock = json.loads(path.read_text(encoding="utf-8"))
    outer = read_lock(outer_path)
    recipe = lock["training"]
    if (lock["outer_rescore_allowed"] or lock["split_sha256"] != outer["split_sha256"]
            or lock["outer_protocol_sha256_lf"] != digest(outer_path, lf=True)
            or lock["geometry_onnx_sha256"] != outer["geometry_onnx_sha256"]
            or lock["mask_erroneous_per_view"] != 15
            or (recipe["seeds"], recipe["deploy_seed"], recipe["epochs"], recipe["batch_size"],
                recipe["people"], recipe["views"], recipe["fit_count"]) != ([42, 123, 777], 42, 12, 512, 10, 130, 3)):
        raise ValueError("Deployment recipe no longer matches the freeze")
    return lock


def validate_locked_roster(ids, jobs, expected_people):
    """`ids` is sequence/recording -> participant, not participant -> sequence."""
    if len(set(map(str, ids.values()))) != int(expected_people) or len(jobs) != 60:
        raise ValueError("Frozen split must contain ten people and the unchanged 60-fold roster")


def train(lock_path, outer_path, dims, data, cache, out):
    import torch

    lock = check_deployment_lock(lock_path, outer_path)
    if not torch.cuda.is_available():
        raise RuntimeError("Use the approved private T4 notebook")
    recipe = lock["training"]
    ids, jobs = jobs_for_lock()
    validate_locked_roster(ids, jobs, recipe["people"])
    bundle = _load_source_bundle("gate_b", data, cache, with_training_windows=False)
    check_recordings(bundle, ids)
    if set(dims) != {"/".join(key) for key in bundle} or len(set(ids.values())) != recipe["people"]:
        raise ValueError("Expected the complete locked 10-subject bundle")
    fit_views = sorted(bundle)
    if len(fit_views) != recipe["views"] or {camera for _, camera in fit_views} != {"c17", "c18"}:
        raise ValueError("Expected exactly 130 views from both cameras")
    xs, ys, ws = [], [], []
    for key in fit_views:
        rec = bundle[key]
        _, _, _, window, target = prepare_recording(rec, cache, dims["/".join(key)]["width_height"])
        xs.append(window)
        ys.append(target)
        ws.append(rec["lw"])
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    del xs, ys, ws
    if int(np.count_nonzero(w > 0)) != recipe["eligible_frames_per_fit"]:
        raise ValueError("Full-cohort valid loss mask differs from preflight")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(lock_path, out / "deployment_lock.json")
    shutil.copy2(outer_path, out / "outer_protocol_lock.json")
    with (out/"refit_ledger.jsonl").open("x", encoding="utf-8") as ledger:
        for seed in recipe["seeds"]:
            stats = {}
            model = train_one("residual_mlp", x, y, w, recipe["epochs"], recipe["batch_size"], seed,
                              training_stats=stats)
            if stats != {"samples": recipe["samples_per_fit"], "steps": recipe["steps_per_fit"]}:
                raise ValueError(f"Changed fit budget for seed {seed}")
            info = {"seed": seed, "people": sorted(set(ids.values())), "views": [list(k) for k in fit_views],
                    "deployment_seed": recipe["deploy_seed"], "split_sha256": lock["split_sha256"],
                    "lock_sha256": digest(lock_path, lf=True), "outer_rescored": False, **stats}
            path = out/f"seed{seed}.pt"
            torch.save({**info, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path)
            checkpoint_sha = sha256(path.read_bytes()).hexdigest()
            ledger.write(json.dumps({**info, "checkpoint_sha256": checkpoint_sha}) + "\n")
            ledger.flush()
            print(f"Completed fixed refit seed {seed}; sha256={checkpoint_sha}; outer scoring not run", flush=True)
            del model
            release_cuda()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "outer-lock", "dimensions", "data", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    train(args.lock, args.outer_lock, json.loads(args.dimensions.read_text(encoding="utf-8"))["dimensions"],
          args.data, args.cache, args.out)
