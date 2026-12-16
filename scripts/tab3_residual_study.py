"""Train and replay the preregistered NB4 residual shrinkage study."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_tab3_strata import summarize, subject_sufficient_stats
from scripts.train_tab3_cloud import (
    DATA, SEEDS, SPLITS, _load_source_bundle, _predict_residual, _score_bundle_slices,
    load_rehab24, release_cuda, train_one, validate_fold,
)
from src.tab3_coach.angles_2d import EXERCISE_META

CAMERAS = ("c17", "c18")
ALPHAS = (0.0, 0.5, 1.0)
RAW_TRUNK_CANDIDATE = "raw_trunk_for_rep_fsm"
RAW_TRUNK_SCALES = (0.5,) * 8 + (0.0,)
EXPERIMENT = {
    "schema": 1, "source": "gate_b", "model": "residual_mlp", "epochs": 12,
    "batch_size": 512, "seeds": list(SEEDS), "candidate_alpha": 0.5, "reference_alphas": [0.0, 1.0],
}


def fold_jobs(split):
    for seed in SEEDS:
        for index, fold in enumerate(split["loso_folds"]):
            for protocol, src, dst in (
                ("loso", None, None), ("c17_to_c18", "c17", "c18"), ("c18_to_c17", "c18", "c17"),
            ):
                name = f"{protocol}_s{seed}_fold{index:02d}"
                yield name, seed, index, protocol, src, dst, fold


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _expected_views(fold, dst):
    return {(video, camera) for video in fold["test_recordings"] for camera in ((dst,) if dst else CAMERAS)}


def _pack(path, held_out, checkpoint_sha):
    metadata = []
    chunks = defaultdict(list)
    for rec, residual in held_out:
        raw = rec["raw"]
        if residual.shape != raw.shape or not np.isfinite(residual).all():
            raise ValueError("Invalid pre-clamp residual")
        metadata.append({
            **{k: rec[k] for k in ("video_id", "camera", "person_id", "reps")}, "frames": len(raw),
        })
        for key, value in (("raw", raw), ("residual", residual), ("gt3d", rec["gt3d"]), ("valid", rec["valid"])):
            chunks[key].append(value)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("xb") as handle:
        np.savez_compressed(handle, metadata=json.dumps(metadata), checkpoint_sha=checkpoint_sha,
                            **{name: np.concatenate(values) for name, values in chunks.items()})
    temporary.replace(path)


def _read(path, checkpoint, fold, dst, recordings):
    with np.load(path, allow_pickle=False) as archive:
        if archive["checkpoint_sha"].item() != _digest(checkpoint):
            raise ValueError(f"Checkpoint mismatch for {path.stem}")
        metadata = json.loads(archive["metadata"].item())
        arrays = {k: archive[k] for k in ("raw", "residual", "gt3d", "valid")}
    end = sum(rec["frames"] for rec in metadata)
    if (arrays["valid"].shape != (end,) or arrays["valid"].dtype != np.bool_
            or any(a.shape != (end, 9) or not np.isfinite(a).all()
                   for k, a in arrays.items() if k != "valid")):
        raise ValueError(f"Malformed arrays in {path.stem}")
    keys = [(r["video_id"], r["camera"]) for r in metadata]
    if len(keys) != len(set(keys)) or set(keys) != _expected_views(fold, dst):
        raise ValueError(f"Wrong held-out view coverage in {path.stem}")
    offset = 0
    result = []
    for rec in metadata:
        video = rec["video_id"]
        start, offset = offset, offset + rec["frames"]
        if (rec["frames"] < 1 or str(rec["person_id"]) != str(fold["test_subject"])
                or not rec["reps"]
                or any(not 0 <= rep["lo"] < rep["hi"] <= rec["frames"]
                       or int(rep["exercise_id"]) != int(recordings[video]["exercise_id"])
                       or rep["mocap_erroneous"] not in (0, 1) or rep["correctness"] not in (0, 1)
                       for rep in rec["reps"])):
            raise ValueError(f"Invalid held-out rep metadata for {video} in {path.stem}")
        result.append(({**rec, **{k: arrays[k][start:offset] for k in ("raw", "gt3d", "valid")}},
                       arrays["residual"][start:offset]))
    return result


def train_study(out, split, manifest, data_root, cache_dir):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable Kaggle GPU T4 before NB4 training")
    jobs = list(fold_jobs(split))
    bundle = _load_source_bundle("gate_b", data_root, cache_dir)
    views = {(r["video_id"], cam) for r in split["recordings"] for cam in CAMERAS}
    labels = load_rehab24(data_root)
    if (len(jobs) != 90 or len(views) != 130 or set(bundle) != views or len(labels) != 1072
            or sum(r["mocap_erroneous"] for r in labels) != 15):
        raise ValueError("NB4 requires the full frozen Gate B bundle and 15 erroneous reps")
    if (sum(len(r["reps"]) for r in bundle.values()) != 2144
            or sum(rep["mocap_erroneous"] for r in bundle.values() for rep in r["reps"]) != 30
            or any(not r["valid"].any() or any(rep["mocap_erroneous"] and r["lw"][rep["lo"]:rep["hi"]].any()
                                              for rep in r["reps"]) for r in bundle.values())):
        raise ValueError("Aligned rep coverage or erroneous MoCap training mask changed")
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for number, (name, seed, _, protocol, src, dst, fold) in enumerate(jobs, 1):
        print(f"[{number}/{len(jobs)}] {name}", flush=True)
        train_ids = set(fold["train_recordings"])
        test_keys = _expected_views(fold, dst)
        train = [r for (video, cam), r in bundle.items() if video in train_ids and (src is None or cam == src)]
        test = [r for key, r in bundle.items() if key in test_keys]
        validate_fold(train, test)
        x, y, w = (np.concatenate([r[key] for r in train]) for key in ("win", "tgt", "lw"))
        model = train_one(EXPERIMENT["model"], x, y, w, EXPERIMENT["epochs"], EXPERIMENT["batch_size"], seed)
        del x, y, w
        checkpoint = out / f"{name}.pt"
        torch.save({**manifest, "job": name, "seed": seed, "protocol": protocol,
                    "train_subjects": sorted({r["person_id"] for r in train}),
                    "test_subject": str(fold["test_subject"]),
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                   checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        _pack(out / f"{name}.npz", ((r, _predict_residual(model, r["win"])) for r in test), _digest(checkpoint))
        del model
        release_cuda()


def _rep_identity(row):
    return tuple(row[k] for k in ("video_id", "camera", "person_id", "exercise_id", "lo", "hi_exclusive",
                                   "mocap_erroneous", "correctness", "valid_frames"))


def _summary(rows):
    report = summarize(rows, calibrated=True)
    subjects = sorted({r["person_id"] for r in rows})
    report["confusion_order"] = ["tn", "fp", "fn", "tp"]
    report["confusion_by_seed"] = {}
    for seed in SEEDS:
        by_seed = [r for r in rows if r["seed"] == seed]
        report["confusion_by_seed"][str(seed)] = {}
        for method in ("raw", "cal"):
            counts = subject_sufficient_stats(by_seed, subjects, method).sum(axis=0).astype(int)
            report["confusion_by_seed"][str(seed)][method] = {"all": counts[3:7].tolist(),
                                                              "clean": counts[7:11].tolist()}
    return report


def score_study(out, split, manifest):
    return _score_variants(out, split, manifest, {f"{alpha:.2f}": alpha for alpha in ALPHAS})


def score_raw_trunk(out, split, manifest):
    report = _score_variants(out, split, manifest, {
        RAW_TRUNK_CANDIDATE: np.asarray(RAW_TRUNK_SCALES, dtype=np.float32),
    })
    report["residual_scales_by_angle_index"] = list(RAW_TRUNK_SCALES)
    report["evaluation_scope"] = "single fixed post-result CPU replay on the reused benchmark"
    return report


def _score_variants(out, split, manifest, scales_by_variant):
    if json.loads((out / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("Study configuration or frozen split hash mismatch")
    recordings = {r["video_id"]: r for r in split["recordings"]}
    jobs = list(fold_jobs(split))
    expected = {job[0] for job in jobs}
    if len(jobs) != 90 or any({p.stem for p in out.glob(ext)} != expected for ext in ("*.npz", "*.pt")):
        raise ValueError("Expected 90 complete held-out fold archives")
    groups = defaultdict(list)
    for name, seed, index, protocol, _, dst, fold in jobs:
        items = _read(out / f"{name}.npz", out / f"{name}.pt", fold, dst, recordings)
        for variant, scale in scales_by_variant.items():
            def record(rep):
                groups[variant, protocol].append({**rep, "seed": seed, "fold": index})

            _score_bundle_slices(((rec, np.clip(rec["raw"] + scale * residual, 0, 180))
                                  for rec, residual in items), rep_evidence=record)
    report = {**manifest, "status": "MEASURED_STUDY_NOT_GATE_ACCEPTANCE",
              "bootstrap": {"cluster": "person_id", "replicates": 1000, "seed": 2026}, "scores": {}}
    for variant in scales_by_variant:
        loso = groups[variant, "loso"]
        cross_view = groups[variant, "c17_to_c18"] + groups[variant, "c18_to_c17"]
        scores = {}
        for seed in SEEDS:
            both = [[_rep_identity(r) for r in entries if r["seed"] == seed] for entries in (loso, cross_view)]
            if (len(both[0]) != 2144 or len(set(both[0])) != 2144 or sorted(both[0]) != sorted(both[1])
                    or any(sum(row[1] == camera and row[6] for row in both[0]) != 15
                           or sum(row[1] == camera for row in both[0]) != 1072 for camera in CAMERAS)):
                raise ValueError("LOSO/Cross-View rep coverage or 15-rep mask mismatch")
        for label, rows in (("loso", loso), ("cross_view", cross_view),
                            ("c17_to_c18", groups[variant, "c17_to_c18"]),
                            ("c18_to_c17", groups[variant, "c18_to_c17"])):
            scores[label] = {"overall": _summary(rows), "exercises": {
                str(exercise): {"name": meta["name"], **_summary([r for r in rows if int(r["exercise_id"]) == exercise])}
                for exercise, meta in EXERCISE_META.items()
            }}
        report["scores"][variant] = scores
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "score", "score-raw-trunk"))
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    split_bytes = SPLITS.read_bytes()
    if args.mode == "score-raw-trunk":
        # Match the tracked Git blob used by Kaggle on an autocrlf checkout.
        split_bytes = split_bytes.replace(b"\r\n", b"\n")
    split = json.loads(split_bytes)
    manifest = {**EXPERIMENT, "split_sha256": sha256(split_bytes).hexdigest()}
    if args.mode == "train":
        if args.cache_dir is None:
            parser.error("train requires --cache-dir")
        train_study(args.study_dir, split, manifest, args.data_root, args.cache_dir)
    elif args.mode == "score":
        report = score_study(args.study_dir, split, manifest)
        path = args.study_dir / "cpu_report.json"
        with path.with_suffix(".tmp").open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        path.with_suffix(".tmp").replace(path)
        print(f"Scored 90 held-out folds on CPU: {path}", flush=True)
    else:
        path = args.study_dir / "cpu_report_raw_trunk.json"
        with path.open("x", encoding="utf-8") as stream:
            report = score_raw_trunk(args.study_dir, split, manifest)
            json.dump(report, stream, indent=2, allow_nan=False)
        print(f"Scored the fixed raw-trunk candidate over 90 folds on CPU: {path}", flush=True)


if __name__ == "__main__":
    main()
