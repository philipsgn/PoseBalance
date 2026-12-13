"""Report REHAB24-6 raw strata or three-seed held-out fold evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_tab3_cloud import DATA, SPLITS, _load_source_bundle, _score_bundle_slices


def subject_sufficient_stats(rows, subjects, method):
    """Columns: abs/squared/count, all and clean confusion cells."""
    stats = np.zeros((len(subjects), 11), dtype=np.float64)
    index = {subject: i for i, subject in enumerate(subjects)}
    for row in rows:
        stat = stats[index[row["person_id"]]]
        stat[:3] += (row.get(method + "_abs_sum", 0), row.get(method + "_squared_sum", 0), row["angle_count"])
        predicted = row[method + "_correct"]
        if predicted is not None:
            cell = 2 * row["correctness"] + predicted
            stat[3 + cell] += 1
            if not row["mocap_erroneous"]:
                stat[7 + cell] += 1
    return stats


def scores(stats):
    def divide(a, b, empty=np.nan):
        return np.divide(a, b, out=np.full_like(a, empty, dtype=float), where=b > 0)

    def macro_f1(conf):
        tn, fp, fn, tp = np.moveaxis(conf, -1, 0)
        return (divide(2 * tn, 2 * tn + fp + fn, 0) + divide(2 * tp, 2 * tp + fp + fn, 0)) / 2

    return np.stack((divide(stats[..., 0], stats[..., 2]), np.sqrt(divide(stats[..., 1], stats[..., 2])),
                     macro_f1(stats[..., 3:7]), macro_f1(stats[..., 7:11])), axis=-1)


def summarize(rows, calibrated):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row.get("seed")].append(row)
    if calibrated:
        if len(by_seed) < 3 or None in by_seed:
            raise ValueError("Held-out results require three distinct seeds")
        identity = lambda row: (row["person_id"], row["video_id"], row["camera"], row["lo"], row["hi_exclusive"])
        key_sets = [{identity(row) for row in subset} for subset in by_seed.values()]
        if any(len(keys) != len(subset) for keys, subset in zip(key_sets, by_seed.values())) or any(
            keys != key_sets[0] for keys in key_sets[1:]
        ):
            raise ValueError("Duplicate or incomplete held-out rep evidence")
    subjects = sorted({row["person_id"] for row in rows})
    draws = np.random.default_rng(2026).multinomial(
        len(subjects), np.full(len(subjects), 1 / len(subjects)), size=1000,
    )
    names = ("mae_deg", "rmse_deg", "macro_f1_all", "macro_f1_clean")
    result = {"subjects": len(subjects), "seeds": list(by_seed) if calibrated else [],
              "view_reps_per_seed": [len(v) for v in by_seed.values()],
              "valid_reps_per_seed": [sum(r["raw_correct"] is not None for r in v) for v in by_seed.values()]}
    centers, intervals = {}, {}
    for method in ("raw", "cal") if calibrated else ("raw",):
        summaries = [subject_sufficient_stats(v, subjects, method) for v in by_seed.values()]
        centers[method] = np.array([scores(a.sum(axis=0)) for a in summaries])
        intervals[method] = np.array([scores(draws @ a) for a in summaries]).mean(axis=0)

    def report(point, bootstrap):
        out = {}
        for i, name in enumerate(names):
            draws_i = bootstrap[:, i]
            finite = draws_i[np.isfinite(draws_i)]
            valid = len(finite) and len(subjects) >= 2
            value = point[:, i]
            out[name] = {"mean": float(value.mean()) if np.isfinite(value).all() else None,
                         "seed_sd": float(value.std(ddof=1)) if len(value) > 1 and np.isfinite(value).all() else None,
                         "participant_ci95": np.percentile(finite, [2.5, 97.5]).tolist() if valid else None}
        return out
    for key in centers:
        result[key] = report(centers[key], intervals[key])
    if calibrated:
        result["cal_minus_raw"] = report(centers["cal"] - centers["raw"], intervals["cal"] - intervals["raw"])
    return result


def read_raw(cache_zip):
    import tempfile
    scratch = ROOT / ".pytest_cache"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        stage = Path(temp)
        with ZipFile(cache_zip) as z:
            for entry in z.infolist():
                name = Path(entry.filename)
                if len(name.parts) == 1 and name.suffix == ".npz":
                    with z.open(entry) as source, (stage / name.name).open("xb") as target:
                        target.write(source.read())
        bundle = _load_source_bundle("gate_b", DATA, stage, with_training_windows=False)
    if len(bundle) != 130:
        raise ValueError(f"Expected 130 views, got {len(bundle)}")
    rows = []
    _score_bundle_slices(((rec, rec["raw"]) for rec in bundle.values()), rep_evidence=rows.append)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache-zip", type=Path)
    source.add_argument("--fold-evidence", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    calibrated = args.fold_evidence is not None
    if calibrated:
        rows = [json.loads(line) for line in args.fold_evidence.read_text(encoding="utf-8").splitlines()]
        if not rows:
            raise ValueError("No held-out predictions")
        expected = [str(fold["test_subject"]) for fold in json.loads(SPLITS.read_text())["loso_folds"]]
        counts = {("loso", None): 2144, ("cross_view", "c17"): 1072, ("cross_view", "c18"): 1072}
        for row in rows:
            fold = row["fold"]
            if not 0 <= fold < len(expected) or row["person_id"] != expected[fold]:
                raise ValueError("Unexpected held-out participant")
            if ((row["protocol"], row["train_camera"]) not in counts
                    or row["camera"] not in ("c17", "c18") or row["camera"] == row["train_camera"]):
                raise ValueError("Invalid held-out camera direction")
        packages = defaultdict(list)
        for row in rows:
            packages[(row["source"], row["candidate"], row["protocol"], row["train_camera"])].append(row)
        for source_name, candidate in {name[:2] for name in packages}:
            for (protocol, camera), n in counts.items():
                entries = packages.get((source_name, candidate, protocol, camera), [])
                if len(entries) != n * len({row["seed"] for row in rows}) or not entries:
                    raise ValueError("Incomplete held-out protocol or camera direction")
    else:
        rows = read_raw(args.cache_zip)
        packages = {("gate_b", "raw", "raw_only", None): rows}
    result = {"scope": "held-out fold predictions" if calibrated else "raw inputs only; no held-out calibrated predictions",
              "participant_bootstrap": {"replicates": 1000, "seed": 2026}, "comparisons": []}
    for (source_name, candidate, protocol, train_camera), entries in packages.items():
        if len({row["person_id"] for row in entries}) != 10:
            raise ValueError("Expected complete held-out coverage of all 10 participants")
        groups = defaultdict(list)
        for row in entries:
            for field in ("camera", "exercise_id", "person_id"):
                groups[(field, row[field])].append(row)
            groups[("camera/exercise", f'{row["camera"]}/{row["exercise_id"]}')].append(row)
        result["comparisons"].append({"source": source_name, "candidate": candidate,
                                      "protocol": protocol, "train_camera": train_camera,
                                      "overall": summarize(entries, calibrated),
                                      "strata": [{"type": field, "value": value, **summarize(subset, calibrated)}
                                                 for (field, value), subset in sorted(groups.items())]})
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(f"Saved {len(rows)} rep-view records to {args.output}")


if __name__ == "__main__":
    main()
