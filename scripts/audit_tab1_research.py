"""Research-only audit of the frozen Gate A sequence split and hypothetical groups."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_tab1_cloud import (
    CLASSES, PKL_ROOT, SPLIT_PATH, SEQUENCE_SPLIT_PATH, build_model,
    index_scoliosis1k_pkls, _tensorize,
)
from src.tab1_gait.gait_preprocessor import JOINTS

SEEDS = (42, 43, 44)
EPOCHS = 8
BATCH = 32
COVERAGES = (.5, .6, .7, .8, .9)
EDGES = np.array([(5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (6, 8),
                  (7, 9), (8, 10), (11, 13), (12, 14), (13, 15), (14, 16)])
GROUP_CUT = float(np.log(1.06))
BOOTSTRAPS = 1000


def write_json(path, data):
    # Exclusive creation keeps prior protocol and output immutable on rerun.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def signature(sequence):
    left, right = EDGES.T
    distances = np.linalg.norm(sequence[:, left, :2] - sequence[:, right, :2], axis=-1)
    valid = ((sequence[:, left, 2] >= .5) & (sequence[:, right, 2] >= .5) &
             (distances > 0) & np.isfinite(distances))
    if np.any(valid.sum(axis=0) < 30):
        return None
    logs = np.log([np.median(distances[valid[:, i], i]) for i in range(len(EDGES))])
    return logs - logs.mean()


def hypothetical_groups(signatures):
    complete = [i for i, value in enumerate(signatures) if value is not None]
    groups = np.arange(len(signatures))
    if len(complete) >= 2:
        features = np.stack([signatures[i] for i in complete]) / np.sqrt(len(EDGES))
        cluster = AgglomerativeClustering(n_clusters=None, linkage="complete",
                                         distance_threshold=GROUP_CUT).fit_predict(features)
        groups[complete] = cluster + len(signatures)
    return groups


def group_folds(labels, groups):
    folds = []
    for pool, test in GroupKFold(n_splits=3).split(labels, groups=groups):
        choices = GroupKFold(n_splits=5).split(labels[pool], groups=groups[pool])
        for fit_rel, val_rel in choices:
            fit, val = pool[fit_rel], pool[val_rel]
            if len(set(labels[fit])) == len(set(labels[val])) == 3:
                break
        else:
            raise ValueError("No inner fold has all classes in fitting and validation")
        if len(set(labels[test])) != 3:
            raise ValueError("Grouped test fold is missing a class")
        if (set(groups[fit]) & set(groups[val]) or set(groups[fit]) & set(groups[test])
                or set(groups[val]) & set(groups[test])):
            raise ValueError("Hypothetical groups cross partitions")
        folds.append((fit, val, test))
    return folds


def metrics(confusion):
    diag = np.diagonal(confusion, axis1=-2, axis2=-1)
    actual = confusion.sum(axis=-1)
    denom = actual + confusion.sum(axis=-2)
    f1 = np.divide(2 * diag, denom, out=np.zeros_like(diag, dtype=float), where=denom > 0)
    recall = np.divide(diag, actual, out=np.zeros_like(diag, dtype=float), where=actual > 0)
    return f1, recall


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5], axis=0)
    return {"lo": lo.tolist(), "hi": hi.tolist()}


def count_cells(labels, pred):
    return np.bincount(3 * labels + pred, minlength=9).reshape(3, 3)


def bootstrap_weights(labels, groups=None):
    rng = np.random.default_rng(2026)
    if groups is not None:
        _, inverse = np.unique(groups, return_inverse=True)
        n = int(inverse.max()) + 1
        return rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)[:, inverse]
    weights = np.zeros((BOOTSTRAPS, len(labels)), dtype=np.int32)
    for label in range(3):
        idx = np.flatnonzero(labels == label)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=BOOTSTRAPS)
    return weights


def summarize(labels, probs, masks=None, groups=None):
    pred = probs.argmax(axis=2)
    masks = np.ones_like(pred, dtype=bool) if masks is None else masks
    weights = bootstrap_weights(labels, groups)
    confusions, boot = [], []
    for result, keep in zip(pred, masks):
        confusions.append(count_cells(labels[keep], result[keep]))
        encoded = np.eye(9, dtype=np.float32)[3 * labels + result] * keep[:, None]
        boot.append((weights.astype(np.float32) @ encoded).reshape(-1, 3, 3))
    values = np.asarray(confusions)
    f1, rc = metrics(values)
    f1boot, rcboot = metrics(np.asarray(boot))
    f1_by_seed = f1.mean(axis=1)
    return {
        "seed_macro_f1": f1_by_seed.tolist(),
        "macro_f1_mean": float(f1_by_seed.mean()),
        "macro_f1_seed_sd": float(f1_by_seed.std(ddof=1)) if len(f1_by_seed) > 1 else None,
        "macro_f1_sampling_ci95": ci(f1boot.mean(axis=(0, 2))),
        "sampling_unit": "hypothetical cluster" if groups is not None else "sequence, descriptive",
        "f1_class_mean": f1.mean(axis=0).tolist(),
        "recall_class_mean": rc.mean(axis=0).tolist(),
        "f1_class_sampling_ci95": ci(f1boot.mean(axis=0)),
        "recall_class_sampling_ci95": ci(rcboot.mean(axis=0)),
        "confusion_per_seed": values.tolist(),
        "coverage_per_seed": masks.mean(axis=1).tolist(),
        "coverage_sampling_ci95": ci((weights @ masks.mean(axis=0)) / weights.sum(axis=1)),
        "retained_class_counts_per_seed": [np.bincount(labels[mask], minlength=3).tolist() for mask in masks],
    }


def selective_summary(labels, probs, keep=None):
    predictions = probs.argmax(axis=2)
    keep = np.ones_like(predictions, dtype=bool) if keep is None else keep
    counts = keep.sum(axis=1)
    wrong = (predictions != labels) & keep
    point = [float(errors / n) if n else None for errors, n in zip(wrong.sum(axis=1), counts)]
    weights = bootstrap_weights(labels)
    tried = weights @ keep.T
    errors = weights @ wrong.T
    complete = np.all(tried > 0, axis=1)
    all_seeds_have_predictions = all(n > 0 for n in counts)
    result = summarize(labels, probs, keep)
    if not all_seeds_have_predictions:
        result["seed_macro_f1"] = [f1 if n else None for f1, n in zip(result["seed_macro_f1"], counts)]
        for key in ("macro_f1_mean", "macro_f1_seed_sd", "macro_f1_sampling_ci95", "f1_class_mean",
                    "recall_class_mean", "f1_class_sampling_ci95", "recall_class_sampling_ci95"):
            result[key] = None
    result.update(error_rate_per_seed=point,
                  mean_error_rate=float(np.mean(point)) if all_seeds_have_predictions else None,
                  error_rate_seed_sd=float(np.std(point, ddof=1)) if len(point) > 1 and all_seeds_have_predictions else None,
                  error_rate_sampling_ci95=ci((errors[complete] / tried[complete]).mean(axis=1))
                  if complete.any() else None)
    return result


def risk_report(labels, predictions, thresholds):
    maximum = predictions.max(axis=2)
    entropy = -(predictions * np.log(np.clip(predictions, 1e-12, 1))).sum(axis=2)
    curve = [{"target_validation_coverage": 1.0, **selective_summary(labels, predictions)}]
    for target, cutoffs in zip(COVERAGES, np.asarray(thresholds).T):
        curve.append({"target_validation_coverage": target, "locked_cutoffs": cutoffs.tolist(),
                      **selective_summary(labels, predictions, maximum >= cutoffs[:, None])})
    return {"curve": curve, "unchanged_runtime_threshold_reference": selective_summary(
        labels, predictions, (maximum >= .45) & (entropy <= 1.05))}


def prepare(out):
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    frozen = json.loads(SEQUENCE_SPLIT_PATH.read_text(encoding="utf-8"))
    lookup = index_scoliosis1k_pkls()
    ids = np.array(sorted(lookup))
    part_ids = split["TRAIN_SET"] + split["TEST_SET"]
    if (len(set(part_ids)) != len(part_ids) or set(ids) != set(part_ids)
            or frozen["source_sha256"] != sha(SPLIT_PATH.read_bytes())
            or frozen["TEST_SET"] != split["TEST_SET"]
            or sorted(frozen["FIT_SET"] + frozen["VALIDATION_SET"]) != sorted(split["TRAIN_SET"])):
        raise ValueError("Split coverage, disjoint IDs or frozen membership does not match")
    paths = list(PKL_ROOT.rglob("*.pkl"))
    if len(paths) != len(ids):
        raise ValueError("Duplicate or unindexed sequence files")
    rows, signatures, hashes, scans = [], [], [], []
    for sid in ids:
        p, kind = lookup[sid]
        blob = p.read_bytes()
        arr = np.asarray(pickle.loads(blob), dtype=np.float32)
        if arr.shape != (300, 17, 3) or not np.isfinite(arr).all() or p.relative_to(PKL_ROOT).parts[1] != kind:
            raise ValueError(f"Invalid sequence or path label: {sid}")
        label = CLASSES.index(kind)
        if sum(item["class_index"] == label for item in scans) < 5:
            scans.append({"id": str(sid), "folder_label": kind, "class_index": label,
                          "shape": list(arr.shape), "confidence_median": float(np.median(arr[..., 2]))})
        rows.append((arr, label))
        signatures.append(signature(arr))
        hashes.append(sha(arr.tobytes()))
    labels = np.array([r[1] for r in rows])
    indices = {sid: i for i, sid in enumerate(ids)}
    official = tuple(np.array([indices[sid] for sid in frozen[key]])
                     for key in ("FIT_SET", "VALIDATION_SET", "TEST_SET"))
    groups = hypothetical_groups(signatures)
    folds = group_folds(labels, groups)
    fit, val, test = official
    pool = np.r_[fit, val]

    def size(idx):
        return dict(zip(CLASSES, np.bincount(labels[idx], minlength=3).tolist()))

    def sets(fold):
        return {key: ids[idx].tolist() for key, idx in zip(("fit", "validation", "test"), fold)}

    crossed = set(groups[pool]) & set(groups[test])
    report = {
        "class_order": CLASSES, "official_sha256": sha(SPLIT_PATH.read_bytes()),
        "data_content_duplicate_sequences": len(hashes) - len(set(hashes)),
        "content_hash_overlap_official": len({hashes[i] for i in pool} & {hashes[i] for i in test}),
        "sample_checks_5_per_class": scans, "joint_order": JOINTS,
        "official_class_counts": {"train": size(pool), "fit": size(fit), "validation": size(val), "test": size(test)},
        "grouping": {"label": "hypothetical groups (sensitivity analysis)", "edges": EDGES.tolist(),
                     "min_confidence": .5, "min_frames": 30, "complete_linkage_rms_log_cutoff": GROUP_CUT,
                     "groups": len(set(groups)), "size_histogram": dict(Counter(Counter(groups).values())),
                     "incomplete_signatures": sum(s is None for s in signatures),
                     "mixed_label_groups": sum(len(set(labels[groups == g])) > 1 for g in set(groups)),
                     "groups_crossing_official_split": len(crossed),
                     "official_test_sequences_in_crossing_groups": int(np.isin(groups[test], list(crossed)).sum()),
                     "memberships": dict(zip(ids.tolist(), groups.tolist())),
                     "fold_class_counts": [[size(idx) for idx in f] for f in folds], "folds": [sets(f) for f in folds]},
        "training": {"epochs": EPOCHS, "seeds": SEEDS, "batch": BATCH,
                     "noise_aware_train": True, "validation_coverages": COVERAGES},
    }
    write_json(out / "frozen_protocol.json", report)
    return rows, labels, official, groups, folds


def fit_predict(torch, rows, clean, split, backbone, seed, out):
    fit, val, test = split
    x, p, y = clean
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(backbone)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    counts = np.bincount(y[fit], minlength=3)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(fit) / (3 * counts), dtype=torch.float32))

    def predict(idx):
        model.eval()
        with torch.no_grad():
            return np.concatenate([
                model(torch.from_numpy(x[batch]), torch.from_numpy(p[batch])).softmax(1).numpy()
                for batch in np.array_split(idx, int(np.ceil(len(idx) / BATCH)))
            ])

    best, trail = None, []
    fitting_rows = [rows[i] for i in fit]
    for epoch in range(EPOCHS):
        ax, ap, ay = _tensorize(fitting_rows, .02, .1, .1, .015, seed=seed * 10000 + epoch * 1000)
        model.train()
        for idx in np.array_split(np.random.permutation(len(fit)), int(np.ceil(len(fit) / BATCH))):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(torch.from_numpy(ax[idx]), torch.from_numpy(ap[idx])), torch.from_numpy(ay[idx]))
            loss.backward()
            optimizer.step()
        vp = predict(val)
        score = round(float(metrics(count_cells(y[val], vp.argmax(1)))[0].mean()), 4)
        trail.append(score)
        if best is None or score > best[0]:
            best = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best[1])
    val_probs = predict(val)
    confidence = np.sort(val_probs.max(1))[::-1]
    thresholds = [float(confidence[max(1, round(c * len(val))) - 1]) for c in COVERAGES]
    write_json(out, {"seed": seed, "val_checkpoints": trail, "selected_epoch": trail.index(max(trail)) + 1,
                     "validation_locked_confidence_cutoffs": thresholds, "validation_count": len(val)})
    return predict(test), thresholds


def archived_nb2(out, rows, labels, official):
    import onnxruntime as ort
    fit, val, test = official
    root = ROOT / "results/2026-12-12/nb2/PoseBalance"
    original = json.loads((root / "splits/gate_a_results.json").read_text(encoding="utf-8"))
    if original["split_sha256"] != sha(SPLIT_PATH.read_bytes()) or tuple(CLASSES) != ("negative", "neutral", "positive"):
        raise ValueError("Archived NB2 protocol is inconsistent")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    model = root / "models/tab1_gait.onnx"
    session = ort.InferenceSession(str(model), sess_options=opt, providers=["CPUExecutionProvider"])
    x, p, _ = _tensorize([rows[i] for i in test])
    logits = np.concatenate([session.run(None, {"skeleton": x[i:i+BATCH], "pav": p[i:i+BATCH]})[0]
                             for i in range(0, len(x), BATCH)])
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    y = labels[test]
    fit_counts = np.bincount(labels[fit], minlength=3)
    majority = np.eye(3)[np.full(len(y), fit_counts.argmax())][None, ...]
    # Random guesses with the fitting prior reweighted by inverse class frequency.
    weights = (fit_counts / fit_counts.sum()) / fit_counts
    weights /= weights.sum()
    guesses = np.eye(3)[[np.random.default_rng(seed).choice(3, len(y), p=weights) for seed in SEEDS]]
    result = summarize(y, prob[None, ...])
    selected = original["candidates"][original["winner"]]
    seed = selected["selected_seed"]
    match = next(r for r in selected["per_seed"] if r["seed"] == seed)
    if not np.isclose(result["macro_f1_mean"], match["macro_f1"], atol=5.1e-5):
        raise ValueError("Archived ONNX score does not match its selected seed")
    write_json(out / "archived_nb2.json", {
        "seed": seed, "artifact_sha256": sha(model.read_bytes()), "selected_seed_report": match,
        "archived_three_seed_summary": selected["macro_f1_summary"],
        "archived_per_seed": selected["per_seed"], "exported_seed": result,
        "fit_majority": summarize(y, majority),
        "inverse_frequency_weighted_prior_random": summarize(y, guesses),
    })


def run(out):
    import torch
    torch.set_num_threads(4)
    rows, labels, official, groups, folds = prepare(out)
    archived_nb2(out, rows, labels, official)
    clean = _tensorize(rows)
    test = official[2]
    y = labels[test]
    experiments, official_preds = {}, {}
    for backbone in ("ST-GCN-lite", "DRF"):
        predictions, thresholds = [], []
        for seed in SEEDS:
            probs, cutoffs = fit_predict(torch, rows, clean, official, backbone, seed,
                                         out / f"official_{backbone}_{seed}.json")
            predictions.append(probs)
            thresholds.append(cutoffs)
            print(f"Completed official {backbone} seed {seed}", flush=True)
        predictions = np.array(predictions)
        official_preds[backbone] = predictions
        experiments[backbone] = summarize(y, predictions)
        np.savez_compressed(out / f"official_{backbone}_predictions.npz", labels=y, probabilities=predictions)
        if backbone == "ST-GCN-lite":
            write_json(out / "validation_locked_risk_coverage.json", risk_report(y, predictions, thresholds))
    write_json(out / "official_diagnostics.json", experiments)
    pooled = np.zeros((len(SEEDS), len(labels), 3), dtype=np.float32)
    for fold_number, fold in enumerate(folds, 1):
        for seed_index, seed in enumerate(SEEDS):
            probs, _ = fit_predict(torch, rows, clean, fold, "ST-GCN-lite", seed,
                                   out / f"group_fold{fold_number}_seed{seed}.json")
            pooled[seed_index, fold[2]] = probs
            print(f"Completed grouped ST-GCN-lite fold {fold_number} seed {seed}", flush=True)
    if not np.allclose(pooled.sum(2), 1, atol=1e-5):
        raise ValueError("Missing out-of-fold predictions")
    np.savez_compressed(out / "grouped_stgcn_predictions.npz", labels=labels, probabilities=pooled)
    grouped = summarize(labels, pooled, groups=groups)
    same_test = summarize(y, pooled[:, test], groups=groups[test])
    # Paired cluster resampling on the same 749 clips. Grouped predictions are out-of-fold.
    weights = bootstrap_weights(y, groups[test]).astype(np.float32)

    def mean_boot(probs):
        matrices = [weights @ np.eye(9, dtype=np.float32)[3 * y + p.argmax(1)] for p in probs]
        return metrics(np.asarray(matrices).reshape(len(SEEDS), -1, 3, 3))[0].mean(axis=(0, 2))

    write_json(out / "hypothetical_group_diagnostics.json", {
        "analysis": "hypothetical groups sensitivity analysis. Training sizes/composition differ.",
        "pooled_grouped": grouped, "grouped_predictions_on_official_test_ids": same_test,
        "delta_pooled_vs_official": grouped["macro_f1_mean"] - experiments["ST-GCN-lite"]["macro_f1_mean"],
        "delta_same_test_vs_official": same_test["macro_f1_mean"] - experiments["ST-GCN-lite"]["macro_f1_mean"],
        "delta_same_test_sampling_ci95": ci(mean_boot(pooled[:, test]) - mean_boot(official_preds["ST-GCN-lite"])),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = (ROOT / "results").resolve()
    output = args.output.resolve()
    if output == results or not output.is_relative_to(results):
        parser.error("Write to a new subdirectory under results/")
    output.mkdir(parents=True)
    started = time.monotonic()
    run(output)
    print(f"Audit completed in {time.monotonic() - started:.1f} seconds")


if __name__ == "__main__":
    main()
