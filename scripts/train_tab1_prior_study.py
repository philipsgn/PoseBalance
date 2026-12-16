"""Frozen ST-GCN-lite class-balance × augmentation experiment on the sequence split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_tab1_research import COVERAGES, SEEDS, bootstrap_weights, ci, count_cells, metrics, risk_report, summarize
from scripts.train_tab1_cloud import (
    CLASSES, PKL_ROOT, SPLIT_PATH, _predict_metrics, _tensorize, build_model,
    export_onnx, index_scoliosis1k_pkls, majority_reference_baselines, quality_failure_reasons, release_cuda,
    verify_sequence_manifest,
)

BACKBONE = "ST-GCN-lite"
EPOCHS = 30
BATCH_SIZE = 32
ARMS = ((True, False), (False, False), (True, True), (False, True))
PREVALENCES = (.01, .03, .05)


def load_rows(ids, lookup):
    rows = []
    for sid in ids:
        path, label = lookup[sid]
        with path.open("rb") as handle:
            sequence = np.asarray(pickle.load(handle), dtype=np.float32)
        if sequence.shape != (300, 17, 3) or not np.isfinite(sequence).all():
            raise ValueError(f"Unexpected pose tensor for sequence {sid}")
        rows.append((sequence, CLASSES.index(label)))
    return rows


def prepare(root):
    partition = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_ids, test_ids = partition["TRAIN_SET"], partition["TEST_SET"]
    ids = train_ids + test_ids
    lookup = index_scoliosis1k_pkls(root)
    if len(set(ids)) != len(ids) or set(ids) != set(lookup):
        raise ValueError("PKL index does not match the disjoint official partition")
    train = load_rows(train_ids, lookup)
    fit, validation = verify_sequence_manifest(np.array([y for _, y in train]), train_ids, test_ids)
    if (len(fit), len(validation), len(test_ids)) != (595, 149, 749):
        raise ValueError("Unexpected frozen split sizes")
    return [train[i] for i in fit], [train[i] for i in validation], test_ids, lookup


def balancing(labels, balanced):
    counts = np.bincount(labels, minlength=len(CLASSES))
    if np.any(counts == 0):
        raise ValueError("All classes must exist in fit")
    weights = len(labels) / (len(CLASSES) * counts)
    return (None, weights[labels] / len(labels)) if balanced else (weights, None)


def train_seed(torch, fit, validation, noise, balanced, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_model(BACKBONE).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    clean = _tensorize(fit) if not noise else None
    labels = np.array([label for _, label in fit])
    weights, probabilities = balancing(labels, balanced)
    class_weights = None if weights is None else torch.tensor(weights, dtype=torch.float32, device="cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    records = []
    best_val, checkpoint = -1.0, None
    for epoch in range(EPOCHS):
        x, pav, y = (clean if clean is not None else
                     _tensorize(fit, .02, .10, .10, .015, seed=seed * 10000 + epoch * 1000))
        order = (np.random.permutation(len(y)) if probabilities is None else
                 np.random.choice(len(y), size=len(y), replace=True, p=probabilities))
        model.train()
        for idx in np.array_split(order, int(np.ceil(len(order) / BATCH_SIZE))):
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(x[idx]).to("cuda"), torch.from_numpy(pav[idx]).to("cuda"))
            loss = loss_fn(logits, torch.from_numpy(y[idx]).to("cuda"))
            loss.backward()
            optimizer.step()
        metrics, _ = _predict_metrics(model, *validation, "cuda")
        score = metrics["macro_f1"]
        records.append({"macro_f1": score, "class_draws": np.bincount(y[order], minlength=3).tolist()})
        if score > best_val:
            best_val, best_epoch = score, epoch + 1
            checkpoint = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    _, probs = _predict_metrics(model, *validation, "cuda")
    confidence = np.sort(probs.max(axis=1))[::-1]
    cutoffs = [float(confidence[max(1, round(c * len(confidence))) - 1]) for c in COVERAGES]
    del model, optimizer, loss, logits
    release_cuda()
    return checkpoint, {"seed": seed, "best_epoch": best_epoch, "macro_f1": best_val, "epochs": records,
                        "validation_cutoffs": cutoffs}


def class_rates(confusion):
    """Rows are truth, columns prediction. Last axis indexes the focal class."""
    diag = np.diagonal(confusion, axis1=-2, axis2=-1)
    actual = confusion.sum(axis=-1)
    sensitivity = diag / actual
    specificity = 1 - (confusion.sum(axis=-2) - diag) / (actual.sum(axis=-1, keepdims=True) - actual)
    # Each nonfocal true class contributes half of the nonfocal population.
    balanced_fpr = ((confusion / actual[..., None]).sum(axis=-2) - sensitivity) / 2
    prevalence = np.asarray(PREVALENCES)[:, None]
    true_positive = prevalence * sensitivity[..., None, :]
    denominator = true_positive + (1 - prevalence) * balanced_fpr[..., None, :]
    ppv = np.divide(true_positive, denominator, out=np.full_like(true_positive, np.nan), where=denominator > 0)
    return sensitivity, specificity, ppv


def clinical_scenarios(labels, probs):
    if set(labels) != set(range(len(CLASSES))):
        raise ValueError("All three classes are required for scenario estimates")
    predictions = probs.argmax(axis=-1)
    encoded = np.eye(9, dtype=np.float32)[3 * labels + predictions]
    matrices = encoded.sum(axis=1).reshape(-1, 3, 3)
    boot = (bootstrap_weights(labels).astype(np.float32) @ encoded).reshape(len(probs), -1, 3, 3)
    sizes = ((len(CLASSES),), (len(CLASSES),), (len(PREVALENCES), len(CLASSES)))
    output = {}
    for name, values, draws, size in zip(("sensitivity", "specificity", "scenario_ppv"), class_rates(matrices),
                                         class_rates(boot), sizes):
        rows = []
        for idx in np.ndindex(size):
            points = values[(slice(None), *idx)]
            sampling = draws[(slice(None), slice(None), *idx)].mean(axis=0)
            valid = sampling[np.isfinite(sampling)]
            row = {"class": CLASSES[idx[-1]], "seed_values": [float(x) if np.isfinite(x) else None for x in points],
                   "mean": float(points.mean()) if np.isfinite(points).all() else None,
                   "seed_sd": float(points.std(ddof=1)) if len(points) > 1 and np.isfinite(points).all() else None,
                   "sequence_ci95": ci(valid) if np.isfinite(points).all() and valid.size else None,
                   "valid_bootstrap_draws": int(valid.size)}
            if name == "scenario_ppv":
                row["assumed_prevalence"] = PREVALENCES[idx[0]]
            rows.append(row)
        output[name] = rows
    return output


def resume_spec(torch, fitting, validation, test_ids):
    dataset = hashlib.sha256()
    for rows in (fitting, validation):
        for sequence, label in rows:
            dataset.update(sequence.tobytes())
            dataset.update(bytes([label]))
    sources = (Path(__file__), Path(__file__).with_name("train_tab1_cloud.py"),
               Path(__file__).with_name("audit_tab1_research.py"), ROOT / "src/tab1_gait/gait_preprocessor.py")
    return {"model": BACKBONE, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "seeds": list(SEEDS),
            "arms": [list(x) for x in ARMS], "torch_version": str(torch.__version__),
            "split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "fit_validation_tensor_sha256": dataset.hexdigest(),
            "test_id_sha256": hashlib.sha256(json.dumps(test_ids).encode()).hexdigest()}


def freeze_json(path, payload):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Refusing to resume with a mismatched {path.name}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run(root, out):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Use the private Kaggle/Colab T4 environment for the 30-epoch study")
    out.mkdir(parents=True, exist_ok=True)
    fitting, validation, test_ids, lookup = prepare(root)
    spec = resume_spec(torch, fitting, validation, test_ids)
    spec_path = out / "study_manifest.json"
    if not spec_path.exists() and any(path.name != "study_manifest.tmp" for path in out.iterdir()):
        raise ValueError("Resume output has no study manifest")
    freeze_json(spec_path, spec)
    study_id = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    if (out / "selected_test_report.json").exists():
        if not (out / "validation_lock.json").is_file() or not (out / "selected_test_predictions.npz").is_file():
            raise ValueError("Completed report is missing its locked evidence")
        print("Study already complete with the same manifest", flush=True)
        return
    validation = _tensorize(validation)
    manifest, weights = [], []
    checkpoint_dir = out / "arm_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    for arm_index, (noise, balanced) in enumerate(ARMS):
        arm = {"noise_aware": noise, "balanced_sampling": balanced, "validation": []}
        checkpoints = []
        for seed in SEEDS:
            path = checkpoint_dir / f"arm_{arm_index}_seed_{seed}.pt"
            if path.is_file():
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if payload["study_id"] != study_id or payload["arm"] != arm_index or payload["validation"]["seed"] != seed:
                    raise ValueError(f"Mismatched checkpoint {path.name}")
                checkpoint, val = payload["state_dict"], payload["validation"]
                print(f"Reused arm={arm_index} seed={seed}", flush=True)
            else:
                checkpoint, val = train_seed(torch, fitting, validation, noise, balanced, seed)
                temp = path.with_suffix(".tmp")
                torch.save({"study_id": study_id, "arm": arm_index, "state_dict": checkpoint, "validation": val}, temp)
                temp.replace(path)
            checkpoints.append(checkpoint)
            arm["validation"].append(val)
            print(f"noise={noise} balanced={balanced} seed={seed} validation={val['macro_f1']:.4f}", flush=True)
        arm["validation_macro_f1_mean"] = float(np.mean([v["macro_f1"] for v in arm["validation"]]))
        manifest.append(arm)
        weights.append(checkpoints)

    winner = max(range(len(ARMS)), key=lambda i: manifest[i]["validation_macro_f1_mean"])
    for seed, checkpoint in zip(SEEDS, weights[winner]):
        path = out / f"stgcn_seed_{seed}.pt"
        temp = path.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(path)
    freeze_json(out / "validation_lock.json", {"model": BACKBONE, "epochs": EPOCHS, "seeds": list(SEEDS),
                                               "selected_index": winner, "arms": manifest})
    # The sequence test is a reused benchmark. Only the locked arm reaches it.
    test = _tensorize(load_rows(test_ids, lookup))
    test_hash = hashlib.sha256()
    for tensor in test:
        test_hash.update(np.asarray(tensor).tobytes())
    freeze_json(out / "test_tensor_lock.json", {"sha256": test_hash.hexdigest(), "study_id": study_id})
    predictions = []
    for seed, checkpoint in zip(SEEDS, weights[winner]):
        path = out / f"test_seed_{seed}.npy"
        if path.exists():
            probs = np.load(path, allow_pickle=False)
        else:
            model = build_model(BACKBONE).to("cuda")
            model.load_state_dict(checkpoint)
            _, probs = _predict_metrics(model, *test, "cuda")
            del model
            release_cuda()
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.save(stream, probs, allow_pickle=False)
            temp.replace(path)
        if probs.shape != (len(test_ids), len(CLASSES)) or not np.isfinite(probs).all():
            raise ValueError(f"Invalid predictions for seed {seed}")
        predictions.append(probs)
    labels = test[-1]
    probs = np.asarray(predictions)
    cutoffs = [v["validation_cutoffs"] for v in manifest[winner]["validation"]]
    np.savez_compressed(out / "selected_test_predictions.npz", sequence_ids=test_ids, labels=labels, probabilities=probs)
    full = summarize(labels, probs)
    baselines = majority_reference_baselines([y for _, y in fitting], labels)
    per_seed = []
    for seed, pred in zip(SEEDS, probs.argmax(axis=-1)):
        _, recall = metrics(count_cells(labels, pred))
        per_seed.append({"seed": seed, **{f"recall_{name}": float(x) for name, x in zip(CLASSES, recall)}})
    vetoes = quality_failure_reasons({"per_seed": per_seed, "macro_f1_summary": {"mean": full["macro_f1_mean"]}, **baselines})
    export = None
    if not vetoes:
        selected = max(range(len(SEEDS)), key=lambda i: manifest[winner]["validation"][i]["macro_f1"])
        selected_seed = SEEDS[selected]
        model = build_model(BACKBONE)
        model.load_state_dict(weights[winner][selected])
        parity, cloud_cpu_ms = export_onnx(model, out / "prior_study_candidate.onnx")
        export = {"seed": selected_seed, "max_abs_diff": parity, "cloud_cpu_ms_per_clip": cloud_cpu_ms,
                  "office_laptop_acceptance": "UNVERIFIED"}
    freeze_json(out / "selected_test_report.json", {
        "scope": "Reused official sequence test; participant mapping cannot be verified",
        "ppv_assumption": "Each focal-class prevalence is a separate scenario; remaining prevalence is split equally.",
        "full_coverage": full, "class_rates": clinical_scenarios(labels, probs),
        "risk_coverage": risk_report(labels, probs, cutoffs),
        "quality_vetoes": vetoes, "per_seed": per_seed, "candidate_export": export,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PKL_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        fit, val, test_ids, _ = prepare(args.data_root)
        print(f"Verified {len(fit)}/{len(val)}/{len(test_ids)}. Test PKLs were not opened.")
    elif args.output is None:
        parser.error("--output is required for a study run")
    else:
        run(args.data_root, args.output)


if __name__ == "__main__":
    main()
