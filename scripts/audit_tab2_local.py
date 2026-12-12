"""Inspect archived Gate C artifacts and profile an export on the AASCE train pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter_ns
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest(stream):
    sha = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        sha.update(chunk)
    return sha.hexdigest()


def audit(folder):
    files, packages, issues = {}, {}, []
    reports, models = [], set()
    if not folder.is_dir():
        return {"state": "MISSING", "issues": ["Archive directory missing"]}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".zip", ".json", ".onnx", ".pt", ".pth", ".ckpt", ".log"}:
            continue
        relative = path.relative_to(folder).as_posix()
        with path.open("rb") as stream:
            files[relative] = digest(stream)
        if path.name == "tab2_xray_68lm.onnx":
            models.add(files[relative])
        if path.name == "gate_c_results.json":
            reports.append((relative, path.read_bytes()))
        if path.suffix == ".zip":
            try:
                with ZipFile(path) as package:
                    records = {}
                    for member in package.infolist():
                        name = PurePosixPath(member.filename.replace("\\", "/"))
                        if name.is_absolute() or ".." in name.parts or ":" in str(name) or str(name) in records:
                            raise ValueError("Unsafe or duplicate ZIP member")
                        if member.is_dir():
                            continue
                        with package.open(member) as stream:
                            checksum = digest(stream)
                        records[str(name)] = checksum
                        if name.name == "tab2_xray_68lm.onnx":
                            models.add(checksum)
                        if name.name == "gate_c_results.json":
                            reports.append((f"{relative}:{name}", package.read(member)))
                    packages[relative] = records
            except (BadZipFile, ValueError, OSError, RuntimeError, EOFError) as exc:
                issues.append(f"{relative}: {exc}")
    for archive, entries in packages.items():
        for member, sha in entries.items():
            for direct in (member, "PoseBalance/" + member):
                if direct in files and files[direct] != sha:
                    issues.append(f"{archive}:{member} differs from {direct}")
    valid = []
    for source, data in reports:
        try:
            report = json.loads(data)
            if not isinstance(report, dict) or not isinstance(report.get("candidates"), dict):
                raise ValueError("Expected a Gate C candidate map")
            valid.append(report)
        except (ValueError, UnicodeError) as exc:
            issues.append(f"{source}: {exc}")
    if valid and any(report != valid[0] for report in valid[1:]):
        issues.append("Gate C JSON copies differ")
    if len(models) > 1:
        issues.append("Final ONNX copies differ")
    report = valid[0] if valid else {}
    declared = report.get("status", "INCOMPLETE" if valid else "MISSING")
    if declared in {"PASS", "PARTIAL_EXPORTED"}:
        export = report.get("export")
        parity = export.get("parity_max_abs") if isinstance(export, dict) else None
        if not models or not isinstance(parity, (int, float)) or not 0 <= parity <= 1e-4:
            issues.append("Export status requires final ONNX and finite parity <=1e-4")
    if declared == "PASS" and (report.get("architecture_protocol_complete") is not True or not report.get("gate_c_winner")):
        issues.append("PASS requires comparator completeness and a winner")
    candidates = {}
    for name, candidate in report.get("candidates", {}).items():
        if not isinstance(candidate, dict):
            issues.append(f"{name}: expected a candidate object")
            continue
        rows = candidate.get("fold_runs", [])
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) or type(row.get("fold")) is not int or type(row.get("seed")) is not int
            for row in rows
        ):
            issues.append(f"{name}: malformed fold runs")
            rows = []
        candidates[name] = {
            "architecture": candidate.get("architecture"),
            "status": candidate.get("status"),
            "error": candidate.get("error"),
            "fold_runs": len(rows),
            "folds": sorted({row["fold"] for row in rows}),
            "seeds": sorted({row["seed"] for row in rows}),
            "cv_cobb_mae_mean": candidate.get("cv_cobb_mae_mean"),
            "holdout": candidate.get("holdout"),
            "ablation2": candidate.get("ablation2"),
        }
    return {
        "state": "INVALID" if issues else declared,
        "issues": issues,
        "architecture_protocol_complete": report.get("architecture_protocol_complete"),
        "architecture_notice": report.get("architecture_notice"),
        "selected_candidate": report.get("selected_candidate"),
        "gate_c_winner": report.get("gate_c_winner"),
        "export": report.get("export"),
        "final_onnx_sha256": sorted(models),
        "candidates": candidates,
        "files_sha256": files,
        "zip_members_sha256": packages,
    }


def benchmark(model, dataset):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from src.tab2_xray.landmark_inference import (
        XRayLandmarkOnnx, QualityGate, apply_clahe_xray, compute_cobb_output,
        evaluate_film_scope, FilmScopeStatus, preprocess_xray_tensor, redact_border_pii,
    )

    excluded = set(json.loads((ROOT / "splits/aasce_group_splits.json").read_text())["holdout_filenames"])
    development = [path for path in sorted((dataset / "train").glob("*.jpg")) if path.name not in excluded]
    if len(development) != 384:
        raise ValueError(f"Expected 384 development images, got {len(development)}")
    paths = [development[index] for index in np.linspace(0, len(development) - 1, 12, dtype=int)]
    images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
    if any(image is None for image in images):
        raise ValueError("Could not read a selected development image")

    cv2.setNumThreads(4)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    runner = XRayLandmarkOnnx(model, session=session)
    gate = QualityGate()
    input_name = session.get_inputs()[0].name

    def profile(image):
        start = perf_counter_ns()
        work, _ = redact_border_pii(image)
        redaction = perf_counter_ns()
        quality = gate.evaluate(work, domain="xray_scan")
        quality_end = perf_counter_ns()
        tensor = preprocess_xray_tensor(apply_clahe_xray(work), runner.input_size)
        prep = perf_counter_ns()
        outputs = session.run(None, {input_name: tensor})
        inference = perf_counter_ns()
        xy, confidence = runner.decode_outputs(outputs)
        h, w = work.shape
        xy = np.clip(xy, 0, 1) * np.array([w, h], dtype=np.float32)
        decode = perf_counter_ns()
        if xy.shape != (68, 2) or confidence.shape != (68,) or not (np.isfinite(xy).all() and np.isfinite(confidence).all()):
            raise ValueError("Nonfinite or malformed landmark output")
        scope = evaluate_film_scope(xy, confidence)["film_scope_status"]
        if scope != FilmScopeStatus.CHEST_INCOMPLETE:
            compute_cobb_output(xy, w, h, scope)
        end = perf_counter_ns()
        times = np.diff([start, redaction, quality_end, prep, inference, decode, end]) / 1e6
        return [*times, (end - start) / 1e6], bool(quality.to_dict()["accepted"]), str(scope)

    for image in images[:3]:
        profile(image)
    rows, accepted, scopes = zip(*(profile(image) for image in images * 2))
    names = ("pii", "quality", "clahe_resize", "onnx", "decode", "scope_cobb", "total")
    with model.open("rb") as stream:
        sha = digest(stream)
    return {
        "scope": "In-memory diagnostic forces inference on every image; scope/Cobb follows film gate. Disk and web excluded.",
        "model_sha256": sha,
        "logical_cpus": os.cpu_count(),
        "ort_version": ort.__version__,
        "ort_threads": 4,
        "images": len(images),
        "warmups": 3,
        "runs": len(rows),
        "quality_accepted": sum(accepted),
        "film_scopes": {scope: scopes.count(scope) for scope in sorted(set(scopes))},
        "ms_per_image": {
            name: {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
            for name, values in zip(names, np.asarray(rows).T)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/AASCE")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.archive is None and args.model is None:
        parser.error("Specify --archive and/or --model")
    report = {}
    if args.archive is not None:
        report["artifacts"] = audit(args.archive)
    if args.model is not None:
        report["benchmark"] = benchmark(args.model, args.dataset)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    print(result)
    return 1 if report.get("artifacts", {}).get("state") in {"INVALID", "MISSING"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
