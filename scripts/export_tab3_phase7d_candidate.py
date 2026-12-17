"""Isolated laptop-only export after a complete, recomputed Phase 7d gate."""
import argparse
import inspect
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_tab3_phase7d_inner as train
from scripts.tab3_aspect_ratio_inner import pose_cache_read

BASE = train.ROOT / "results/phase7d/candidates"


def destination(job):
    _, ids = train.reference()
    train.require(job in {s[0] for s in train.fit_jobs(ids)}, "Unknown candidate")
    path = BASE/job
    train.require(path.resolve() == path and not path.exists(), "Unsafe or existing destination")
    return path


def convert(model, path):
    import torch
    import onnx
    from scripts.audit_tab3_ft1_cross_cadence import _make_1thread_session
    model.cpu().float().eval()
    opts = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    try:
        torch.onnx.export(model, torch.zeros(1, 21, 24), str(path), opset_version=17,
                          input_names=["input"], output_names=["residual_deg"],
                          dynamic_axes={"input": {0: "batch"}, "residual_deg": {0: "batch"}}, **opts)
    finally:
        model.eval()
    onnx.checker.check_model(str(path), full_check=True)
    session = _make_1thread_session(path)
    train.require(session.get_inputs()[0].shape == ["batch", 21, 24] and
                  session.get_outputs()[0].shape == ["batch", 9], "Wrong ONNX contract")
    return session


def parity(model, session, x):
    expected = train.cloud._predict_residual(model, x)
    actual = session.run(["residual_deg"], {"input": x})[0]
    error = float(np.max(np.abs(actual-expected)))
    train.require(error <= 1e-4, f"Parity: {error}")
    return actual, error


def benchmark(sessions, geom, pose, dims, ex):
    train.require(len(pose) == 300, "Insufficient replay")
    timings = []
    for trial in range(3):
        pair = {}
        for arm in train.ARMS[::(-1 if trial % 2 else 1)]:
            adapter = train.Ft1WebCoachAdapter(geom, sessions[arm], ex, dims)
            for frame in pose[:20]:
                adapter.update(frame)
            adapter.reset()
            ms = []
            for frame in pose:
                start = time.perf_counter()
                adapter.update(frame)
                ms.append((time.perf_counter()-start)*1000)
            pair[arm] = dict(median=float(np.median(ms)), mean=float(np.mean(ms)),
                             p95=float(np.percentile(ms, 95)))
        timings.append(pair)
    return timings


def export(run, job):
    import torch
    from scripts.audit_tab3_ft1_cross_cadence import DEFAULT_GEOM, _make_1thread_session
    torch.set_num_threads(1)
    out = destination(job)
    ref, ids = train.reference()
    ledger = train.controls(train.CONTROLS, ref, ids)
    result = train.collect(run, ids, ledger)
    train.require(result["status"] == "PASS" and train.read(run/"gate.json") == result, "Gate HOLD")
    spec = next(s for s in train.fit_jobs(ids) if s[0] == job)
    paths = [train.CONTROLS/"checkpoints"/(job+".pt"), run/job/"candidate.pt"]
    models = {k: train.strict_model(p, spec) for k, p in zip(train.ARMS, paths)}
    geom = _make_1thread_session(DEFAULT_GEOM)
    out.mkdir(parents=True, exist_ok=False)
    sessions = {k: convert(m, out/(k+".onnx")) for k, m in models.items()}
    probe = np.random.default_rng(42).random((32, 21, 24), dtype=np.float32)
    errors = {k: parity(models[k], sessions[k], probe)[1] for k in train.ARMS}
    predictions = train.read(run/job/"predictions.json")["predictions"]
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=out) as tmp:
        _, bundle, _ = train.load_inputs(argparse.Namespace(controls=train.CONTROLS, data=train.cloud.DATA,
                                          cache=train.CACHE), Path(tmp))
    _, held = train.partition(bundle, spec)
    for rec in held:
        for tick in train.CADENCES:
            for arm in train.ARMS:
                def predict(x):
                    y, err = parity(models[arm], sessions[arm], x)
                    errors[arm] = max(errors[arm], err)
                    return y
                scored, _, _ = train.evaluate(rec, tick, predict)
                expected = predictions[rec["video_id"]+"_"+tick][arm]
                train.require(scored["labels"] == expected["labels"] and scored["counts"] == expected["counts"],
                              "FT-1 label or count drift")
    rec = next(r for r in held if r["reps"][0]["exercise_id"] in (4, 5) and r["valid"].sum() >= 300)
    key = rec["video_id"], rec["camera"]
    with ZipFile(train.CACHE) as cache, pose_cache_read(cache, key) as entry:
        pose = entry["coco17"][np.flatnonzero(rec["valid"])[:300]]
    dims = ref["dimensions"]["/".join(key)]["width_height"]
    times = benchmark(sessions, geom, pose, dims, rec["reps"][0]["exercise_id"])
    ok = all(t["candidate"]["p95"] <= t["control"]["p95"] for t in times)
    audit = dict(job=job, status="PASS" if ok else "HOLD", safety=train.safety(), reference=train.PIN,
                 manifest=result["manifests"][job], gate_sha256=train.digest(run/"gate.json"),
                 sha256={k: train.digest(out/(k+".onnx")) for k in sessions}, parity=errors,
                 replay_view=key, latency_ms=times, labels_checked=len(held)*3, deploy=False)
    train.save(out/"audit.json", audit)
    train.require(ok, "Laptop p95 regression. No promotion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--job", required=True)
    options = parser.parse_args()
    export(options.run, options.job)
