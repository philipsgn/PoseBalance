"""Isolated laptop-only export after a complete, recomputed Phase 7e gate."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import export_tab3_phase7d_candidate as export7d  # noqa: E402
from scripts import train_tab3_phase7d_inner as d  # noqa: E402
from scripts import train_tab3_phase7e_inner as train7e  # noqa: E402
from scripts.tab3_aspect_ratio_inner import pose_cache_read  # noqa: E402

BASE = ROOT / "results/phase7e/candidates"


def destination(job: str) -> Path:
    """Return validated, non-existent isolated candidate export directory."""
    _, ids = d.reference()
    d.require(job in {s[0] for s in d.fit_jobs(ids)}, "Unknown candidate")
    path = BASE / job
    d.require(path.resolve() == path and not path.exists(), "Unsafe or existing destination")
    return path


def export(run: Path, job: str) -> Path:
    """Verify Phase 7e PASS gate, export ONNX, check parity, and benchmark 1-thread p95."""
    import torch
    from scripts.audit_tab3_ft1_cross_cadence import DEFAULT_GEOM, _make_1thread_session

    torch.set_num_threads(1)
    out = destination(job)
    ref, ids = d.reference()
    ledger = d.controls(d.CONTROLS, ref, ids)
    result = train7e.collect(run, ids, ledger)
    d.require(result["status"] == "PASS" and d.read(run / "gate.json") == result, "Gate HOLD")

    spec = next(s for s in d.fit_jobs(ids) if s[0] == job)
    ckpt_control = d.CONTROLS / "checkpoints" / (job + ".pt")
    control = d.strict_model(ckpt_control, spec)
    candidate = train7e.Ex5GatedResidualCalibrator(d.strict_model(ckpt_control, spec))
    state = torch.load(run / job / "candidate.pt", map_location="cpu", weights_only=True)
    d.require(state["meta"] == train7e.metadata(spec, ledger), "Candidate metadata drift")
    candidate.load_state_dict(state["state_dict"], strict=True)
    d.require(
        all(torch.equal(a, b) for a, b in zip(control.parameters(), candidate.base.parameters())),
        "Frozen control drift",
    )

    models = {"control": control, "candidate": candidate}
    geom = _make_1thread_session(DEFAULT_GEOM)
    out.mkdir(parents=True, exist_ok=False)
    sessions = {k: export7d.convert(m, out / f"{k}.onnx") for k, m in models.items()}

    probe = np.random.default_rng(42).random((32, 21, 24), dtype=np.float32)
    errors = {k: export7d.parity(models[k], sessions[k], probe)[1] for k in d.ARMS}
    predictions = d.read(run / job / "predictions.json")["predictions"]
    with TemporaryDirectory(dir=out) as tmp:
        _, bundle, _ = d.load_inputs(
            argparse.Namespace(controls=d.CONTROLS, data=d.cloud.DATA, cache=d.CACHE),
            Path(tmp),
        )
    _, held = d.partition(bundle, spec)
    for rec in held:
        for tick in d.CADENCES:
            for arm in d.ARMS:
                def predict(x, _arm=arm):
                    y, err = export7d.parity(models[_arm], sessions[_arm], x)
                    errors[_arm] = max(errors[_arm], err)
                    return y

                scored, _, _ = d.evaluate(rec, tick, predict)
                expected = predictions[rec["video_id"] + "_" + tick][arm]
                d.require(
                    scored["labels"] == expected["labels"] and scored["counts"] == expected["counts"],
                    "FT-1 label or count drift",
                )

    rec = next(
        (r for r in held if r["reps"][0]["exercise_id"] == 5 and r["valid"].sum() >= 300),
        None,
    ) or next(r for r in held if r["reps"][0]["exercise_id"] in (4, 5) and r["valid"].sum() >= 300)
    key = (rec["video_id"], rec["camera"])
    with ZipFile(d.CACHE) as cache, pose_cache_read(cache, key) as entry:
        pose = entry["coco17"][np.flatnonzero(rec["valid"])[:300]]
    dims = ref["dimensions"]["/".join(key)]["width_height"]
    times = export7d.benchmark(sessions, geom, pose, dims, rec["reps"][0]["exercise_id"])
    ok = all(t["candidate"]["p95"] <= t["control"]["p95"] for t in times)
    audit = dict(
        job=job,
        status="PASS" if ok else "HOLD",
        safety=d.safety(),
        reference=d.PIN,
        manifest=result["manifests"][job],
        gate_sha256=d.digest(run / "gate.json"),
        sha256={k: d.digest(out / f"{k}.onnx") for k in sessions},
        parity=errors,
        replay_view=list(key),
        latency_ms=times,
        labels_checked=len(held) * 3,
        deploy=False,
    )
    d.save(out / "audit.json", audit)
    d.require(ok, "Laptop p95 regression. No promotion.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--job", required=True)
    options = parser.parse_args()
    out = export(options.run, options.job)
    print(f"Exported verified Phase 7e candidate artifacts to {out}")


if __name__ == "__main__":
    main()
