"""Export the preregistered full-cohort FT-1 seed and verify CPU ONNX parity."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tab3_ft1_outer_fit import digest
from scripts.train_tab3_cloud import build_model


def make_probe(seed: int = 99173, count: int = 257) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = np.zeros((count, 21, 24), dtype=np.float32)
    values[:, :, :9] = rng.uniform(0.0, 1.0, (count, 21, 9))
    values[:, :, 9:18] = rng.uniform(0.0, 1.0, (count, 21, 9))
    ids = rng.integers(0, 6, size=count)
    values[:, :, 18:24] = 0.0
    values[np.arange(count)[:, None], np.arange(21)[None, :], 18 + ids[:, None]] = 1.0
    return values


def export(refit_dir: Path, output_dir: Path) -> dict:
    import onnx
    import onnxruntime as ort
    import torch

    lock = json.loads((refit_dir / "deployment_lock.json").read_text(encoding="utf-8"))
    if lock.get("outer_rescore_allowed") is not False:
        raise ValueError("Deployment export must keep outer scoring disabled")
    checkpoint = refit_dir / "seed42.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("seed") != 42 or payload.get("deployment_seed") != 42 or payload.get("outer_rescored") is not False:
        raise ValueError("Only the preregistered deployment seed 42 is exportable")

    output_dir.mkdir(parents=True, exist_ok=False)
    model = build_model("residual_mlp").cpu().eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    probe = make_probe()
    tensor = torch.from_numpy(probe)
    with torch.inference_mode():
        model.eval()
        expected = model(tensor).cpu().numpy()

    model.eval()
    settings = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    model_path = output_dir / "tab3_ft1_residual.onnx"
    torch.onnx.export(
        model, tensor[:1], str(model_path), input_names=["input"], output_names=["residual_deg"],
        opset_version=17, dynamic_axes={"input": {0: "batch"}, "residual_deg": {0: "batch"}}, **settings,
    )
    model.eval()
    onnx.checker.check_model(str(model_path), full_check=True)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    actual = session.run(["residual_deg"], {"input": probe})[0]
    max_abs = float(np.max(np.abs(expected - actual)))
    if not np.isfinite(actual).all() or max_abs > 1e-4:
        raise ValueError(f"CPU ONNX parity failed: max_abs={max_abs}")
    np.savez_compressed(output_dir / "parity_probe.npz", input=probe, expected=expected)
    report = {
        "status": "PASS",
        "candidate": lock["candidate"],
        "deployment_seed": 42,
        "source_checkpoint_sha256": digest(checkpoint),
        "onnx_sha256": digest(model_path),
        "input_shape": ["B", 21, 24],
        "output_shape": ["B", 9],
        "probe_samples": int(len(probe)),
        "opset": 17,
        "provider": "CPUExecutionProvider",
        "parity_max_abs_deg": max_abs,
        "parity_limit_deg": 1e-4,
        "outer_rescored": False,
    }
    (output_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.refit_dir, args.out)
