"""Exploratory timing only. Never score a refitted model on its training images."""

import ctypes
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core_vision.ort_runtime import (
    DEFAULT_TAB2_INTRA_OP_THREADS,
    build_ort_session_options,
)
from src.tab2_xray.cobb_solver import compute_cobb_output
from src.tab2_xray.landmark_inference import (
    XRayLandmarkOnnx,
    evaluate_film_scope,
    unflip_xray_landmarks,
)
from src.tab2_xray.runtime import analyze_upload

out = Path("results/branch5c")


def ac():
    s = ctypes.create_string_buffer(12)
    if not ctypes.windll.kernel32.GetSystemPowerStatus(s) or s.raw[0] != 1:
        raise RuntimeError("AC not verified")
    return s.raw[0]


def verify(xy, w, h, indices):
    # Independent corner oracle: partner of corner i is i xor 1, including its y.
    reflected = xy[np.arange(68) ^ 1].copy()
    reflected[:, 0] = w - reflected[:, 0]
    restored = unflip_xray_landmarks(reflected, w)
    np.testing.assert_allclose(restored, xy, atol=0.001, rtol=0)

    def solve(points):
        return compute_cobb_output(points, w, h, vertebra_indices=indices)

    a, b, c = map(solve, [xy, reflected, restored])
    assert a["convexity_direction"] == c["convexity_direction"]
    if abs(a["csvl_apex_offset_norm"]) > 1e-6:
        assert a["convexity_direction"] != b["convexity_direction"]
    for v in [b, c]:
        assert (
            abs(
                a["cobb_angles_deg"]["main_thoracic"]
                - v["cobb_angles_deg"]["main_thoracic"]
            )
            < 0.005
        )
    return a["convexity_direction"]


class Pair:
    def __init__(self, runner):
        self.runner = runner
        self.calls = 0

    def predict(self, work):
        t = time.perf_counter()
        p, c = self.runner.predict(work)
        self.calls += 1
        q, d = self.runner.predict(cv2.flip(work, 1))
        self.calls += 1
        self.xy = (p + unflip_xray_landmarks(q, work.shape[1])) * 0.5
        self.conf = (c + d.reshape(17, 4)[:, [1, 0, 3, 2]].reshape(68)) * 0.5
        self.ms = (time.perf_counter() - t) * 1000
        return self.xy, self.conf


def main():
    out.mkdir(parents=True, exist_ok=True)
    assert ac() == 1

    model = Path("models/tab2_xray_68lm.onnx")
    split = Path("splits/aasce_group_splits.json")
    folds = json.loads(split.read_text())["cv_folds_on_train_pool"]
    assert (
        len(folds) == 5 and len({n for f in folds for n in f["val_filenames"]}) == 384
    )
    session = ort.InferenceSession(
        str(model),
        sess_options=build_ort_session_options(
            ort, intra_op_threads=DEFAULT_TAB2_INTRA_OP_THREADS
        ),
        providers=["CPUExecutionProvider"],
    )
    runner = XRayLandmarkOnnx(model, session=session)
    assert session.get_providers() == ["CPUExecutionProvider"]
    data = dict(
        scope="EXPLORATORY CV only, latency not accuracy; existing refit, not OOF. Local file through Cobb, sequential original + flip. No HTTP or browser.",
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        ort=ort.__version__,
        threads=session.get_session_options().intra_op_num_threads,
        logical_cpus=os.cpu_count(),
        providers=session.get_providers(),
        power="GetSystemPowerStatus ACLineStatus before/after every case",
        warmup=5,
        rows=[],
    )
    print({k: v for k, v in data.items() if k != "rows"}, flush=True)
    for i in range(45):
        f = i % 5
        name = folds[f]["val_filenames"][i // 5]
        path = Path("dataset/AASCE/train") / name
        pair = Pair(runner)
        before = ac()
        t = time.perf_counter()
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        result, _ = analyze_upload(
            image, model=pair, apply_clahe=True, apply_pii_redaction=True
        )
        ms = (time.perf_counter() - t) * 1000
        row = dict(
            index=i,
            fold=f,
            ac=[before, ac()],
            file_to_result_ms=ms,
            warmup=i < 5,
            cobb=False,
        )
        row.update(
            filename=name,
            onnx_calls=pair.calls,
            film_scope_status=result["film_scope_status"],
            quality_reasons=result["quality_gate"]["rejection_reasons"],
            warnings=result["warnings"],
            detected_vertebrae=result["detected_vertebrae_count"],
        )
        angle = result["cobb_angles_deg"]["cobb_max"]
        if (
            angle is not None
            and np.isfinite(angle)
            and result.get("convexity_direction")
        ):
            h, w = image.shape
            ids = evaluate_film_scope(pair.xy, pair.conf)["valid_vertebra_indices"]
            direction = verify(pair.xy, w, h, ids)
            assert direction == result["convexity_direction"]
            row.update(
                cobb=True, paired_predict_ms=pair.ms, reflection_and_direction_ok=True
            )
        else:
            row.update(
                reason=result.get("warning_code") or row["film_scope_status"],
                stage="quality" if not pair.calls else "scope",
            )
        data["rows"].append(row)
        print(row, flush=True)
    valid = [x for x in data["rows"][5:] if x["cobb"]]
    assert len(valid) >= 30
    a = np.array([x["file_to_result_ms"] for x in valid])
    p95 = float(np.percentile(a, 95))
    data["summary"] = dict(
        n=len(valid),
        excluded=40 - len(valid),
        mean_ms=a.mean(),
        median_ms=np.median(a),
        p95_ms=p95,
        max_ms=a.max(),
        gate_ms=1000,
        decision="HOLD" if p95 > 1000 else "PASS latency only",
        geometry_checks=len(valid),
    )
    print(data["summary"])
    (out / "onnx_flip_ac_after.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
