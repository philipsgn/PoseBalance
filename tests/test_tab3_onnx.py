from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np
import pytest

from src.tab3_coach import AngleCalibratorOnnx, coco17_joint_confidences_to_angles9

ROOT = Path(__file__).resolve().parents[1]


def test_causal_future_invariance():
    def infer(x):
        return x[:, -1, :9] * 0 + 3.0
    seq = np.arange(90, dtype=np.float32).reshape(10, 9)
    changed = seq.copy(); changed[6:] = -changed[6:] * 10
    one, two = AngleCalibratorOnnx(infer_callable=infer), AngleCalibratorOnnx(infer_callable=infer)
    a, b = one.predict_sequence(seq), two.predict_sequence(changed)
    np.testing.assert_allclose(a[:6], b[:6], atol=1e-6, rtol=0)


def test_no_transformer_or_bidirectional_guard():
    for name in ("src/tab3_coach/calibrator.py", "scripts/train_tab3_cloud.py"):
        source = (ROOT / name).read_text(encoding="utf-8")
        for forbidden in ("Transformer", "MultiheadAttention", "bidirectional=True"):
            assert forbidden not in source


def test_mock_onnx_residual_and_cpu_latency():
    class MockSession:
        def get_inputs(self): return [type("Input", (), {"name": "input"})()]
        def run(self, outputs, feed): return [np.full((1, 9), 200, dtype=np.float32)]
    model = AngleCalibratorOnnx(session=MockSession())
    out, _ = model.predict_step(np.full(9, 170, np.float32))
    assert np.all(out == 180)
    fallback = AngleCalibratorOnnx(model_path=ROOT / "not-present.onnx")
    out, meta = fallback.predict_step(np.full(9, 50, np.float32))
    assert np.all(out == 50) and meta["passthrough"]
    start = time.perf_counter()
    for _ in range(1000): fallback.predict_step(np.full(9, 50, np.float32))
    assert (time.perf_counter() - start) * 1000 / 1000 < 2.0


def test_rehab24_loader_and_erroneous_mask():
    from scripts.train_tab3_cloud import load_rehab24, smoke_summary
    rows = load_rehab24()
    bad = [r for r in rows if r["mocap_erroneous"]]
    assert len(rows) == 1072 and len(bad) == 15
    assert {r["video_id"] for r in bad} == {"PM_113", "PM_121"}
    assert all(r["loss_weight"] == 0 for r in bad)
    assert sum(r["loss_weight"] for r in rows) == 1057
    summary = smoke_summary()
    assert summary["clean_reps"] == 1057 and summary["oracle_2d_raw_vs_3d"]["mae_deg"] >= 0


def test_conditional_torch_onnx_parity():
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from scripts.train_tab3_cloud import build_model
    from src.tab3_coach.calibrator import INPUT_DIM, WINDOW_SIZE
    x = torch.randn(1, WINDOW_SIZE, INPUT_DIM)
    dest = Path(".pytest_cache/tab3_parity_tmp.onnx")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for kind in ("residual_mlp", "causal_tcn", "small_gru"):
        m = build_model(kind).eval()
        torch.onnx.export(m, x, str(dest), opset_version=17, input_names=["input"], output_names=["residual_deg"])
        sess = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
        actual = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        with torch.no_grad():
            expected = m(x).numpy()
        assert float(np.max(np.abs(expected - actual))) <= 1e-4
    dest.unlink(missing_ok=True)


def test_vectorized_causal_windows_match_stepwise():
    from scripts.train_tab3_cloud import build_causal_examples
    from src.tab3_coach.calibrator import WINDOW_SIZE, build_calibrator_window
    rng = np.random.default_rng(123)
    ang = rng.uniform(20, 160, size=(30, 9)).astype(np.float32)
    cnf = rng.uniform(0.3, 1.0, size=(30, 9)).astype(np.float32)
    tgt = rng.uniform(20, 160, size=(30, 9)).astype(np.float32)
    win, y, w = build_causal_examples([(ang, cnf, tgt, 1.0, 3)], window_size=WINDOW_SIZE)
    assert win.shape == (30, WINDOW_SIZE, 24) and y.shape == (30, 9) and w.shape == (30,)
    for t in (0, 10, 20, 29):
        step = build_calibrator_window(ang[: t + 1], cnf[: t + 1], 3, WINDOW_SIZE)[0]
        np.testing.assert_allclose(win[t], step, atol=1e-6)


def test_visibility_mapping_is_nine_angles():
    p = np.ones((17, 3), dtype=np.float32)
    assert coco17_joint_confidences_to_angles9(p).shape == (9,)


def test_fold_rejects_shared_subject_and_recording():
    from scripts.train_tab3_cloud import validate_fold
    a={"person_id":"1","video_id":"A"}
    with pytest.raises(ValueError,match="Subject leakage"):
        validate_fold([a],[{"person_id":"1","video_id":"B"}])
    with pytest.raises(ValueError,match="Recording leakage"):
        validate_fold([a],[{"person_id":"2","video_id":"A"}])
    validate_fold([a],[{"person_id":"2","video_id":"B"}])


def test_bundle_masks_bad_mocap_and_invalid_cache(tmp_path,monkeypatch):
    import io,zipfile
    from scripts import train_tab3_cloud as tr
    def payload(a):
        b=io.BytesIO();np.save(b,a);return b.getvalue()
    for name in ("2d_joints.zip","3d_joints.zip"):
        with zipfile.ZipFile(tmp_path/name,"w") as z:
            if name=="3d_joints.zip":z.writestr("Ex1/PM_000-30fps.npy",payload(np.ones((5,26,4))))
    rows=[{"exercise_id":1,"video_id":"PM_000","person_id":1,"first_frame":0,"last_frame":4,
           "exercise_subtype":"","correctness":1,"mocap_erroneous":0},
          {"exercise_id":1,"video_id":"PM_000","person_id":1,"first_frame":2,"last_frame":3,
           "exercise_subtype":"","correctness":0,"mocap_erroneous":1}]
    monkeypatch.setattr(tr,"load_rehab24",lambda root:rows)
    monkeypatch.setattr(tr,"compute_angles_rehab3d",lambda a:np.full((len(a),9),90,dtype=np.float32))
    for cam in ("c17","c18"):
        np.savez(tmp_path/f"PM_000-{cam}.npz",coco17=np.ones((5,17,3)),angles9=np.full((5,9),80),valid_mask=np.array([1,0,1,1,1]))
    bundle=tr._load_source_bundle("gate_b",tmp_path,tmp_path)
    for rec in bundle.values():np.testing.assert_array_equal(rec["lw"],[1,0,0,0,1])
    scores=tr._score_bundle_slices([(r,r["raw"]) for r in bundle.values()])
    assert scores["all_view_reps"]==4 and scores["clean_view_reps"]==2


def test_gate_b_cache_requires_validity_schema(tmp_path,monkeypatch):
    import io,zipfile
    from scripts import train_tab3_cloud as tr
    b=io.BytesIO();np.save(b,np.ones((2,26,4)))
    with zipfile.ZipFile(tmp_path/'3d_joints.zip','w') as z:z.writestr('Ex1/PM_000-30fps.npy',b.getvalue())
    with zipfile.ZipFile(tmp_path/'2d_joints.zip','w'):pass
    monkeypatch.setattr(tr,'load_rehab24',lambda root:[{'exercise_id':1,'video_id':'PM_000','person_id':1}])
    np.savez(tmp_path/'PM_000-c17.npz',coco17=np.ones((2,17,3)),angles9=np.ones((2,9)))
    with pytest.raises(ValueError,match='schema missing'):
        tr._load_source_bundle('gate_b',tmp_path,tmp_path)
