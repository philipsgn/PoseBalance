"""CPU-only regression tests for Phase 8 Tab 1 CV, binary vs 3-class heads, mirror symmetry, and Notebook 08."""
from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import train_tab1_phase8_cv as p8
from src.tab1_gait.gait_preprocessor import preprocess_gait_sequence


def _synthetic_walk(seed: int, frames: int = 90) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, frames, dtype=np.float32)
    arr = np.zeros((frames, 17, 3), dtype=np.float32)
    base_x = np.array([0, -2, 2, -5, 5, -18, 18, -22, 22, -24, 24, -12, 12, -13, 13, -14, 14], dtype=np.float32)
    base_y = np.array([-80, -84, -84, -81, -81, -55, -55, -30, -30, -5, -5, 0, 0, 45, 45, 90, 90], dtype=np.float32)
    for f in range(frames):
        arr[f, :, 0] = 320.0 + base_x + 4.0 * np.sin(t[f]) + rng.normal(0.0, 0.3, size=17)
        arr[f, :, 1] = 240.0 + base_y + rng.normal(0.0, 0.3, size=17)
        arr[f, :, 2] = 0.92
    return arr


def test_mirror_pose_sequence_reflects_x_and_preserves_pav() -> None:
    raw = _synthetic_walk(7)
    mir = p8.mirror_pose_sequence(raw)
    sk_raw, pav_raw = preprocess_gait_sequence(raw)
    sk_mir, pav_mir = preprocess_gait_sequence(mir)

    np.testing.assert_allclose(sk_mir[0, :, 0], -sk_raw[0, :, 0], atol=1e-4)
    np.testing.assert_allclose(sk_mir[0, :, 5], -sk_raw[0, :, 6], atol=1e-4)
    np.testing.assert_allclose(sk_mir[1, :, 5], sk_raw[1, :, 6], atol=1e-4)
    assert pav_mir["shd_norm"] == pytest.approx(pav_raw["shd_norm"], abs=1e-5)
    assert pav_mir["phd_norm"] == pytest.approx(pav_raw["phd_norm"], abs=1e-5)
    assert pav_mir["trunk_tilt_deg"] == pytest.approx(pav_raw["trunk_tilt_deg"], abs=1e-4)


def test_stratified_group_folds_partition_cleanly_without_group_leakage() -> None:
    rows = []
    ids = []
    # Create 45 sequences across 15 bone-ratio scales (3 classes interleaved).
    for g in range(15):
        scale_y = 0.8 + 0.04 * g
        for c in range(3):
            idx = g * 3 + c
            ids.append(f"{idx:05d}")
            arr = _synthetic_walk(100 + idx)
            arr[..., 1] = 240.0 + (arr[..., 1] - 240.0) * scale_y
            rows.append((arr, c))

    groups, folds = p8.build_stratified_group_folds(ids, rows, n_splits=5, random_state=42)
    assert len(folds) == 5
    seen_val = []
    for f in folds:
        assert not (set(groups[f["train_idx"]]) & set(groups[f["val_idx"]]))
        assert all(v > 0 for v in f["val_class_counts"].values())
        assert sum(f["val_class_counts"].values()) == f["val_n"]
        seen_val.extend(f["val_idx"])
    assert sorted(seen_val) == list(range(len(ids)))


def test_phase8_manifest_disjointness_and_positive_vs_rest_metrics() -> None:
    split = p8._load_json(p8.SPLIT_PATH)
    seq_val = p8._load_json(p8.SEQUENCE_SPLIT_PATH)
    assert not (set(seq_val["FIT_SET"]) & set(seq_val["VALIDATION_SET"]))
    assert set(seq_val["FIT_SET"]) | set(seq_val["VALIDATION_SET"]) == set(split["TRAIN_SET"])
    assert not (set(split["TRAIN_SET"]) & set(split["TEST_SET"]))

    rng = np.random.default_rng(11)
    y = np.array([0] * 40 + [1] * 10 + [2] * 20)
    bin_logits = (y == 2).astype(np.float64) * 2.5 - 1.2 + rng.normal(0.0, 0.4, size=len(y))
    tri_logits = np.column_stack((
        (y == 0).astype(np.float64) * 2.0,
        (y == 1).astype(np.float64) * 0.2,
        (y == 2).astype(np.float64) * 2.5,
    )) + rng.normal(0.0, 0.4, size=(len(y), 3))

    t_bin = p8.fit_temperature_val(bin_logits[:, None], y, head_mode="binary")
    assert 0.2 <= t_bin <= 5.0
    ev_bin = p8.evaluate_predictions(bin_logits[:, None], y, head_mode="binary", temperature=t_bin, val_threshold=0.5)
    assert ev_bin["auroc_positive_vs_rest"] > 0.85
    assert ev_bin["neutral_ovr_auroc"] == "N/A_binary_head"
    assert len(ev_bin["hypothetical_prevalence_ppv_real_unverified"]) == 4

    ev_tri = p8.evaluate_predictions(tri_logits, y, head_mode="3class", temperature=1.0, val_threshold=0.35)
    assert ev_tri["macro_f1"] is not None
    assert isinstance(ev_tri["neutral_ovr_auroc"], float)


def test_binary_vs_3class_torch_heads_and_training() -> None:
    torch = pytest.importorskip("torch")
    x = torch.randn(4, 3, 120, 17)
    pav = torch.rand(4, 3)
    m_bin = p8.build_phase8_model("binary").eval()
    m_tri = p8.build_phase8_model("3class").eval()
    assert m_bin(x, pav).shape == (4, 1)
    assert m_tri(x, pav).shape == (4, 3)

    rows = [(_synthetic_walk(200 + i), i % 3) for i in range(18)]
    sp_bin = p8._build_ablation_specs()[1]
    res = p8.train_one_run(sp_bin, rows[:12], rows[12:], seed=42, epochs=1, batch_size=6, device="cpu")
    assert res["val_logits"].shape == (6, 1)


def test_phase8_onnx_export_and_ort_parity(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    for head in ("binary", "3class"):
        models = [p8.build_phase8_model(head) for _ in range(3)]
        onnx_meta = p8.export_ensemble_onnx(models, head, tmp_path / f"{head}.onnx")
        assert onnx_meta["head_mode"] == head and onnx_meta["max_abs_diff"] < 1e-4
        assert all(not model.training for model in models)


def test_notebook_08_integrity_and_lightweight_kaggle_unpack(tmp_path) -> None:
    nb_path = p8.REPO_ROOT / "notebooks/08_tab1_phase8_screening_gpu.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code = "".join(nb["cells"][-1]["source"])
    compile(code, str(nb_path), "exec")
    assert code.index('run("--preflight")') < code.index('run("--probe-only")') < code.index('run("--seeds"')
    blob = base64.b64decode(re.search(r'b64decode\("([^"]+)"', code)[1])
    assert p8.sha256(blob).hexdigest() in code

    extract_dir = tmp_path / "kaggle_unpack"
    with ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if z.getinfo(name).file_size:
                assert name.endswith((".py", ".json"))
                assert z.read(name) == (p8.REPO_ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        z.extractall(extract_dir)

    # Prove unpacked bundle imports cleanly WITHOUT src/core_vision or mediapipe (Kaggle T4 simulation).
    assert not (extract_dir / "src/core_vision").exists()
    proc = subprocess.run(
        [sys.executable, "-c", "import scripts.train_tab1_phase8_cv as m; assert len(m._build_ablation_specs()) == 6"],
        cwd=extract_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_test_scored_lock_refuses_second_test_evaluation(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    del torch
    out_dir = tmp_path / "phase8_locked"
    out_dir.mkdir(parents=True)
    (out_dir / "test_scored.lock").write_text("{}", encoding="utf-8")

    def fail_if_loaded(**kwargs):
        pytest.fail("A locked run should not load data or retrain")

    monkeypatch.setattr(p8, "load_verified_splits", fail_if_loaded)
    monkeypatch.setattr(sys, "argv", ["phase8", "--out", str(out_dir)])
    with pytest.raises(RuntimeError, match="test_scored.lock"):
        p8.main()
    (out_dir / "phase8_report.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["phase8", "--out", str(out_dir), "--resume"])
    p8.main()


def test_resume_reuses_completed_test_batches(tmp_path):
    class InterruptedSession:
        calls = []

        def get_outputs(self):
            from types import SimpleNamespace
            return [SimpleNamespace(shape=["batch", 1])]

        def run(self, names, feed):
            batch = feed["skeleton"]
            self.calls.append(int(batch[0, 0]))
            if self.calls == [0, 64]:
                raise RuntimeError("interrupted")
            return [batch.copy()]

    session = InterruptedSession()
    skeleton = np.arange(65, dtype=np.float32).reshape(-1, 1)
    with pytest.raises(RuntimeError, match="interrupted"):
        p8.infer_test_batches(session, skeleton, skeleton, tmp_path)
    logits = p8.infer_test_batches(session, skeleton, skeleton, tmp_path)
    np.testing.assert_array_equal(logits, skeleton)
    assert session.calls == [0, 64, 64]


def test_locked_threshold_preserves_specificity_on_tied_scores():
    y = np.array([0, 0, 1, 1])
    for scores in (np.full(4, 0.5), np.array([.2, .5000004, .5000005, .8])):
        point = p8._sensitivity_at_spec(y, scores, .90)
        assert np.mean(scores[y == 0] < point["threshold"]) >= .90
        assert np.isfinite(point["threshold"])
