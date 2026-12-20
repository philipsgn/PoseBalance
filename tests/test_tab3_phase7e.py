"""CPU-only regression tests. No external datasets or production models."""

import copy
import io
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts import train_tab3_phase7e_inner as e  # noqa: E402


def inputs():
    x = torch.rand(12, 21, 24)
    x[:, :, 18:] = torch.eye(6).repeat(2, 1)[:, None, :]
    return x


def test_freeze_and_gate():
    base = e.d.cloud.build_model("residual_mlp")
    m = e.Ex5GatedResidualCalibrator(base).train()
    x = inputs()
    assert not base.training and all(not p.requires_grad for p in base.parameters())
    assert sum(p.numel() for p in m.adapter.parameters()) == 12425
    before = base(x)
    assert torch.equal(m(x), before)
    opt = torch.optim.AdamW(m.adapter.parameters(), lr=0.001, weight_decay=0.01)
    for _ in range(2):
        e.step(
            m,
            opt,
            torch.cuda.amp.GradScaler(enabled=False),
            x.numpy(),
            np.ones((12, 9), np.float32),
            "cpu",
        )
    assert torch.equal(base(x), before)
    assert all(p.grad is None for p in base.parameters())
    changed = (m(x) != before).any(1)
    assert torch.equal(changed, x[:, -1, 22].bool())
    x[:, :-1, 22] = 1
    assert torch.equal((m(x) != base(x)).any(1), changed)


def test_opset17_memory_only():
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    m = e.Ex5GatedResidualCalibrator(e.d.cloud.build_model("residual_mlp")).eval()
    torch.nn.init.constant_(m.adapter[-1].bias, 0.25)
    f = io.BytesIO()
    torch.onnx.export(
        m,
        inputs(),
        f,
        opset_version=17,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
    )
    sess = ort.InferenceSession(f.getvalue(), providers=["CPUExecutionProvider"])
    for n in (1, 6, 12):
        x = inputs()[:n]
        pred = sess.run(None, {"x": x.numpy()})[0]
        assert pred.shape == (n, 9)
        np.testing.assert_allclose(pred, m(x).detach().numpy(), rtol=0, atol=1e-4)


def test_clean_mask_and_mild_yaw():
    r = dict(valid=np.ones(300, bool), lw=np.ones(300, np.float32))
    r["valid"][80] = False
    r["lw"][140:160] = 0
    mask = e.clean_endpoints(r)
    assert not mask[:20].any() and mask[20] and not mask[80:101].any()
    assert not mask[140:180].any() and mask[180]
    xyz = np.random.default_rng(9).normal(size=(300, 24, 3))
    p, ok = e.project_views(xyz, r["valid"] & (r["lw"] > 0))
    assert not ok[~mask].any()
    assert e.YAWS == (-30, -15, 15, 30)
    np.testing.assert_array_equal(e.d.project_views(xyz, r["valid"])[0][:80, 1], p[:80, 0])
    aug = e.BatchYawReplacement(p, ok, np.zeros((300, 9)), 42, None)
    x, y = np.zeros((256, 21, 24)), np.zeros((256, 9))
    aug(np.arange(256), x, y)
    assert aug.replaced == 64
    for i in np.flatnonzero(x.any((1, 2))):
        assert any(ok[i, j] and np.allclose(x[i, :, :9] * 180, p[i - 20 : i + 1, j]) for j in range(4))


def test_gate_and_extras():
    assert e.extra_counts(
        [dict(lo=0, hi=5), dict(lo=7, hi=9), dict(gt_index=0)], [dict(lo=5, hi=8)]
    ) == [1, 1]
    c = dict(mae=3.0, specificity=0.4, balanced_accuracy=0.5, all_f1=0.6, clean_f1=0.7)
    item = dict(control=c, candidate=dict(c, mae=2.0))
    people = {i: copy.deepcopy(item) for i in range(8)}
    table = {
        "5/pooled": {t: dict(copy.deepcopy(item), per_person=people) for t in e.d.CADENCES},
        "5/c17": {"34ms": dict(control=c, candidate=dict(c, mae=3.5))},
    }
    assert not e.gate(table)
    for i in range(4):
        people[i]["candidate"]["mae"] = 3
    assert "majority" in e.gate(table)
    table["5/c17"]["34ms"]["candidate"].update(mae=3.51, specificity=0.39)
    table["5/pooled"]["34ms"]["candidate"]["mae"] = 3
    assert {"majority", "cadence", "5/c17:34ms:reverse", "5/c17:34ms:specificity"} <= set(e.gate(table))


def test_probe_resume_equivalence(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    spec = next(e.d.fit_jobs(e.d.reference()[1]))
    ledger = {spec[0]: dict(checkpoint_sha256="fixture")}
    xs = inputs()[4:5].repeat(525, 1, 1).numpy()
    gt = np.ones((525, 9), np.float32)
    ok = np.ones((525, 4), bool)
    ok[:20] = False
    base = e.d.cloud.build_model("residual_mlp")
    monkeypatch.setattr(e, "model_for", lambda *_: e.Ex5GatedResidualCalibrator(copy.deepcopy(base)))
    monkeypatch.setattr(
        e, "arrays_for", lambda *_: (xs, gt, ok.any(1), gt, np.ones((525, 4, 9), np.float32), ok)
    )

    def run(folder, probe=False, resume=False):
        args = SimpleNamespace(out=folder, probe_only=probe, resume=resume, data=None)
        folder.mkdir(exist_ok=True)
        e.train_job(spec, [], args, folder, ledger, lambda: 0, "cpu")
        return e.read(folder / "sample_ledger.json")["steps"]

    assert len(run(tmp_path / "a", True)) == 2
    steps = run(tmp_path / "a", resume=True)
    assert len(steps) == 20 and steps == run(tmp_path / "b")

    def state(k):
        return torch.load(tmp_path / k / "candidate.pt", map_location="cpu", weights_only=True)[
            "state_dict"
        ]

    a, b = state("a"), state("b")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_summary_and_missing_grid(tmp_path):
    rows = [
        dict(
            person=str(i),
            seed=seed,
            control=[1, 2, 0] + [1] * 12,
            candidate=[1, 2, 0] + [1] * 12,
            extras=dict(control=[0, 2], candidate=[1, 1]),
        )
        for i in range(8)
        for seed in e.d.SEEDS
    ]
    s = e.summarize(rows)
    assert s["paired_delta_ci95"]["extra_outside_gt"] == dict(valid=2000, interval=[-8.0, -8.0])
    assert e.collect(tmp_path, e.d.reference()[1], {})["status"] == "HOLD"


def test_phase7e_notebook_and_exporter_guard(monkeypatch, tmp_path):
    import base64
    import json
    import re
    from zipfile import ZipFile
    from scripts import export_tab3_phase7e_candidate as exp7e

    path = e.ROOT / "notebooks/06_tab3_phase7e_ex5_adapter_gpu.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code = "".join(nb["cells"][-1]["source"])
    compile(code, str(path), "exec")
    assert code.index('CUDA_VISIBLE_DEVICES') < code.index('import torch')
    assert code.index('run("--preflight")') < code.index('run("--probe-only", "--resume")') < code.index('run("--resume")')
    blob = base64.b64decode(re.search(r'b64decode\("([^"]+)"', code)[1])
    # Pin the whole ZIP independently of the self-check inside notebook 07c7ef0.
    bundle_sha = "67cf6bf0f0b2983de2f145524c7b788e2923b2bf0ddbd0ebb4ce03417f3321da"
    assert e.d.sha256(blob).hexdigest() == bundle_sha
    assert bundle_sha in code
    # NB06 is a frozen historical Phase 7e experiment archive: keep its embedded bundle intact
    # and validate archived SHAs for the two files legitimately evolved after Phase 7e closed.
    archived_post_7e_shas = {
        "scripts/train_tab3_phase7d_inner.py": "95c510d15828495199cd8d9dc6c869c24a7d15643e20608b222596a36f1e86d8",
        "src/tab3_coach/safety_guardrails.py": "1d57fab4f6886babe884ec7b4294996ac9131f7908416c73f9d6444538f5e633",
    }
    with ZipFile(io.BytesIO(blob)) as z:
        assert "scripts/train_tab3_phase7e_inner.py" in z.namelist()
        for name in z.namelist():
            if z.getinfo(name).file_size:
                assert name.endswith((".py", ".json"))
                archived = z.read(name)
                if name.endswith(".py"):
                    compile(archived.decode("utf-8"), f"nb06:{name}", "exec")
                if name in archived_post_7e_shas:
                    assert e.d.sha256(archived).hexdigest() == archived_post_7e_shas[name]
                else:
                    assert archived == (e.ROOT / name).read_bytes().replace(b"\r\n", b"\n")

    monkeypatch.setattr(exp7e, "BASE", tmp_path)
    for bad in ("../models", "/models", "deployment_refit", "g1_c17_to_c18_s42/../other"):
        with pytest.raises(ValueError):
            exp7e.destination(bad)
    target = exp7e.destination("g1_c17_to_c18_s42")
    target.mkdir()
    with pytest.raises(ValueError):
        exp7e.destination("g1_c17_to_c18_s42")
