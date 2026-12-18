"""Offline geometry, pairing, promotion and self-contained notebook checks."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def geo():
    torch = pytest.importorskip("torch", reason="Phase 7f training requires PyTorch (Python310)")
    from scripts import train_tab2_phase7f_geo as study
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    yield study
    torch.set_num_threads(threads)


def test_geometry_rotation_and_gradient(geo):
    import torch
    box = torch.tensor([[-.125, -.0625], [.125, -.0625], [-.125, .0625], [.125, .0625]])
    truth = box.repeat(1, 17, 1) + .5
    assert geo.endplate_geometry_loss(truth, truth).item() == 0
    losses = []
    for angle in (0, 10, 30, 60, 90):
        p = truth.clone()
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        p[:, :4] = box @ box.new_tensor([[c, s], [-s, c]]) + .5
        assert torch.allclose(p[:, :4].mean(1), truth[:, :4].mean(1))
        loss = geo.endplate_geometry_loss(p.requires_grad_(), truth)
        loss.backward()
        assert torch.isfinite(p.grad).all()
        losses.append(loss.item())
    assert all(x < y for x, y in zip(losses, losses[1:]))
    degenerate = torch.zeros_like(truth, requires_grad=True)
    geo.endplate_geometry_loss(degenerate, truth).backward()
    assert torch.isfinite(degenerate.grad).all()


def test_solver_vectors(geo):
    import torch
    from src.tab2_xray.cobb_solver import _midline_vectors
    xy = np.random.default_rng(42).random((3, 68, 2))
    np.testing.assert_allclose(geo.midline(torch.from_numpy(xy)).numpy(),
                               np.stack([_midline_vectors(row) for row in xy]), atol=1e-12)


def test_cpu_hrnet_step(geo):
    import torch
    torch.manual_seed(123)
    net = geo.nb3.build_model("hrnet_w18", pretrained=False)
    x, y = torch.randn(1, 3, 512, 256), torch.rand(1, 68, 2)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    old = net.heat.weight.detach().clone()
    loss = geo.training_loss(net, x, y, .25)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(net.heat.weight.grad).all()
    opt.step()
    assert not torch.equal(net.heat.weight, old)


def test_baseline_term_exact(geo):
    import torch
    net = torch.nn.Conv2d(3, 68, 1)
    net.kind = "hrnet_w18"
    x, y = torch.randn(2, 3, 16, 8), torch.rand(2, 68, 2)
    base = geo.nb3._compute_landmark_loss(net, x, y)
    coords, _ = geo.nb3._model_predict(net, x)
    assert torch.equal(base, geo.training_loss(net, x, y, 0))
    assert torch.equal(base + .25 * geo.endplate_geometry_loss(coords, y),
                       geo.training_loss(net, x, y, .25))


def test_cv_gate_and_missing_pair(geo):
    rows = [dict(seed=s, fold=f, arm=a, metrics=dict.fromkeys(geo.METRICS, .5))
            for s in geo.nb3.SEEDS for f in range(5) for a in ("control", "candidate")]
    assert not geo.decide(rows)["passed"]
    rows[1]["metrics"][geo.MAIN] = .4
    assert geo.decide(rows)["seed"] == 42
    for key, value in (("NME", .6), ("Convexity_Accuracy", .4)):
        rows[1]["metrics"][key] = value
        assert not geo.decide(rows)["passed"]
        rows[1]["metrics"][key] = .5
    with pytest.raises(ValueError, match="Incomplete"):
        geo.decide(rows[:-1])


def test_notebook_integrity():
    nb = json.loads((ROOT / "notebooks/07_tab2_phase7f_hrnet_geo_gpu.ipynb").read_text("utf8"))
    assert nb["nbformat"] == 4
    blocks = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for block in blocks:
        compile(block, "phase7f", "exec")
    code = "\n".join(blocks)
    assert code.index('os.environ["CUDA_VISIBLE_DEVICES"] = "0"') < code.index("import torch")
    assert code.index('run("--preflight")') < code.index('run("--probe-only", "--resume")') < code.index('run("--resume")')
    assert "phase7f_diagnostics.zip" in code
    packed = ast.literal_eval(ast.parse(blocks[1]).body[0].value)
    assert {"scripts/train_tab2_cloud.py", "scripts/train_tab2_phase7f_geo.py",
            "splits/aasce_group_splits.json", "src/tab2_xray/cobb_solver.py",
            "src/core_vision/quality_gate.py", "src/tab2_xray/landmark_inference.py"} <= packed.keys()
    for name, (sha, blob) in packed.items():
        raw = zlib.decompress(base64.b64decode(blob))
        assert hashlib.sha256(raw).hexdigest() == sha
        assert raw == (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if name.endswith(".py"):
            compile(raw, name, "exec")
