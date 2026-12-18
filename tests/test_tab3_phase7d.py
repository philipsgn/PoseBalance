"""No private artifacts required except the explicitly marked provenance test."""
import base64
import io
import json
import re
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import train_tab3_phase7d_inner as t
from scripts import export_tab3_phase7d_candidate as export


def test_reference_and_grid():
    ref, ids = t.reference()
    jobs = list(t.fit_jobs(ids))
    assert len(jobs) == len({s[0] for s in jobs}) == 18
    assert len(ref["cache"]) == len(ref["dimensions"]) == 130
    assert (t.EPOCHS, t.BATCH, t.YAWS) == (12, 512, (-60, -30, 30, 60))
    assert t.collect(t.ROOT/"absent", ids, {})["status"] == "HOLD"
    for _, group, src, dst, _, fit, held in jobs:
        assert src != dst and not set(fit).intersection(held)
        assert not set(group).intersection(ids[v] for v in fit)


def test_projection_boundaries_and_replacement():
    xyz = np.random.default_rng(42).normal(size=(180, 24, 3))
    clean = np.ones(len(xyz), bool)
    clean[[40, 100]] = False
    proj, eligible = t.project_views(xyz, clean)
    for i in (0, 40, 100):
        assert not eligible[i:i+(21 if i else 20)].any()
    assert eligible[20].all()
    for a, b in zip((proj, eligible), t.project_views(xyz, clean)):
        np.testing.assert_array_equal(a, b)
    history = []
    for _ in range(2):
        aug = t.BatchYawReplacement(proj, eligible, np.ones((180, 9)), 777, None)
        x = np.ones((179, 21, 24), np.float32)
        y = np.zeros((179, 9), np.float32)
        aug(np.arange(179), x, y)
        assert aug.steps == 1 and aug.samples == 179 and aug.replaced == 179//4
        assert np.all(x[:, :, 9:] == 1)
        for i in np.flatnonzero(np.any(y, axis=1)):
            assert any(eligible[i, j] and np.allclose(x[i, :, :9]*180, proj[i-20:i+1, j])
                       for j in range(4))
            np.testing.assert_allclose(x[i, -1, :9]*180 + y[i], 1, atol=3e-5)
        history.append(x)
    np.testing.assert_array_equal(*history)


def test_partition_rejects_target_camera():
    spec = ("job", ("2",), "c17", "c18", 42, ["a"], ["b"])
    bundle = {("a", "c17"): dict(camera="c17", person_id="1", video_id="a"),
              ("b", "c18"): dict(camera="c18", person_id="2", video_id="b")}
    assert t.partition(bundle, spec)[0] == [bundle["a", "c17"]]
    bundle["a", "c17"]["camera"] = "c18"
    with pytest.raises(ValueError, match="leak"):
        t.partition(bundle, spec)


def fake_cell():
    base = dict(mae=2, extra=1, specificity=.8, balanced_accuracy=.7, all_f1=.6, clean_f1=.7)
    pair = dict(control=base, candidate=dict(base, mae=1))
    return dict(**pair, per_person={"1": pair})


@pytest.mark.parametrize("metric,bad", [("extra", 2), ("specificity", .79), ("all_f1", .59),
                                        ("clean_f1", .69), ("balanced_accuracy", .69)])
def test_gate(metric, bad):
    table = {key: {k: fake_cell() for k in t.CADENCES} for key in ("4/c18", "5/pooled", "1/c17")}
    assert not t.gate(table)
    table["4/c18"]["34ms"]["candidate"][metric] = bad
    assert t.gate(table)
    table["4/c18"]["34ms"] = fake_cell()
    table["5/pooled"]["34ms"]["candidate"]["mae"] = 2
    assert t.gate(table)


def test_complete_grid_and_paired_statistics():
    _, ids = t.reference()
    rows = []
    for job, _, _, dst, seed, _, held in t.fit_jobs(ids):
        for i, video in enumerate(held):
            for tick in t.CADENCES:
                rows.append(dict(job=job, person=ids[video], video=video, dst=dst, ex=i%6+1,
                                 seed=seed, cadence=tick, control=[2, 0, 2]+[1, 0, 0, 1]*3,
                                 candidate=[1, 0, 1]+[1, 0, 0, 1]*3))
    result = t.report(rows, ids)
    assert result["status"] == "PASS"
    assert len(result["inner_by_excluded_subject"]) == 10
    assert result["table"]["4/c18"]["34ms"]["paired_delta_ci95"]["mae"]["interval"] == [-1, -1]
    with pytest.raises(ValueError):
        t.report(rows[:-1], ids)


def test_export_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(export, "BASE", tmp_path)
    for name in ("../models", "/models", "deployment_refit", "g1_c17_to_c18_s42/../other"):
        with pytest.raises(ValueError):
            export.destination(name)
    name = "g1_c17_to_c18_s42"
    export.destination(name).mkdir()
    with pytest.raises(ValueError):
        export.destination(name)


def test_notebook():
    path = t.ROOT/"notebooks/05_tab3_phase7d_crossview_gpu.ipynb"
    with path.open(encoding="utf8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4
    code = "".join(nb["cells"][-1]["source"])
    compile(code, str(path), "exec")
    assert code.index('run("--preflight"') < code.index('run("--probe-only"') < code.index('run("--seeds"')
    blob = base64.b64decode(re.search(r'b64decode\("([^"]+)"', code)[1])
    assert t.sha256(blob).hexdigest() in code
    historical_guardrail_exempt = {
        "src/tab3_coach/safety_guardrails.py",
        "scripts/train_tab3_phase7d_inner.py",
    }  # Frozen Phase 7d snapshot pre-dates the Step 0 neutral AAFP guardrail refactor.
    with ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if z.getinfo(name).file_size:
                assert name.endswith((".py", ".json"))
                if name in historical_guardrail_exempt:
                    compile(z.read(name).decode("utf8"), name, "exec")
                else:
                    assert z.read(name) == (t.ROOT/name).read_bytes().replace(b"\r\n", b"\n")
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nb)


@pytest.mark.skipif(not t.CONTROLS.exists(), reason="Private inner controls not mounted")
def test_control_provenance():
    ref, ids = t.reference()
    assert len(t.controls(t.CONTROLS, ref, ids, strict=False)) == 18


def test_resume_exact_two_steps(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    monkeypatch.setattr(t, "EPOCHS", 2)
    monkeypatch.setattr(t, "BATCH", 32)
    n = 100
    x = np.random.default_rng(1).random((n, 21, 24), dtype=np.float32)
    eligible = np.ones((n, 4), bool)
    eligible[:20] = False
    arrays = x, np.ones((n, 9), np.float32), np.ones(n, np.float32), np.ones((n, 9)), np.ones((n, 4, 9)), eligible
    monkeypatch.setattr(t, "arrays_for", lambda *_: arrays)
    spec = ("job", ("2",), "c17", "c18", 42, ["a"], ["b"])
    ledger = {"job": dict(steps=8, samples=200, checkpoint_sha256="synthetic")}
    fit = [dict(lw=arrays[2], valid=arrays[2], video_id="a")]
    models = []
    for resume in (True, False):
        folder = tmp_path/str(resume)
        folder.mkdir()
        args = t.argparse.Namespace(data=None, probe_only=resume, out=folder, resume=resume)
        def run():
            t.train_job(spec, fit, args, folder, ledger, lambda: 0, device="cpu")
        if resume:
            run()
            assert len(t.read(folder/"sample_ledger.json")["steps"]) == 2
            args.probe_only = False
        run()
        assert len(t.read(folder/"sample_ledger.json")["steps"]) == 8
        models.append(t.strict_model(folder/"candidate.pt", spec))
    for a, b in zip(*[m.parameters() for m in models]):
        assert torch.equal(a, b)


def test_resume_verifies_complete_job(tmp_path):
    job = "g1_c17_to_c18_s42"
    spec = (job,)
    ledger = {job: {"steps": 2}}
    assert not t.complete(tmp_path, spec, ledger)
    for name in t.ARTIFACTS:
        (tmp_path/name).write_bytes(b"synthetic")
    t.save(tmp_path/"manifest.json", dict(job=job, code=t.digest(t.Path(t.__file__), True),
           reference=t.PIN, control=ledger[job], sha256={k: t.digest(tmp_path/k) for k in t.ARTIFACTS}))
    assert t.complete(tmp_path, spec, ledger)
    (tmp_path/"candidate.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="drift"):
        t.complete(tmp_path, spec, ledger)


def test_non_target_exercise_no_yaw():
    rec = {"reps": [{"exercise_id": 2}], "valid": np.ones(80, bool)}
    assert not t.projection(rec, None)[1].any()


def test_cpu_full_refused(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(t.sys, "argv", ["train", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="T4"):
        t.main()
    assert not list(tmp_path.iterdir())
