import json
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.audit_tab1_research import group_folds, selective_summary, signature
from scripts.audit_tab3_strata import summarize
from scripts import train_tab1_prior_study, train_tab3_cloud
from scripts.train_tab1_prior_study import balancing, class_rates, clinical_scenarios


def test_bone_signature_invariance_and_insufficient_observations():
    pose = np.ones((30, 17, 3))
    pose[:, :, :2] = np.arange(17)[:, None] * [1, 2]
    shifted = pose.copy()
    shifted[..., :2] = 4 * shifted[..., :2] + [30, -25]
    np.testing.assert_allclose(signature(pose), signature(shifted), atol=1e-12)
    shifted[0, 5, 2] = 0.49
    assert signature(shifted) is None


def test_grouped_folds_cover_each_row_once_without_group_overlap():
    groups = np.repeat(np.arange(24), 3)
    labels = np.tile(np.arange(3), 24)
    seen = []
    for fit, validation, test in group_folds(labels, groups):
        parts = [set(groups[split]) for split in (fit, validation, test)]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        seen.extend(test)
    assert sorted(seen) == list(range(len(labels)))


def test_selective_empty_seed_has_no_overall_score():
    labels = np.arange(3)
    probabilities = np.repeat(np.eye(3)[None], 3, axis=0)
    keep = np.array([[True, True, True], [False] * 3, [True, True, True]])
    result = selective_summary(labels, probabilities, keep)
    assert result["coverage_per_seed"] == [1.0, 0.0, 1.0]
    assert result["seed_macro_f1"] == [1.0, None, 1.0]
    assert result["macro_f1_sampling_ci95"] is None
    assert result["error_rate_per_seed"] == [0.0, None, 0.0]


def test_tab3_repeat_samples_use_same_reps_across_three_seeds():
    rows = [dict(seed=seed, person_id=subject, video_id=str(subject), camera="c17", lo=0,
                 hi_exclusive=10, correctness=1, raw_correct=0, cal_correct=1, mocap_erroneous=False,
                 angle_count=1, raw_abs_sum=10, raw_squared_sum=100, cal_abs_sum=6, cal_squared_sum=36)
            for seed in (42, 43, 44) for subject in (1, 2)]
    result = summarize(rows, calibrated=True)
    assert result["cal_minus_raw"]["mae_deg"] == {"mean": -4.0, "seed_sd": 0.0, "participant_ci95": [-4.0, -4.0]}
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows[:-1], calibrated=True)


def test_tab3_evidence_excludes_bad_mocap_from_angle_errors(monkeypatch):
    monkeypatch.setattr(train_tab3_cloud, "evaluate_rep_correctness", lambda *_: {"correct": True})
    repetitions = [dict(lo=i, hi=i+1, exercise_id=1, correctness=1, subtype=None, mocap_erroneous=i == 1)
                   for i in range(3)]
    raw = np.zeros((3, 9), dtype=np.float32)
    record = dict(person_id="1", camera="c17", video_id="recording", reps=repetitions,
                  valid=np.array([True, True, False]), raw=raw, gt3d=raw + 10)
    evidence = []
    scores = train_tab3_cloud._score_bundle_slices([(record, raw + 4)], rep_evidence=evidence.append)
    assert [row["angle_count"] for row in evidence] == [9, 0, 0]
    assert evidence[0]["cal_abs_sum"] == 54.0
    assert evidence[1]["raw_correct"] == 1
    assert evidence[2]["cal_correct"] is None
    assert scores["all_view_reps"] == 2 and scores["clean_view_reps"] == 1


def test_tab1_balanced_sampler_replaces_class_weights():
    labels = np.repeat(np.arange(3), [8, 1, 1])
    weights, probabilities = balancing(labels, balanced=True)
    assert weights is None
    np.testing.assert_allclose(np.bincount(labels, weights=probabilities), [1 / 3] * 3)
    weights, probabilities = balancing(labels, balanced=False)
    assert probabilities is None
    np.testing.assert_allclose(np.bincount(labels) * weights, [10 / 3] * 3)


def test_tab1_ppv_scenario_is_independent_of_sample_mix():
    cm = np.array([[8, 1, 1], [2, 18, 0], [8, 0, 32]])
    sensitivity, specificity, ppv = class_rates(cm)
    np.testing.assert_allclose(sensitivity, [.8, .9, .8])
    assert specificity[0] == pytest.approx(1 - 10 / 60)
    assert ppv[0, 0] == pytest.approx(.008 / (.008 + .99 * .15))
    _, _, larger = class_rates(cm * np.array([1, 4, 2])[:, None])
    np.testing.assert_allclose(larger, ppv)


def test_tab1_single_export_ppv_has_sampling_ci_but_no_seed_sd():
    labels = np.repeat(np.arange(3), 4)
    result = clinical_scenarios(labels, np.eye(3)[labels][None])
    assert len(result["scenario_ppv"]) == 9
    assert result["scenario_ppv"][0]["mean"] == 1.0
    assert result["scenario_ppv"][0]["seed_sd"] is None
    assert result["sensitivity"][0]["sequence_ci95"] == {"lo": 1.0, "hi": 1.0}


def test_tab1_study_resumes_and_only_scores_the_locked_arm(tmp_path, monkeypatch):
    study = train_tab1_prior_study
    out = tmp_path / "run"
    checkpoints_seen = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True),
                                 save=lambda obj, path: path.write_bytes(pickle.dumps(obj)),
                                 load=lambda path, **_: pickle.loads(path.read_bytes()))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(study, "prepare", lambda root: ([(None, i) for i in range(3)], "val", ["a", "b", "c"], {}))
    monkeypatch.setattr(study, "_tensorize", lambda rows: (None, None, np.arange(3)))
    monkeypatch.setattr(study, "resume_spec", lambda *args: {"fixture": 1})
    monkeypatch.setattr(study, "export_onnx", lambda *args: (0., 1.))

    attempts = []

    def fake_train(torch, fit, validation, noise, balanced, seed):
        attempts.append((noise, balanced, seed))
        if len(attempts) == 2:
            raise RuntimeError("simulated interruption")
        return (noise, balanced, seed), {"seed": seed, "macro_f1": float(balanced and not noise),
                                         "validation_cutoffs": [0.] * len(study.COVERAGES)}

    def open_test(ids, lookup):
        lock = json.loads((out / "validation_lock.json").read_text())
        assert lock["selected_index"] == 3
        assert sorted(f.name for f in out.glob("*.pt")) == [f"stgcn_seed_{seed}.pt" for seed in study.SEEDS]
        return "test"

    fake_model = SimpleNamespace(to=lambda _: fake_model, load_state_dict=checkpoints_seen.append)
    monkeypatch.setattr(study, "train_seed", fake_train)
    monkeypatch.setattr(study, "load_rows", open_test)
    monkeypatch.setattr(study, "build_model", lambda _: fake_model)
    monkeypatch.setattr(study, "_predict_metrics", lambda *args: (None, np.eye(3)))
    monkeypatch.setattr(study, "release_cuda", lambda: None)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        study.run(tmp_path, out)
    assert len(list((out / "arm_checkpoints").glob("*.pt"))) == 1
    study.run(tmp_path, out)
    assert attempts.count((True, False, study.SEEDS[0])) == 1
    assert checkpoints_seen == [(False, True, seed) for seed in study.SEEDS] + [(False, True, study.SEEDS[0])]
    study.run(tmp_path, out)
    assert len(attempts) == 13
    monkeypatch.setattr(study, "resume_spec", lambda *args: {"fixture": 2})
    with pytest.raises(ValueError, match="mismatched study_manifest"):
        study.run(tmp_path, out)
