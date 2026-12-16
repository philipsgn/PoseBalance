"""Tests for the locked NB4 options and portable held-out score replay."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import tab3_residual_study as study


def test_real_split_schedules_90_unique_jobs():
    split = json.loads(study.SPLITS.read_text(encoding="utf-8"))
    jobs = list(study.fold_jobs(split))
    assert len({job[0] for job in jobs}) == 90
    counts = defaultdict(int)
    for _, seed, _, protocol, source, target, fold in jobs:
        counts[seed, protocol] += 1
        assert not set(fold["test_recordings"]) & set(fold["train_recordings"])
        assert source is None or source != target
    assert set(counts.values()) == {10}


def test_cpu_score_locked_alphas_from_90_archives(tmp_path):
    # Synthetic full-coverage fixture. Each exercise is present in every subject;
    # one angle is chosen so clamping the full residual early alters alpha=0.5.
    videos = []
    bundle = {}
    for subject in range(10):
        for exercise in range(1, 7):
            index = len(videos)
            video = f"v{index}"
            videos.append({"video_id": video, "exercise_id": exercise, "person_id": str(subject)})
            count = 18 if index < 52 else 17
            raw = np.broadcast_to([160, 160, 122, 122, 175, 175, 160, 160, 10], (count, 9)).astype(np.float32)
            residual = np.zeros_like(raw)
            residual[:, 2:4] = -145
            if exercise == 4:
                raw[:, 4:6] = 140
                residual[:, 8] = 30
            target = np.clip(raw + residual * 0.5, 0, 180)
            reps = [{"lo": i, "hi": i+1, "exercise_id": exercise, "subtype": "",
                     "correctness": i % 2, "mocap_erroneous": int(i == 0 and index < 15)}
                    for i in range(count)]
            for camera in study.CAMERAS:
                bundle[video, camera] = (
                    {"video_id": video, "camera": camera, "person_id": str(subject),
                     "raw": raw, "gt3d": target, "valid": np.ones(count, dtype=bool), "reps": reps},
                    residual,
                )
    folds = [{"test_subject": str(subject), "test_recordings": [v["video_id"] for v in videos
              if v["person_id"] == str(subject)]} for subject in range(10)]
    split = {"recordings": videos, "loso_folds": folds}
    manifest = {**study.EXPERIMENT, "split_sha256": "synthetic"}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name, _, _, _, _, target_camera, fold in study.fold_jobs(split):
        checkpoint = tmp_path / f"{name}.pt"
        checkpoint.write_bytes(name.encode())
        study._pack(tmp_path / f"{name}.npz", (bundle[k] for k in sorted(study._expected_views(fold, target_camera))),
                    study._digest(checkpoint))
    report = study.score_study(tmp_path, split, manifest)
    assert set(report["scores"]) == {"0.00", "0.50", "1.00"}
    for alpha, scores in report["scores"].items():
        assert set(scores) == {"loso", "cross_view", "c17_to_c18", "c18_to_c17"}
        for label, results in scores.items():
            metric = results["overall"]["cal"]["mae_deg"]["mean"]
            assert (metric == 0) == (alpha == "0.50")
            assert len(results["exercises"]) == 6
            counts = results["overall"]["confusion_by_seed"]["42"]["cal"]
            assert sum(counts["all"]) == (2144 if label in ("loso", "cross_view") else 1072)
            assert sum(counts["clean"]) == (2114 if label in ("loso", "cross_view") else 1057)
    candidate = study.score_raw_trunk(tmp_path, split, manifest)
    assert list(candidate["scores"]) == ["raw_trunk_for_rep_fsm"]
    assert candidate["residual_scales_by_angle_index"] == [0.5] * 8 + [0.0]
    for label, results in candidate["scores"]["raw_trunk_for_rep_fsm"].items():
        leg = results["exercises"]["4"]
        assert leg["cal"]["mae_deg"]["mean"] == pytest.approx(15 / 9)
        assert leg["cal"]["macro_f1_clean"]["mean"] == pytest.approx(leg["raw"]["macro_f1_clean"]["mean"])
        assert leg["cal"]["macro_f1_clean"]["mean"] > report["scores"]["0.50"][label]["exercises"]["4"]["cal"]["macro_f1_clean"]["mean"]
    first = next(study.fold_jobs(split))[0]
    (tmp_path / f"{first}.pt").write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        study.score_study(tmp_path, split, manifest)


def test_nb4_notebook_cells_use_fixed_study():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "04_tab3_calibrator_gpu.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        compile(cell, str(path), "exec")
    assert sum('"scripts/tab3_residual_study.py", "train"' in c for c in cells) == 1
    assert sum('"scripts/tab3_residual_study.py", "score"' in c for c in cells) == 1
