import json

import numpy as np
import pytest

from scripts.tab3_lunge_validation import GROUPS, fit_jobs, rep_predictions
from scripts.train_tab3_cloud import SPLITS
from src.tab3_coach.exercise_fsm import evaluate_rep_correctness


def test_only_lunge_extension_uses_raw_knees():
    raw = np.full((2, 9), 100, dtype=np.float32)
    raw[:, 8] = 10
    raw[:, 6:8] = [[95, 115], [145, 120]]
    residual = np.zeros_like(raw)
    residual[1, 6] = -20
    rep = {"exercise_id": 5, "subtype": ""}
    assert rep_predictions(raw, residual, rep) == {"raw": 1, "parent": 0, "raw_knee": 1}
    residual[0, 6] = 30
    assert rep_predictions(raw, residual, rep) == {"raw": 1, "parent": 0, "raw_knee": 0}
    rep["exercise_id"] = 4
    result = rep_predictions(raw, residual, rep)
    assert result["raw_knee"] == result["parent"]
    with pytest.raises(ValueError, match="Leg Lunge"):
        evaluate_rep_correctness(5, raw, lunge_extension_knees=raw[:, 6])


def test_exactly_eighteen_grouped_fits_and_outer_exclusions():
    split = json.loads(SPLITS.read_text(encoding="utf-8"))
    recordings = {r["video_id"]: str(r["person_id"]) for r in split["recordings"]}
    jobs = list(fit_jobs(recordings))
    assert len({job[0] for job in jobs}) == 18
    for _, group, src, dst, _, train, validation in jobs:
        assert src != dst
        assert {recordings[v] for v in train}.isdisjoint(group)
        assert {recordings[v] for v in validation} == set(group)
        for outer in group:
            inner = {recordings[v] for v in validation if recordings[v] != outer}
            assert inner == set(group) - {outer}
    assert len(set().union(*map(set, GROUPS))) == 10
