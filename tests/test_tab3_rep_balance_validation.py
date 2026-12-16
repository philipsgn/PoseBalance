import numpy as np
import pytest

from scripts.tab3_rep_balance_validation import balance_recordings


def recording(weights, intervals, exercise=1):
    return {"lw": np.asarray(weights, dtype=np.float32), "reps": [
        {"lo": lo, "hi": hi, "exercise_id": exercise, "mocap_erroneous": bad}
        for lo, hi, bad in intervals
    ]}


def test_balance_matches_overlap_and_preserves_mass_and_mask():
    rec = recording([1, 1, 1, 1, 1, 0, 0], [(0, 2, False), (1, 5, False), (5, 7, True)])
    other = recording([1, 1], [(0, 2, False)], exercise=2)
    weights, audit = balance_recordings([rec, other])
    before = np.array([1.5, 1.125, .75, .75, .75, 0, 0])
    np.testing.assert_allclose(weights[:7], before * (5 / before.sum()))
    np.testing.assert_array_equal(weights[7:], [1, 1])
    np.testing.assert_array_equal(rec["lw"], [1, 1, 1, 1, 1, 0, 0])
    assert audit["1"]["mass_after"] == pytest.approx(5)
    assert audit["2"]["mass_after"] == pytest.approx(2)


def test_factor_cap_applies_before_normalizing():
    rec = recording([1] * 19, [(0, 1, False), (1, 10, False), (10, 19, False)])
    weights, audit = balance_recordings([rec])
    assert weights[0] / weights[1] == pytest.approx(2)
    assert audit["1"]["clipped_fraction"] == pytest.approx(1/3)


def test_rejects_any_training_weight_in_bad_rep():
    rec = recording([1, 1], [(0, 2, False), (1, 2, True)])
    with pytest.raises(ValueError, match="Erroneous rep"):
        balance_recordings([rec])
