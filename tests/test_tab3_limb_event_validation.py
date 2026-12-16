import numpy as np
import pytest

from scripts.tab3_limb_event_validation import event_indices, event_weights


def test_event_weights_preserve_mask_rep_edges_and_do_not_compound():
    weights = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0], dtype=np.float32)
    angles = np.full((len(weights), 9), 120, dtype=np.float32)
    angles[2, 6] = 60
    angles[4, 7] = 170
    reps = [
        {"lo": 1, "hi": 5, "exercise_id": 5, "subtype": "", "mocap_erroneous": 0},
        {"lo": 6, "hi": 9, "exercise_id": 5, "subtype": "", "mocap_erroneous": 1},
    ]
    result = event_weights({"lw": weights, "gt3d": angles, "reps": reps})
    np.testing.assert_array_equal(result, [0, 2, 2, 0, 2, 1, 0, 0, 0])
    np.testing.assert_array_equal(weights, [0, 1, 1, 0, 1, 1, 0, 0, 0])


def test_arm_abduction_active_side_and_median_tie():
    angles = np.full((4, 9), 120, dtype=np.float32)
    angles[:, 1] = [100, 120, 140, 160]
    angles[3, 3] = 170
    angles[2, 2] = 180
    assert event_indices(1, angles, "right arm") == (1, 3)


@pytest.mark.parametrize("exercise", [1, 2, 3, 4, 5, 6])
def test_tied_landmarks_choose_first_frame(exercise):
    assert set(event_indices(exercise, np.full((6, 9), 120, dtype=np.float32), "")) == {0}
