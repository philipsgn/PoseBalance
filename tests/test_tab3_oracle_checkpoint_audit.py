import numpy as np

from scripts.tab3_oracle_checkpoint_audit import common_frames, summarize


def test_common_frames_preserve_index_and_skip_bad_mocap_stream():
    gate_b = np.array([True, False, True, True, True])
    oracle = np.array([True, True, True, False])
    mocap = np.array([False, True, True])
    np.testing.assert_array_equal(common_frames(0, 5, gate_b, oracle), [0, 2])
    np.testing.assert_array_equal(common_frames(0, 5, gate_b, oracle, mocap), [2])


def test_clean_mocap_and_paired_checkpoint_failures():
    def prediction(checks):
        return {"label": int(all(checks)), "checks": checks}

    good = prediction([True, True, True])
    bad = prediction([True, False, True])
    rows = [
        {"mocap_erroneous": False, "correctness": 1, "gate_b": bad, "oracle_2d": good,
         "mocap": good, "raw": 0, "matched_frames": 2, "archived_valid_frames": 3},
        {"mocap_erroneous": True, "correctness": 0, "gate_b": bad, "oracle_2d": good,
         "mocap": None, "raw": 0, "matched_frames": 2, "archived_valid_frames": 2},
    ]
    report = summarize(rows, exercise=5)
    assert set(report["all"]["macro_f1"]) == {"gate_b", "oracle_2d"}
    assert report["clean"]["macro_f1"]["mocap"] == 0.5
    assert report["all"]["paired_reps"] == 2 and report["clean"]["paired_reps"] == 1
    assert report["clean"]["reps_with_frames_removed"] == 1
    check = report["clean"]["checkpoints"][1]
    assert check["failed_on_correct_reps"] == {"gate_b": 1, "oracle_2d": 0, "mocap": 0}
    assert check["paired_transitions_on_correct_reps"]["gate_b_to_oracle_2d"]["0_to_1"] == 1
