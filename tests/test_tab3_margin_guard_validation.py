import numpy as np

from scripts.tab3_margin_guard_validation import SEEDS, raw_margin, select_guard


def test_margin_uses_weakest_check_and_subtype():
    angles = np.array([[180, 149, 140, 125, 150, 150, 150, 150, 10]], dtype=np.float32)
    assert raw_margin(1, angles, "right arm") == 1
    assert raw_margin(1, angles, "left arm") == 6
    angles[:, 1] = 146
    assert raw_margin(1, angles, "right arm") == -2
    angles[:, 1] = 148
    assert raw_margin(1, angles, "right arm") == 0


def selection_rows():
    return [{"camera": camera, "seed": seed, "correctness": truth, "mocap_erroneous": 0,
             "raw": 0, "guard_3": truth, "guard_6": 0}
            for camera in ("c17", "c18") for seed in SEEDS for truth in (0, 1)]


def test_select_guard_requires_improvement_without_directional_loss():
    rows = selection_rows()
    assert select_guard(rows) == "guard_3"
    for row in rows:
        if row["camera"] == "c18":
            row["guard_3"] = 1 - row["correctness"]
    assert select_guard(rows) == "raw"


def test_tied_cutoffs_and_missing_clean_class_keep_raw():
    rows = selection_rows()
    for row in rows:
        row["guard_6"] = row["guard_3"]
    assert select_guard(rows) == "raw"
    for row in rows:
        row["guard_6"] = 0
        row["mocap_erroneous"] = row["camera"] == "c18" and row["correctness"] == 1
    assert select_guard(rows) == "raw"
