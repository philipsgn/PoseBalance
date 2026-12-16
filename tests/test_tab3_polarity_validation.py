from scripts.tab3_polarity_validation import SEEDS, allow_one_way, select_polarity


def samples(cleanup_camera=None):
    rows = []
    for seed in SEEDS:
        for camera in ("c17", "c18"):
            cases = [(0, 0, 0), (1, 0, 1), (1, 1, 0)]
            if camera == cleanup_camera:
                cases.append((0, 0, 1))
                cases[1] = (1, 1, 1)
            for truth, raw, offset in cases:
                rows.append({"camera": camera, "seed": seed, "correctness": truth,
                             "mocap_erroneous": 0, "raw": raw, **allow_one_way(raw, offset)})
    return rows


def test_flip_direction_and_selection():
    assert allow_one_way(0, 1) == {"promote_only": 1, "demote_only": 0}
    assert allow_one_way(1, 0) == {"promote_only": 1, "demote_only": 0}
    assert select_polarity(samples()) == "promote_only"
    assert select_polarity(samples(cleanup_camera="c18")) == "raw"


def test_missing_clean_class_or_exact_tie_keeps_raw():
    rows = samples()
    for row in rows:
        row["mocap_erroneous"] = row["camera"] == "c18" and row["correctness"] == 1
    assert select_polarity(rows) == "raw"
    tie = [{"camera": camera, "seed": seed, "correctness": truth, "mocap_erroneous": 0,
            "raw": raw, **allow_one_way(raw, truth)}
           for camera in ("c17", "c18") for seed in SEEDS for truth in (0, 1) for raw in (0, 1)]
    assert select_polarity(tie) == "raw"
