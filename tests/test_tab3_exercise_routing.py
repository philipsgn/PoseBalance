from scripts.tab3_exercise_routing import SEEDS, cross_fit, route_for_exercise


def sample(person):
    return [{"person": person, "job": f"g1_source_s{seed}", "seed": seed, "camera": camera,
             "exercise_id": 1, "correctness": truth, "mocap_erroneous": 0,
             "raw": 1 - truth, "parent": 1 - truth, "augmented": truth}
            for seed in SEEDS for camera in ("c17", "c18") for truth in (0, 1)]


def test_route_requires_clean_class_support_and_improvement_in_both_views():
    rows = sample("4")
    assert route_for_exercise(rows) == "augmented"
    for r in rows:
        if r["camera"] == "c17":
            r["mocap_erroneous"] = r["correctness"]
    assert route_for_exercise(rows) == "raw"
    for r in rows:
        if r["camera"] == "c17":
            r["mocap_erroneous"] = 0
            r["augmented"] = r["raw"]
    assert route_for_exercise(rows) == "raw"


def test_cross_fit_keeps_outer_and_current_subject_out_of_selection():
    rows = sample("1") + sample("4") + sample("7")
    for r in rows:
        if r["person"] == "4":
            r["augmented"] = r["raw"]
    plan = {"outer_fold_mapping": [{"outer_test_subject": "1", "inner_validation_subjects": ["4", "7"]}]}
    predicted, report = cross_fit(rows, plan)
    assert {r["person"] for r in predicted} == {"4", "7"}
    assert report["1"]["routes_by_inner_subject"]["4"]["selection_subjects"] == ["7"]
    assert report["1"]["routes_by_inner_subject"]["4"]["routes"][1] == "augmented"
    assert report["1"]["routes_by_inner_subject"]["7"]["routes"][1] == "raw"
