import math
import pytest
from scripts.analyze_branch5c_repeatability import agreement, latency, repeatability


def test_three_by_five():
    z = repeatability({i: [i+j for j in range(5)] for i in (1, 2, 3)})
    assert z["df"] == 12
    assert z["sem"] == pytest.approx(math.sqrt(2.5))
    assert z["mdc95"] == pytest.approx(1.96*math.sqrt(5))
    assert z["icc31_descriptive"] == pytest.approx(1)
    assert z["ba_scan2_minus_scan1"]["limits95"] == [1, 1]
    assert z["people"][1]["iqr"] == 2
    assert z["people"][1]["median"] == 3
    assert agreement([-1, 0, 1])["limits95"] == [-1.96, 1.96]


def test_unbalanced_and_degenerate():
    z = repeatability({"A": [1, 3], "B": [0, 1, 2]})
    assert z["sem"] == pytest.approx(math.sqrt(1.5))
    assert z["icc31_descriptive"] is None
    assert repeatability({"A": [1, 1], "B": [1, 1]})["icc31_descriptive"] is None


def frame(x):
    return dict(server_ms=x, capture_to_paint_proxy_ms=88, full_path="1",
                accepted="1", tab="1", model="Full")


@pytest.mark.parametrize("xs,ok", [([34], True), ([35], False), ([30,40], False),
                                   ([25]*19+[45,45], False), ([0,36,36], False)])
def test_strict_server_gate(xs, ok):
    rows = list(map(frame, xs))
    z = latency(rows, False)["1Full"]
    assert z["gate_pass"] is ok
    assert z["observe_lite_once"] is not ok
    assert not latency(rows, True)["1Full"]["observe_lite_once"]
    assert latency(rows, True)["1Full"]["gate_pass"] is None


def test_no_full_path_or_invalid_data():
    assert latency([dict(frame(50), full_path="0")], False)["1Full"]["gate_pass"] is None
    assert not latency([dict(frame(70), model="Lite")], False)["1Lite"]["observe_lite_once"]
    for value in ("NaN", "inf", -1):
        with pytest.raises(ValueError):
            latency([frame(value)], False)
