import numpy as np
import pytest

from src.tab3_coach.ft1_checkpoint_onnx import Ft1CheckpointOnnx, score_ft1_rep


@pytest.mark.parametrize(("exercise", "pixel", "integrated", "failed"), [
    (2, [[60, 60, 150, 125, 0, 0, 0, 0, 0], [155, 155, 150, 125, 0, 0, 0, 0, 0]],
     [[60, 60, 150, 139, 0, 0, 0, 0, 0], [155, 155, 150, 139, 0, 0, 0, 0, 0]], 3),
    (5, [[0, 0, 0, 0, 0, 0, 105, 150, 0]], [[0, 0, 0, 0, 0, 0, 95, 150, 0]], 1),
    (6, [[0, 0, 0, 0, 0, 0, 70, 95, 0]], [[0, 0, 0, 0, 0, 0, 75, 90, 0]], 2),
])
def test_only_frozen_checkpoint_uses_pixel_stream(exercise, pixel, integrated, failed):
    result = score_ft1_rep(exercise, pixel, integrated)
    assert result["correct"] == 0
    assert [check["number"] for check in result["failed_checkpoints"]] == [failed]
    assert score_ft1_rep(exercise, pixel, integrated, valid=[False] * len(pixel)) is None


def test_stream_keeps_causal_history_zeroes_invalid_confidence_and_resets():
    class Geometry:
        def run(self, outputs, feed):
            assert outputs == ["angles_deg"]
            assert np.array_equal(feed["dimensions"], [[1080, 1920]])
            return [np.full((1, 9), 90, dtype=np.float32)]

    class Residual:
        def __init__(self):
            self.fed = []

        def run(self, outputs, feed):
            assert outputs == ["residual_deg"]
            self.fed.append(feed["input"])
            return [np.full((1, 9), 10, dtype=np.float32)]

    residual = Residual()
    stream = Ft1CheckpointOnnx(Geometry(), residual, 6, (1080, 1920))
    pose = np.ones((17, 3), dtype=np.float32)
    pixel, calibrated = stream.step(pose)
    assert np.array_equal(pixel, np.full(9, 90))
    assert np.array_equal(calibrated, [95] * 8 + [90])
    stream.step(pose, valid=False)
    assert np.array_equal(residual.fed[-1][0, -1, 9:18], np.zeros(9))
    assert np.array_equal(residual.fed[-1][0, -2, 9:18], np.ones(9))
    stream.reset()
    stream.step(pose)
    assert np.array_equal(residual.fed[0], residual.fed[-1])

