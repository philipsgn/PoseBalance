import json
import re

import numpy as np

from src.tab1_gait import PostureScreeningFSM, analyze_static_standing_photo


def make_pose(side=False, bend=False):
    coords = {
        "nose": (.50, .12), "left_ear": (.49, .16), "right_ear": (.51, .16),
        "left_shoulder": (.40, .30), "right_shoulder": (.60, .30),
        "left_hip": (.43, .55), "right_hip": (.57, .55),
        "left_knee": (.43, .78), "right_knee": (.57, .78),
        "left_ankle": (.43, .96), "right_ankle": (.57, .96),
    }
    if side:
        coords.update({"left_shoulder": (.50, .30), "right_shoulder": (.53, .30),
                       "left_hip": (.50, .55), "right_hip": (.52, .55),
                       "left_knee": ((.80 if bend else .50), .78), "right_knee": ((.82 if bend else .52), .78),
                       "left_ear": (.62, .26), "right_ear": (.64, .26)})
    return {"keypoints": [{"name": n, "x_norm": x, "y_norm": y, "confidence": .99} for n, (x, y) in coords.items()]}


def image():
    rng = np.random.default_rng(12)
    return rng.integers(30, 220, (240, 180, 3), dtype=np.uint8)


class MockExtractor:
    def __init__(self, pose): self.pose = pose
    def process_frame(self, image, frame_index=0, timestamp_ms=None): return self.pose
    def close(self): pass


def test_fsm_full_progression_head_roll_and_quality_rejection():
    im = image()
    fsm = PostureScreeningFSM()
    frontal = make_pose()
    # Head tilt does not affect Step 1 acceptance.
    frontal["keypoints"][0]["y_norm"] = .40
    for t in (0, 1.5, 3.0): result = fsm.step(frontal, im, timestamp=t)
    assert result["state"] == "STEP2_SIDE_90_HOLD"
    side = make_pose(side=True)
    fsm.step(side, im, timestamp=4.0)
    # A dark/rejected frame clears elapsed hold time.
    assert fsm.step(side, np.zeros_like(im), timestamp=6.0)["state"] == "STEP2_SIDE_90_HOLD"
    fsm.step(side, im, timestamp=6.1)
    assert fsm.step(side, im, timestamp=9.1)["state"] == "STEP3_SIDE_BEND_90"
    bent = make_pose(side=True, bend=True)
    fsm.step(bent, im, timestamp=10)
    assert fsm.step(bent, im, timestamp=13)["state"] == "READY_FOR_STEP4"
    assert [c["status"] for c in result["checkpoints"]] == ["PASS", "PENDING", "PENDING"]
    assert [c["status"] for c in fsm.step(bent, im, timestamp=14)["checkpoints"]] == ["PASS", "PASS", "PASS"]
    assert fsm.reset()["state"] == "IDLE"


def test_static_photo_front_rear_and_quality_rejections():
    im = image()
    for mode in ("static_photo_front", "static_photo_rear"):
        result = analyze_static_standing_photo(im, mode, MockExtractor(make_pose()))
        assert result["accepted"]
        assert result["posture_output"]["input_mode"] == mode
    for bad in (np.zeros_like(im), np.full_like(im, 90)):
        result = analyze_static_standing_photo(bad, "static_photo_rear", MockExtractor(make_pose()))
        assert not result["accepted"]
        assert result["user_prompt_vi"].startswith("Hãy chụp lại:")
    result = analyze_static_standing_photo(im, "static_photo_front", MockExtractor(None))
    assert not result["accepted"]


def test_static_posture_contract_units_and_schema():
    result = analyze_static_standing_photo(image(), "static_photo_rear", MockExtractor(make_pose()))
    serialized = json.dumps(result["posture_output"], ensure_ascii=False)
    assert result["posture_output"]["schema"] == "StaticPostureOutput"
    assert result["posture_output"]["shd_norm"]["unit"] == "normalized_ratio"
    assert result["posture_output"]["phd_norm"]["unit"] == "normalized_ratio"
    assert result["posture_output"]["trunk_tilt"]["unit"] == "degrees"
    assert not re.search(r'"unit"\s*:\s*"(?:cm|mm)"', serialized, re.I)
    assert "cm" not in serialized.lower() and "mm" not in serialized.lower()
