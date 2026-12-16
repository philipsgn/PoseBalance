import json
import re
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from src.core_vision.geometry_utils import compute_static_posture_metrics

from src.tab1_gait import PostureScreeningFSM, analyze_static_standing_photo


def make_pose(side=False, bend=False, rear=False):
    coords = {
        "nose": (.50, .12), "left_ear": (.49, .16), "right_ear": (.51, .16),
        "left_shoulder": (.40, .30), "right_shoulder": (.60, .30),
        "left_hip": (.43, .55), "right_hip": (.57, .55),
        "left_knee": (.43, .78), "right_knee": (.57, .78),
        "left_ankle": (.43, .92), "right_ankle": (.57, .92),
    }
    if side:
        coords.update({"left_shoulder": (.50, .30), "right_shoulder": (.53, .30),
                       "left_hip": (.50, .55), "right_hip": (.52, .55),
                       "left_knee": (.50, .78), "right_knee": (.52, .78),
                       "left_ear": (.62, .26), "right_ear": (.64, .26)})
    if bend:
        coords.update({"left_shoulder": (.27, .55), "right_shoulder": (.30, .55),
                       "left_ear": (.21, .49), "right_ear": (.23, .49), "nose": (.20, .54)})
    if not rear and not side:
        coords = {name: (1 - x, y) for name, (x, y) in coords.items()}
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
    for t in np.arange(0, 3.01, .25): result = fsm.step(frontal, im, timestamp=t)
    assert result["state"] == "STEP2_REAR_HOLD"
    assert result["completed_step"] == 1
    rear = make_pose(rear=True)
    assert fsm.step(rear, im, timestamp=4)["cooldown_remaining_s"] > 0
    assert fsm.step(frontal, im, timestamp=4.75)["hold_status"] == "ALIGN"
    fsm.step(rear, im, timestamp=5.00)
    assert fsm.step(rear, np.zeros_like(im), timestamp=5.25)["hold_elapsed_s"] == 0
    for t in np.arange(5.5, 8.51, .25):
        step2 = fsm.step(rear, im, timestamp=t)
    assert step2["completed_step"] == 2
    assert step2["posture_outputs"][1]["input_mode"] == "webcam_rear"
    for t in np.arange(10.25, 13.26, .25):
        step3 = fsm.step(make_pose(side=True), im, timestamp=t)
    assert step3["completed_step"] == 3
    bent = make_pose(side=True, bend=True)
    for t in np.arange(15, 18.01, .25):
        step4 = fsm.step(bent, im, timestamp=t)
    assert step4["completed_step"] == 4 and not step4["gait_ready"]
    assert step4["posture_outputs"][3]["side_forward_bend_angle_deg"] == 90.0
    assert not fsm.step(bent, im, timestamp=19)["gait_ready"]
    assert fsm.step(bent, im, timestamp=19.75)["gait_ready"]
    assert [c["status"] for c in step4["checkpoints"]] == ["PASS"] * 4
    assert fsm.reset()["state"] == "IDLE"


def test_hold_resets_on_cumulative_motion_gaps_and_framing_loss():
    fsm, im = PostureScreeningFSM(), image()
    pose = make_pose()
    assert fsm.step(pose, im, timestamp=0)["hold_elapsed_s"] == 0
    assert fsm.step(pose, im, timestamp=.25)["hold_elapsed_s"] == .25
    moved = make_pose()
    for kp in moved["keypoints"]:
        kp["x_norm"] += .04
    assert fsm.step(moved, im, timestamp=.5)["hold_status"] == "MOVING"
    assert fsm.step(moved, im, timestamp=.75)["hold_elapsed_s"] == 0
    assert fsm.step(moved, im, timestamp=4)["hold_elapsed_s"] == 0
    moved["keypoints"][-1]["confidence"] = .2
    result = fsm.step(moved, im, timestamp=4.25)
    assert not result["gate"]["accepted"] and result["hold_elapsed_s"] == 0
    assert fsm.step(pose, im, timestamp=4.5)["hold_elapsed_s"] == 0


def test_bend_accepts_occluded_far_side_but_requires_complete_visible_chain():
    fsm, im = PostureScreeningFSM(), image()
    for t in np.arange(0, 3.01, .25):
        fsm.step(make_pose(), im, timestamp=t)
    for t in np.arange(4.75, 7.76, .25):
        fsm.step(make_pose(rear=True), im, timestamp=t)
    for t in np.arange(9.5, 12.51, .25):
        fsm.step(make_pose(side=True), im, timestamp=t)
    bend = make_pose(side=True, bend=True)
    bend["keypoints"] = [kp for kp in bend["keypoints"] if not kp["name"].startswith("right_")]
    ankle = bend["keypoints"][-1]
    ankle["confidence"] = .2
    assert not fsm.step(bend, im, timestamp=14.25)["gate"]["accepted"]
    ankle["confidence"] = .99
    for t in np.arange(14.5, 17.51, .25):
        result = fsm.step(bend, im, timestamp=t)
    assert result["completed_step"] == 4
    assert result["measurement_side"] == "left"
    assert result["posture_outputs"][3]["side_forward_bend_angle_deg"] == 90.0


def walking_poses():
    frames = []
    for index in range(120):
        pose = make_pose()
        phase = np.sin(index * np.pi / 10)
        for point in pose["keypoints"]:
            point["x_norm"] += .20 * (index / 119 - .5)
            sign = 1 if point["name"].startswith("left") else -1
            if point["name"].endswith("ankle"):
                point["y_norm"] -= .08 * max(0, sign * phase)
            if point["name"].endswith("knee"):
                point["y_norm"] -= .05 * max(0, sign * phase)
        frames.append(pose)
    return frames


def test_motion_gate_rejects_idle_and_sway_but_accepts_alternating_steps():
    from src.tab1_gait.gait_motion_gate import has_walking_motion

    assert not has_walking_motion([make_pose()] * 120, (180, 240))
    sway = [make_pose() for _ in range(120)]
    for index, pose in enumerate(sway):
        for point in pose["keypoints"]:
            point["x_norm"] += .12 * np.sin(index * .12)
    assert not has_walking_motion(sway, (180, 240))
    assert has_walking_motion(walking_poses(), (180, 240))


def test_fsm_uses_temporal_median_instead_of_last_frame():
    fsm, im = PostureScreeningFSM(), image()
    for t in np.arange(0, 3, .25):
        fsm.step(make_pose(), im, timestamp=t)
    outlier = make_pose()
    next(k for k in outlier["keypoints"] if k["name"] == "left_shoulder")["y_norm"] += .015
    done = fsm.step(outlier, im, timestamp=3)
    assert done["measurement_frame"]["shd_norm"]["value"] > .05
    output = done["posture_outputs"][0]
    assert output["shd_norm"]["value"] == 0
    assert output["iqr"]["shd_norm"] == 0
    assert output["sample_frames"] == 13 and output["stability_ok"]


@pytest.mark.parametrize("angle, expected", [(69, False), (70.1, True), (114.9, True), (116, False)])
def test_bend_accepts_only_moderate_target(angle, expected):
    from src.tab1_gait.posture_fsm import PostureState

    fsm = PostureScreeningFSM()
    fsm.state = PostureState.STEP4_SIDE_BEND_90
    pose = make_pose(side=True, bend=True)
    dy = -.23 * .75 * np.tan(np.deg2rad(angle - 90))
    for point in pose["keypoints"]:
        if point["name"].endswith("shoulder"):
            point["y_norm"] += dy
    for t in np.arange(0, 3.01, .25):
        result = fsm.step(pose, image(), timestamp=t)
    assert ("completed_step" in result) is expected


@pytest.mark.parametrize("outcome", ["walk", "armed_skip", "direct_skip"])
def test_scan_socket_gates_idle_and_finishes_walk_or_skip(monkeypatch, tmp_path, outcome):
    from src.advisor.pdf_report import generate_vietnamese_pdf
    from src.advisor.storage import ProfileStore
    from web import routes_ws

    store = ProfileStore(tmp_path / "scan.sqlite")
    guest = store.create_guest_session()
    skip = outcome != "walk"
    should_arm = outcome != "direct_skip"
    samples = ([make_pose()] * 19 + [make_pose(rear=True)] * 19
               + [make_pose(side=True)] * 19 + [make_pose(side=True, bend=True)] * 19
               + walking_poses())
    arm_frame = len(samples)
    if should_arm:
        samples += [make_pose()] * 120
    if not skip:
        samples += [None] + walking_poses()
    index = -2
    armed = False
    responses = []
    model_calls = []

    class Runner:
        def process_frame(self, frame, frame_index, timestamp_ms):
            sample = samples[frame_index]
            return None if sample is None else {**sample, "timestamp_ms": timestamp_ms}

    class Model:
        def predict_clip(self, frames, *, image_size):
            model_calls.append(len(frames))
            assert all(frame is not None for frame in frames)
            return {"predicted_class": "Neutral"}

    class Socket:
        app = SimpleNamespace(state=SimpleNamespace(registry=SimpleNamespace(
            video_pose_factory=Runner, get_gait_model=Model, store=store)))

        async def accept(self):
            pass

        async def receive(self):
            nonlocal index, armed
            index += 1
            if index == -1:
                return {"text": json.dumps({
                    "type": "config", "session_token": guest["session_token"], "debug_timing": skip,
                })}
            if should_arm and not armed and index == arm_frame:
                armed = True
                index -= 1
                return {"text": json.dumps({"type": "start_gait"})}
            if index == len(samples) and skip:
                return {"text": json.dumps({"type": "skip_gait"})}
            if index >= len(samples):
                return {"type": "websocket.disconnect"}
            return {"bytes": b"fixture"}

        async def send_json(self, response):
            responses.append(response)

    im = image()
    monkeypatch.setattr(routes_ws, "_decode_jpeg_bytes", lambda raw: im)
    monkeypatch.setattr(routes_ws, "perf_counter_ns", lambda: (index + 1) * 250_000_000)
    asyncio.run(routes_ws.ws_tab1_posture(Socket()))
    captured = [m for m in responses if m["type"] == "tab1_frame"]
    assert [(i, m["fsm"]["completed_step"]) for i, m in enumerate(captured)
            if "completed_step" in m["fsm"]] == [(12, 1), (31, 2), (50, 3), (69, 4)]
    waiting = captured[arm_frame - 1]
    assert waiting["gait_motion_status"] == "WAITING_FOR_START"
    assert waiting["gait_buffer_frames"] == 0
    assert waiting["gait_result"] is None
    if should_arm:
        stationary = captured[arm_frame + 119]
        assert stationary["gait_motion_status"] == "NO_WALKING_MOTION"
        assert stationary["gait_result"] is None
        if skip:
            assert set(stationary["stage_ms"]) == {"decode", "pose", "rules"}
        else:
            assert "stage_ms" not in stationary
    final = responses[-1]
    assert final["saved"]["profile_id"] == guest["profile_id"]
    profile = store.get_profile_bundle(guest["profile_id"])["profile"]
    if skip:
        assert model_calls == []
        assert not any(m["gait_evidence_frame"] for m in captured)
        assert final["gait_result"] == {"gait_status": "SKIPPED_SPACE", "predicted_class": None}
        assert profile["tab1_screening"]["gait_class"] is None
        assert profile["tab1_screening"]["gait_status"] == "SKIPPED_SPACE"
        assert profile["tab1_screening"]["side_forward_bend_deg"] == 90.0
        pdf = generate_vietnamese_pdf(profile, output_path=tmp_path / "skip.pdf")
        assert pdf.read_bytes().startswith(b"%PDF")
    else:
        assert model_calls == [120]
        assert final["gait_evidence_frame"]
        assert profile["tab1_screening"]["gait_class"] == "Neutral"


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


def test_static_posture_angles_are_consistent_across_image_aspect_ratios():
    portrait = make_pose(side=True, bend=True)
    landscape = {"keypoints": [{**k, "x_norm": k["x_norm"] / 3} for k in portrait["keypoints"]]}
    a = compute_static_posture_metrics(portrait, image_size=(180, 360))
    b = compute_static_posture_metrics(landscape, image_size=(540, 360))
    for name in ("craniovertebral_angle_deg", "side_forward_bend_angle_deg", "trunk_tilt", "shd_norm", "phd_norm"):
        assert a[name] == b[name]
