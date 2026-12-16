import json
import os
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core_vision import (
    COCO17_NAMES,
    ConfidenceWeightedPoseFilter,
    compute_angle_deg,
    compute_static_posture_metrics,
    map_mediapipe_to_coco17,
    normalized_height_diff,
)


def make_synthetic_mp33(
    shoulder_y_shift: float = 0.0,
    hip_y_shift: float = 0.0,
    noise: np.ndarray | None = None,
    confidence: float = 0.95,
):
    pts = [(0.5, 0.5, 0.9) for _ in range(33)]
    pts[0] = (0.5, 0.15, confidence)     # nose
    pts[2] = (0.48, 0.13, confidence)    # left_eye
    pts[5] = (0.52, 0.13, confidence)    # right_eye
    pts[7] = (0.45, 0.14, confidence)    # left_ear
    pts[8] = (0.55, 0.14, confidence)    # right_ear
    pts[11] = (0.40, 0.28 + shoulder_y_shift, confidence)  # left_shoulder
    pts[12] = (0.60, 0.28, confidence)                     # right_shoulder
    pts[13] = (0.35, 0.42, confidence)   # left_elbow
    pts[14] = (0.65, 0.42, confidence)   # right_elbow
    pts[15] = (0.34, 0.54, confidence)   # left_wrist
    pts[16] = (0.66, 0.54, confidence)   # right_wrist
    pts[23] = (0.43, 0.58 + hip_y_shift, confidence)       # left_hip
    pts[24] = (0.57, 0.58, confidence)                     # right_hip
    pts[25] = (0.43, 0.78, confidence)   # left_knee
    pts[26] = (0.57, 0.78, confidence)   # right_knee
    pts[27] = (0.43, 0.94, confidence)   # left_ankle
    pts[28] = (0.57, 0.94, confidence)   # right_ankle

    if noise is not None:
        pts = [
            (x + float(noise[i, 0]), y + float(noise[i, 1]), c)
            for i, (x, y, c) in enumerate(pts)
        ]
    return pts


class TestCoreVision(unittest.TestCase):
    def test_coco17_mapping_schema_and_order(self):
        mp33 = make_synthetic_mp33()
        frame = map_mediapipe_to_coco17(mp33, frame_index=10, timestamp_ms=333.3, latency_ms=12.4)
        self.assertEqual(frame["schema"], "PoseFrameCOCO17")
        self.assertEqual(frame["frame_index"], 10)
        self.assertEqual(len(frame["keypoints"]), 17)
        names = [kp["name"] for kp in frame["keypoints"]]
        self.assertEqual(tuple(names), COCO17_NAMES)
        self.assertAlmostEqual(frame["keypoints"][5]["x_norm"], 0.40, places=5)

    def test_one_euro_confidence_filter_reduces_jitter(self):
        rng = np.random.default_rng(42)
        pose_filter = ConfidenceWeightedPoseFilter(min_cutoff=1.0, beta=0.005)
        raw_sh_x = []
        filt_sh_x = []
        for idx in range(120):
            base_x = 0.40 + 0.01 * np.sin(idx * 0.05)
            noisy = rng.normal(0.0, 0.015, size=(33, 2))
            mp33 = make_synthetic_mp33(noise=noisy, confidence=0.35)
            mp33[11] = (base_x + float(noisy[11, 0]), mp33[11][1], 0.35)
            frame = map_mediapipe_to_coco17(mp33, frame_index=idx, timestamp_ms=idx * 33.33)
            smoothed = pose_filter.filter_pose_frame(frame)
            raw_sh_x.append(frame["keypoints"][5]["x_norm"] - base_x)
            filt_sh_x.append(smoothed["keypoints"][5]["x_norm"] - base_x)
            self.assertEqual(smoothed["filter_mode"], "one_euro_confidence_weighted")

        raw_std = float(np.std(raw_sh_x[10:]))
        filt_std = float(np.std(filt_sh_x[10:]))
        jitter_reduction = (1.0 - filt_std / raw_std) * 100.0
        self.assertGreater(jitter_reduction, 30.0)

    def test_geometry_units_and_angles(self):
        self.assertAlmostEqual(compute_angle_deg((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)), 90.0, places=4)
        self.assertAlmostEqual(compute_angle_deg((0.0, 0.0), (0.0, 1.0), (0.0, 2.0)), 180.0, places=4)
        self.assertAlmostEqual(normalized_height_diff(0.32, 0.28, 0.40), 0.10, places=6)
        with self.assertRaises(ValueError):
            normalized_height_diff(0.32, 0.28, 0.0)

        frame = map_mediapipe_to_coco17(make_synthetic_mp33(shoulder_y_shift=0.03, hip_y_shift=0.015))
        posture = compute_static_posture_metrics(frame, input_mode="static_photo_rear")
        self.assertEqual(posture["schema"], "StaticPostureOutput")
        self.assertEqual(posture["shd_norm"]["unit"], "normalized_ratio")
        self.assertEqual(posture["phd_norm"]["unit"], "normalized_ratio")
        self.assertEqual(posture["trunk_tilt"]["unit"], "degrees")
        serialized = json.dumps(posture).lower()
        self.assertNotIn('"cm"', serialized)
        self.assertNotIn('"mm"', serialized)

    def test_core_vision_cpu_overhead_under_5ms(self):
        pose_filter = ConfidenceWeightedPoseFilter()
        mp33 = make_synthetic_mp33()
        t0 = time.perf_counter()
        n_frames = 200
        for idx in range(n_frames):
            frame = map_mediapipe_to_coco17(mp33, frame_index=idx, timestamp_ms=idx * 33.33)
            smoothed = pose_filter.filter_pose_frame(frame)
            compute_static_posture_metrics(smoothed)
        per_frame_ms = (time.perf_counter() - t0) * 1000.0 / n_frames
        self.assertLess(per_frame_ms, 5.0)



from src.core_vision import PersonTracker, landmarks_to_bbox, MediaPipeTasksRunner, PoseFrameCOCO17

class TestPersonTracker(unittest.TestCase):
    def test_selects_largest_central_box(self):
        tracker = PersonTracker()
        boxes = [(0.02, 0.1, 0.34, 0.9), (0.30, 0.08, 0.72, 0.94), (0.76, 0.1, 0.98, 0.8)]
        self.assertEqual(tracker.select(boxes), 1)

    def test_temporal_iou_association_and_reset(self):
        tracker = PersonTracker(iou_threshold=0.1)
        first = [(0.30, 0.1, 0.62, 0.9), (0.60, 0.1, 0.98, 0.95)]
        self.assertEqual(tracker.select(first), 1)
        moved = [(0.55, 0.1, 0.95, 0.92), (0.05, 0.1, 0.5, 0.98)]
        self.assertEqual(tracker.select(moved), 0)
        self.assertIsNotNone(tracker.previous_box)
        tracker.reset()
        self.assertIsNone(tracker.previous_box)
        self.assertEqual(tracker.select(moved), 1)

    def test_landmarks_to_bbox_normalized_and_empty(self):
        self.assertEqual(landmarks_to_bbox([{"x": .2, "y": .3}, {"x": .8, "y": .9}], padding=0), (.2, .3, .8, .9))
        self.assertIsNone(landmarks_to_bbox([]))

class TestMediaPipeTasksRunner(unittest.TestCase):
    MODEL = os.path.join(ROOT, "models", "mediapipe", "pose_landmarker_full.task")

    def test_image_mode_and_context_cleanup(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        with MediaPipeTasksRunner(self.MODEL, running_mode="IMAGE") as runner:
            result = runner.process_image(image)
            if result is not None:
                self.assertEqual(result["schema"], "PoseFrameCOCO17")
                self.assertEqual(len(result["keypoints"]), 17)
        self.assertTrue(runner._closed)
        with self.assertRaises(RuntimeError):
            runner.process_image(image)

    def test_video_mode_and_close(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        runner = MediaPipeTasksRunner(self.MODEL, running_mode="VIDEO")
        try:
            first = runner.process_video(image, frame_index=0, timestamp_ms=0)
            second = runner.process_video(image, frame_index=1, timestamp_ms=34)
            for result in (first, second):
                if result is not None:
                    self.assertEqual(result["schema"], "PoseFrameCOCO17")
                    self.assertEqual(len(result["keypoints"]), 17)
        finally:
            runner.close()
        self.assertTrue(runner._closed)

    def test_video_ignores_stale_timestamps_and_can_continue(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        with MediaPipeTasksRunner(self.MODEL, running_mode="VIDEO") as runner:
            runner.process_video(image, 0, 33)
            for stale in (float("nan"), -1, 12, 33.1):
                self.assertIsNone(runner.process_video(image, 1, stale))
            self.assertEqual(runner._last_video_timestamp_ms, 33)
            runner.process_video(image, 2, 66)
            self.assertEqual(runner._last_video_timestamp_ms, 66)

    def test_explicit_cpu_budget_keeps_two_pose_full_options(self):
        from mediapipe.tasks.python.vision import PoseLandmarker

        with patch.object(PoseLandmarker, "create_from_options") as create:
            with MediaPipeTasksRunner(self.MODEL, num_poses=2, cpu_threads=2):
                options = create.call_args.args[0]
                native = options.base_options.to_ctypes()
                self.assertEqual(native.cpu_num_threads, 2)
                self.assertTrue(native.cpu_use_xnnpack)
                self.assertEqual(options.num_poses, 2)
                self.assertEqual(options.base_options.model_asset_path, self.MODEL)



class TestPoseFrameContract(unittest.TestCase):
    def test_to_dict(self):
        frame = PoseFrameCOCO17({"schema": "PoseFrameCOCO17", "keypoints": []})
        self.assertEqual(frame.to_dict(), dict(frame))


from src.core_vision import RTMPoseOnnxRunner, PoseExtractorProtocol

class _FakeInput:
    def __init__(self): self.name="input"; self.shape=[1,3,256,192]
class _FakeSession:
    closed=False
    def __init__(self,*args,**kwargs): self.closed=False
    def get_inputs(self): return [_FakeInput()]
    def run(self,_,feed):
        x=np.zeros((1,17,384),dtype=np.float32); y=np.zeros((1,17,512),dtype=np.float32)
        x[:,:,40]=1.0; y[:,:,60]=1.0
        return [x,y]
    def close(self): self.closed=True

class TestRTMPoseRunner(unittest.TestCase):
    def runner(self): return RTMPoseOnnxRunner("dummy.onnx",enable_filter=False,inference_session_cls=_FakeSession)
    def test_simcc_argmax_accuracy(self):
        x=np.zeros((1,17,400)); y=np.zeros((1,17,600)); x[:,:,14]=5; y[:,:,22]=8
        xy,conf=RTMPoseOnnxRunner.decode_simcc(x,y,200,300,2)
        np.testing.assert_allclose(xy,[ [7,11] ]*17); np.testing.assert_allclose(conf, np.sqrt(40))
    def test_protocol_and_pose_contract(self):
        with self.runner() as runner:
            self.assertIsInstance(runner,PoseExtractorProtocol)
            frame=runner.process_frame(np.zeros((256,256,3),dtype=np.uint8),4,100.0)
            self.assertIsInstance(frame,PoseFrameCOCO17); self.assertEqual(frame["schema"],"PoseFrameCOCO17")
            self.assertEqual(frame["extractor_backend"],"rtmpose_onnx"); self.assertEqual(len(frame["keypoints"]),17)
            self.assertEqual(frame["keypoints"][0]["name"],"nose")
        self.assertTrue(runner._closed)
        with self.assertRaises(RuntimeError): runner.process_frame(np.zeros((20,20,3),dtype=np.uint8))
    def test_close_releases_sessions(self):
        runner=self.runner(); pose_session=runner._pose; runner.close(); runner.close()
        self.assertTrue(pose_session.closed); self.assertTrue(runner._closed)

    def test_detector_stride_k5_and_label_filtering(self):
        calls = {"det": 0}
        class _DetInput:
            name = "input"; shape = [1, 3, 416, 416]
        class _DetSession:
            def __init__(self, *args, **kwargs): pass
            def get_inputs(self): return [_DetInput()]
            def run(self, _, feed):
                calls["det"] += 1
                # Box 0 is non-person (label=2), Box 1 is person (label=0).
                dets = np.array([[[10, 10, 80, 80, 0.99], [40, 20, 180, 240, 0.91]]], dtype=np.float32)
                labels = np.array([[2, 0]], dtype=np.int64)
                return [dets, labels]
            def close(self): pass

        runner = RTMPoseOnnxRunner(
            "dummy_pose.onnx",
            detector_model_path="dummy_det.onnx",
            detect_every_k=5,
            enable_filter=False,
            inference_session_cls=lambda path, **kw: _DetSession() if "det" in path else _FakeSession(),
        )
        try:
            img = np.zeros((256, 256, 3), dtype=np.uint8)
            for idx in range(6):
                frame = runner.process_frame(img, frame_index=idx)
                self.assertIsNotNone(frame)
                self.assertEqual(len(frame["keypoints"]), 17)
            self.assertEqual(calls["det"], 2)  # Ran on frame 0 and frame 5 only
        finally:
            runner.close()

    def test_real_openmmlab_onnx_models_if_present(self):
        det = os.path.join(ROOT, "models", "rtmpose", "det_yolox_tiny.onnx")
        pose = os.path.join(ROOT, "models", "rtmpose", "pose_rtmpose_t.onnx")
        if not (os.path.isfile(det) and os.path.isfile(pose)):
            self.skipTest("RTMPose weights not downloaded")
        with RTMPoseOnnxRunner(pose, det, detect_every_k=1) as runner:
            out = runner.process_frame(np.full((360, 640, 3), 120, dtype=np.uint8), frame_index=0)
            self.assertTrue(out is None or out["schema"] == "PoseFrameCOCO17")
