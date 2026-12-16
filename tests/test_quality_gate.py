import glob
import json
import os
import unittest
import cv2
import numpy as np
from src.core_vision import COCO17_NAMES, QualityGate


def _pose_frame(clipped=False):
    coords = {
        "left_shoulder": (.35, .28), "right_shoulder": (.65, .28),
        "left_hip": (.42, .55), "right_hip": (.58, .55),
        "left_knee": (.42, .73), "right_knee": (.58, .73),
        "left_ankle": (.42, .92), "right_ankle": (.58, .92),
    }
    points = []
    for idx, name in enumerate(COCO17_NAMES):
        x, y = coords.get(name, (.5, .15 + idx * .01))
        if clipped and name == "left_ankle":
            y = .995
        points.append({"id": idx, "name": name, "x_norm": x, "y_norm": y, "confidence": .95})
    return {"schema": "PoseFrameCOCO17", "keypoints": points}


def _texture(level=120, seed=1):
    rng = np.random.default_rng(seed)
    return np.clip(level + rng.normal(0, 35, (128, 128)), 0, 255).astype(np.uint8)


class TestQualityGate(unittest.TestCase):
    def setUp(self):
        self.gate = QualityGate()

    def test_full_scan_image_statistics_match_original_float64_path(self):
        for image in (_texture(), _texture(32), _texture(240), cv2.GaussianBlur(_texture(), (25, 25), 0)):
            reference_blur = float(cv2.Laplacian(image, cv2.CV_64F).var())
            for threshold in (20.0, reference_blur):
                with self.subTest(threshold=threshold, luma=float(image.mean())):
                    result = QualityGate(blur_threshold=threshold).evaluate(image, _pose_frame(), full_scan=True)
                    self.assertAlmostEqual(result.blur_laplacian_var, reference_blur, places=4)
                    self.assertAlmostEqual(result.mean_luma, image.mean(), places=4)
                    self.assertEqual("BLURRY_IMAGE" in result.rejection_reasons, reference_blur < threshold)

    def test_full_scan_requires_centered_full_body_and_every_core_joint(self):
        def reasons(change):
            pose = _pose_frame()
            for point in pose["keypoints"]:
                change(point)
            return self.gate.evaluate(_texture(), pose, side_profile=True,
                                      full_scan=True).rejection_reasons

        self.assertEqual(reasons(lambda point: None), [])
        self.assertIn("BODY_OFF_CENTER", reasons(
            lambda point: point.update(x_norm=point["x_norm"] - .20)))
        self.assertIn("BODY_TOO_SMALL", reasons(
            lambda point: point.update(y_norm=.30 + .25 * point["y_norm"])))
        self.assertIn("PARTIAL_BODY_CLIPPED", reasons(
            lambda point: point.update(y_norm=.02) if point["name"] == "nose" else None))
        self.assertIn("INSUFFICIENT_JOINT_VISIBILITY", reasons(
            lambda point: point.update(confidence=.49) if point["name"] == "right_ankle" else None))

    def test_blur_dark_overexposure_clipping_and_missing_person_rejected(self):
        flat = np.full((128, 128), 120, dtype=np.uint8)
        self.assertIn("BLURRY_IMAGE", self.gate(flat, _pose_frame()).rejection_reasons)
        self.assertIn("LOW_LIGHTING", self.gate(_texture(25), _pose_frame()).rejection_reasons)
        self.assertIn("OVEREXPOSED", self.gate(_texture(245), _pose_frame()).rejection_reasons)
        clipped = self.gate(_texture(), _pose_frame(clipped=True))
        self.assertIn("PARTIAL_BODY_CLIPPED", clipped.rejection_reasons)
        missing = self.gate(_texture(), None)
        self.assertIn("PERSON_NOT_DETECTED", missing.rejection_reasons)
        for result in (clipped, missing):
            self.assertFalse(result.accepted)
            self.assertTrue(result.user_prompt_vi.startswith("Hãy chụp lại:"))

    def test_valid_webcam_static_photo_and_gait_frames(self):
        image, pose = _texture(), _pose_frame()
        for domain in ("webcam_pose", "static_photo", "gait_clip"):
            result = self.gate(image, pose, domain)
            self.assertTrue(result.accepted, (domain, result.rejection_reasons))
            self.assertEqual(result.domain, domain)

    def test_valid_and_invalid_xray(self):
        valid = self.gate(_texture(130), None, "xray_scan")
        self.assertTrue(valid.accepted, valid.rejection_reasons)
        invalid = self.gate(np.full((128, 128), 245, dtype=np.uint8), None, "xray_scan")
        self.assertFalse(invalid.accepted)
        self.assertTrue(invalid.rejection_reasons)
        self.assertTrue(invalid.user_prompt_vi.startswith("Hãy chụp lại:"))

    def test_result_json_contract(self):
        result = self.gate(_texture(), _pose_frame()).to_dict()
        expected = {"schema", "domain", "accepted", "quality_score", "blur_laplacian_var", "mean_luma",
                    "visible_core_joints_ratio", "rejection_reasons", "user_prompt_vi", "can_proceed_with_fallback"}
        self.assertEqual(set(result), expected)
        self.assertEqual(result["schema"], "QualityGateResult")
        json.loads(json.dumps(result))
        self.assertIsInstance(result["accepted"], bool)
        self.assertIsInstance(result["rejection_reasons"], list)

    def test_side_profile_unilateral_visibility(self):
        pose = _pose_frame()
        for kp in pose["keypoints"]:
            if kp["name"].startswith("right_"):
                kp["confidence"] = 0.1
        img = _texture()
        front_res = self.gate(img, pose, "webcam_pose", side_profile=False)
        side_res = self.gate(img, pose, "webcam_pose", side_profile=True)
        self.assertFalse(front_res.accepted)
        self.assertIn("INSUFFICIENT_JOINT_VISIBILITY", front_res.rejection_reasons)
        self.assertTrue(side_res.accepted, side_res.rejection_reasons)
        # Missing one joint on the visible side must still reject even in side_profile mode
        for kp in pose["keypoints"]:
            if kp["name"] == "left_ankle":
                kp["confidence"] = 0.1
        broken_side = self.gate(img, pose, "webcam_pose", side_profile=True)
        self.assertFalse(broken_side.accepted)
        self.assertIn("INSUFFICIENT_JOINT_VISIBILITY", broken_side.rejection_reasons)

    def test_calibrated_xray_on_real_aasce_and_heavy_blur(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scans = sorted(glob.glob(os.path.join(root, "dataset", "AASCE", "train", "*.jpg")))[:20]
        if not scans:
            self.skipTest("AASCE scans not present locally")
        accepted_count = 0
        blurred_rejected = 0
        for sp in scans:
            gray = cv2.imread(sp, cv2.IMREAD_GRAYSCALE)
            if self.gate.evaluate(gray, None, domain="xray_scan").accepted:
                accepted_count += 1
            blurred = cv2.GaussianBlur(gray, (15, 15), 0)
            res_blur = self.gate.evaluate(blurred, None, domain="xray_scan")
            if not res_blur.accepted and "BLURRY_IMAGE" in res_blur.rejection_reasons:
                blurred_rejected += 1
        self.assertGreaterEqual(accepted_count, 18)
        self.assertEqual(blurred_rejected, len(scans))
