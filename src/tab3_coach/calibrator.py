"""Causal residual calibration for the nine observable REHAB24-6 angles."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np

from .angles_2d import ANGLE_NAMES

WINDOW_SIZE = 21
INPUT_DIM = 24
_TRIPLETS = ((5, 7, 9), (6, 8, 10), (11, 5, 7), (12, 6, 8),
             (5, 11, 13), (6, 12, 14), (11, 13, 15), (12, 14, 16))


def coco17_joint_confidences_to_angles9(kpts_17x3):
    """Return minimum COCO visibility supporting each analytical angle."""
    p = np.asarray(kpts_17x3, dtype=np.float32)
    if p.shape != (17, 3):
        raise ValueError("kpts_17x3 must have shape (17, 3)")
    vis = np.nan_to_num(p[:, 2], nan=0.0, posinf=0.0, neginf=0.0)
    result = [float(np.min(vis[list(t)])) for t in _TRIPLETS]
    result.append(float(np.min(vis[[5, 6, 11, 12]])))
    return np.asarray(result, dtype=np.float32)


def build_calibrator_window(angles_hist, conf_hist, exercise_id, window_size=WINDOW_SIZE, *, pad_mode="zero"):
    """Build left-padded, current-inclusive (1,W,24) features from history."""
    a = np.asarray(angles_hist, dtype=np.float32).reshape(-1, 9)
    c = np.ones_like(a) if conf_hist is None else np.asarray(conf_hist, dtype=np.float32).reshape(-1, 9)
    if len(a) != len(c) or window_size <= 0:
        raise ValueError("history lengths must match and window_size must be positive")
    if not 1 <= int(exercise_id) <= 6:
        raise ValueError("exercise_id must be in 1..6")
    if pad_mode not in {"zero", "edge"}:
        raise ValueError("pad_mode must be 'zero' or 'edge'")
    a, c = a[-window_size:], c[-window_size:]
    features = np.zeros((window_size, INPUT_DIM), dtype=np.float32)
    start = window_size - len(a)
    features[start:, :9] = np.clip(a / 180.0, 0, 1)
    features[start:, 9:18] = np.clip(c, 0, 1)
    features[start:, 18 + int(exercise_id) - 1] = 1.0
    if start:
        features[:start, 18 + int(exercise_id) - 1] = 1.0
        if pad_mode == "edge" and len(a) > 0:
            features[:start, :9] = features[start, :9]
            features[:start, 9:18] = features[start, 9:18]
    return features[None, ...]


class AngleCalibratorOnnx:
    def __init__(self, model_path="models/tab3_angle_calib.onnx", *, window_size=21,
                 session=None, infer_callable=None, allow_passthrough=True, pad_mode="zero"):
        if pad_mode not in {"zero", "edge"}:
            raise ValueError("pad_mode must be 'zero' or 'edge'")
        self.window_size = int(window_size)
        self.pad_mode = str(pad_mode)
        self._session = session
        self._infer = infer_callable
        self._input_name = None
        self._buffer = deque(maxlen=self.window_size)
        self._conf_buffer = deque(maxlen=self.window_size)
        self.passthrough = False
        if self._session is None and self._infer is None:
            path = Path(model_path) if model_path is not None else None
            if path is not None and path.is_file():
                try:
                    import onnxruntime as ort
                except ImportError as exc:
                    raise RuntimeError("onnxruntime is required to load the calibrator") from exc
                self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
            elif allow_passthrough:
                self.passthrough = True
            else:
                raise FileNotFoundError(path)

    def new_stream(self):
        """Share the inference engine and configuration with a fresh causal window."""
        stream = AngleCalibratorOnnx(window_size=self.window_size, session=self._session,
                                     infer_callable=self._infer, pad_mode=self.pad_mode,
                                     model_path=None)
        stream._input_name = self._input_name
        return stream

    def reset(self):
        self._buffer.clear()
        self._conf_buffer.clear()

    def predict_step(self, angles_9, conf_9=None, exercise_id=1):
        a = np.asarray(angles_9, dtype=np.float32).reshape(9)
        c = np.ones(9, np.float32) if conf_9 is None else np.asarray(conf_9, dtype=np.float32).reshape(9)
        self._buffer.append(a.copy())
        self._conf_buffer.append(c.copy())
        x = build_calibrator_window(
            list(self._buffer), list(self._conf_buffer), exercise_id, self.window_size, pad_mode=self.pad_mode
        )
        residual = np.zeros(9, dtype=np.float32)
        if self._infer is not None:
            residual = np.asarray(self._infer(x), dtype=np.float32).reshape(-1, 9)[0]
        elif self._session is not None:
            out = self._session.run(None, {self._input_name or self._session.get_inputs()[0].name: x})[0]
            residual = np.asarray(out, dtype=np.float32).reshape(-1, 9)[0]
        calibrated = np.clip(a + residual, 0.0, 180.0).astype(np.float32)
        return calibrated, {"passthrough": self.passthrough, "axial_rotation_predicted": False,
                            "residual_deg": residual.copy(), "window_size": self.window_size}

    def predict_sequence(self, angles_tx9, conf_tx9=None, exercise_id=1):
        angles = np.asarray(angles_tx9, dtype=np.float32).reshape(-1, 9)
        conf = None if conf_tx9 is None else np.asarray(conf_tx9, dtype=np.float32).reshape(-1, 9)
        if conf is not None and len(conf) != len(angles):
            raise ValueError("confidence sequence length must match angles")
        self.reset()
        out = np.empty_like(angles, dtype=np.float32)
        for i, row in enumerate(angles):
            out[i], _ = self.predict_step(row, None if conf is None else conf[i], exercise_id)
        return out
