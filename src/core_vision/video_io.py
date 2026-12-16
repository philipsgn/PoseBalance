"""Shared CPU video decoding for local files."""

from pathlib import Path

import cv2
import numpy as np


def open_video_file(path: str | Path, *, decoder_threads: int = 1) -> cv2.VideoCapture:
    """Use the CPU FFmpeg backend with an explicit per-file thread budget."""
    if decoder_threads < 1:
        raise ValueError("decoder_threads must be positive")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, decoder_threads])
    if not capture.isOpened():
        capture.release()
        raise ValueError("Cannot decode the video file with FFmpeg")
    return capture


def resize_for_pose(image: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Preserve the source aspect ratio and avoid upscaling small frames."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / longest
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
