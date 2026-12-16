from contextlib import nullcontext

import cv2
import numpy as np
import pytest

from src.tab1_gait import clip_upload


@pytest.mark.parametrize("source,budget,count", [(300, 60, 60), (150, 30, 30), (25, 30, 25)])
def test_uniform_samples_cover_the_entire_clip(source, budget, count):
    indices = clip_upload.uniform_indices(source, budget)
    assert len(indices) == len(set(indices)) == count
    assert indices[0] == 0 and indices[-1] == source - 1
    gaps = np.diff(indices)
    assert gaps.min() >= 1 and gaps.max() - gaps.min() <= 1


class _Video:
    def __init__(self, available=150):
        self.available = available
        self.closed = False
        self.index = -1
        self.retrieved = []

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 150,
                cv2.CAP_PROP_POS_MSEC: self.index * 1000 / 30}[prop]

    def grab(self):
        assert not self.closed
        self.index += 1
        return self.index < self.available

    def retrieve(self):
        self.retrieved.append(self.index)
        return True, np.zeros((800, 400, 3), dtype=np.uint8)

    def release(self):
        self.closed = True


@pytest.mark.parametrize(("prefetch", "pose_cpu_threads", "decoder_threads", "expected_decoder_threads"),
                         [(False, None, None, 1), (True, None, None, 1),
                          (True, 2, None, 3), (True, 2, 2, 2)])
def test_upload_uses_source_timestamps_and_skips_retrieving_unsampled_frames(
        monkeypatch, prefetch, pose_cpu_threads, decoder_threads, expected_decoder_threads):
    video = _Video()

    def open_video(_path, *, decoder_threads):
        assert decoder_threads == expected_decoder_threads
        return video

    monkeypatch.setattr(clip_upload, "open_video_file", open_video)

    class Extractor:
        def process_frame(self, image, frame_index, timestamp_ms):
            assert image.shape == (640, 320, 3)
            return frame_index, timestamp_ms

    def extractor(**kwargs):
        expected = {"model_variant": "full", "num_poses": 2}
        if pose_cpu_threads is not None:
            expected["cpu_threads"] = pose_cpu_threads
        assert kwargs == expected
        return nullcontext(Extractor())

    monkeypatch.setattr(clip_upload, "MediaPipeTasksRunner", extractor)

    class Classifier:
        def predict_clip(self, poses, *, image_size):
            assert image_size == (320, 640)
            indices = clip_upload.uniform_indices(150, 30)
            assert poses == [(i, i * 1000 / 30) for i in indices]
            assert video.retrieved == list(indices) and video.closed
            return {"classified": True}

    result, timings = clip_upload.score_uploaded_clip("clip.mp4", Classifier(), sample_hz=6, prefetch=prefetch,
                                                      pose_cpu_threads=pose_cpu_threads, decoder_threads=decoder_threads)
    assert result == {"classified": True}
    assert timings["source_frames"] == 150 and timings["pose_calls"] == 30


def test_prefetch_failure_closes_decoder_before_returning(monkeypatch):
    video = _Video(10)
    monkeypatch.setattr(clip_upload, "open_video_file", lambda *a, **k: video)

    class Extractor:
        def process_frame(self, *args):
            return None

    monkeypatch.setattr(clip_upload, "MediaPipeTasksRunner", lambda **k: nullcontext(Extractor()))
    with pytest.raises(ValueError, match="Video ended"):
        clip_upload.score_uploaded_clip("clip.mp4", object(), sample_hz=6, prefetch=True)
    assert video.closed


def test_pose_exception_cancels_the_prefetch_and_releases_decoder(monkeypatch):
    video = _Video()
    monkeypatch.setattr(clip_upload, "open_video_file", lambda *a, **k: video)

    class Extractor:
        def process_frame(self, *args):
            raise RuntimeError("pose failed")

    monkeypatch.setattr(clip_upload, "MediaPipeTasksRunner", lambda **k: nullcontext(Extractor()))
    with pytest.raises(RuntimeError, match="pose failed"):
        clip_upload.score_uploaded_clip("clip.mp4", object(), sample_hz=6, prefetch=True, prefetch_depth=1)
    assert video.closed
    assert len(video.retrieved) <= 3
