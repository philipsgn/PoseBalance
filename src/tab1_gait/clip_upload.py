"""Score a ready Tab 1 clip on CPU using the locked pose and gait models."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from math import isfinite
from pathlib import Path
from queue import Full, Queue
from threading import Event
from time import perf_counter_ns

import cv2

from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner
from src.core_vision.video_io import open_video_file, resize_for_pose

from .gait_inference import GaitClassifierOnnx


def uniform_indices(frame_count: int, sample_count: int) -> tuple[int, ...]:
    """Spread samples over the entire clip, including both endpoints."""
    if frame_count < 2 or sample_count < 2:
        raise ValueError("The clip and sampling budget must contain at least two frames")
    count = min(frame_count, sample_count)
    return tuple(round(i * (frame_count - 1) / (count - 1)) for i in range(count))


def _decode_samples(video, indices):
    previous_index = -1
    previous_timestamp = -1
    for index in indices:
        start = perf_counter_ns()
        for _ in range(previous_index, index):
            if not video.grab():
                raise ValueError("Video ended before the declared clip duration")
        ok, image = video.retrieve()
        if not ok:
            raise ValueError("Cannot retrieve a sampled video frame")
        timestamp = video.get(cv2.CAP_PROP_POS_MSEC)
        if not isfinite(timestamp) or timestamp < 0 or int(timestamp) <= previous_timestamp:
            raise ValueError("Video frame timestamps must increase")
        previous_timestamp = int(timestamp)
        previous_index = index
        decode_end = perf_counter_ns()
        frame = resize_for_pose(image)
        yield index, timestamp, frame, decode_end - start, perf_counter_ns() - decode_end


@contextmanager
def _prefetch_samples(samples, depth):
    """Stage resized frames while preserving order and bounding memory."""
    ready = Queue(maxsize=depth)
    closed = Event()
    end = object()

    def offer(item):
        while not closed.is_set():
            try:
                ready.put(item, timeout=0.02)
                return True
            except Full:
                continue
        return False

    def producer():
        try:
            with closing(samples):
                for sample in samples:
                    if not offer(sample):
                        break
        except BaseException as error:
            offer(error)
        finally:
            offer(end)

    def consume():
        while (item := ready.get()) is not end:
            if isinstance(item, BaseException):
                raise item
            yield item

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(producer)
        try:
            yield consume()
        finally:
            closed.set()
            worker.result()


def _open_samples(path, decoder_threads, seconds, sample_hz, metadata):
    start = perf_counter_ns()
    video = open_video_file(path, decoder_threads=decoder_threads)
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Invalid source FPS")
        if seconds is None:
            total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            if not round(5 * fps) <= total <= round(10 * fps):
                raise ValueError("Tab 1 expects a 5–10 second walking clip")
        else:
            total = round(seconds * fps)
        budget = total if sample_hz is None else max(2, round(total * sample_hz / fps))
        metadata.update(source_fps=fps, source_frames=total, source_seconds=total / fps,
                        decoder_setup_ms=(perf_counter_ns()-start) / 1e6)
        yield from _decode_samples(video, uniform_indices(total, budget))
    finally:
        video.release()


def score_uploaded_clip(path: str | Path, classifier: GaitClassifierOnnx, *, num_poses: int = 2,
                        seconds: float | None = None, sample_hz: float | None = None,
                        prefetch: bool = False, decoder_threads: int | None = None,
                        prefetch_depth: int = 4, pose_cpu_threads: int | None = None) -> tuple[dict, dict]:
    """Return the screening response and stage timings for a ready file.

    The normal path keeps all frames. Setting sample_hz opts into the sampling
    study. Supply seconds only to replay the same prefix of a longer fixture.
    pose_cpu_threads optionally sets the MediaPipe CPU budget for this clip.
    Prefetched Full two-pose sampling at 6 Hz with two pose CPU threads defaults
    to three decoder threads. Other paths default to one decoder thread.
    """
    if num_poses not in (1, 2):
        raise ValueError("Tab 1 supports one or two poses")
    if seconds is not None and not 5 <= seconds <= 10:
        raise ValueError("Tab 1 expects a 5–10 second walking clip")
    if sample_hz is not None and (not isfinite(sample_hz) or sample_hz <= 0):
        raise ValueError("sample_hz must be finite and positive")
    if prefetch_depth < 1:
        raise ValueError("prefetch_depth must be positive")
    if decoder_threads is None:
        tuned_profile = prefetch and num_poses == 2 and sample_hz == 6 and pose_cpu_threads == 2
        decoder_threads = 3 if tuned_profile else 1

    now = perf_counter_ns
    start = now()
    metadata = {}
    decode_ns = resize_ns = pose_ns = source_wait_ns = 0
    poses = []
    samples = _open_samples(path, decoder_threads, seconds, sample_hz, metadata)
    source = _prefetch_samples(samples, prefetch_depth) if prefetch else closing(samples)
    pose_options = {"model_variant": "full", "num_poses": num_poses}
    if pose_cpu_threads is not None:
        pose_options["cpu_threads"] = pose_cpu_threads
    # The prefetched route opens the decoder and the pose graph in parallel.
    with source as frames, MediaPipeTasksRunner(**pose_options) as extractor:
        pose_setup_ms = (now()-start) / 1e6
        available_after = now()
        for index, timestamp, frame, decode_elapsed, resize_elapsed in frames:
            tick = now()
            source_wait_ns += tick - available_after
            poses.append(extractor.process_frame(frame, index, timestamp))
            decode_ns += decode_elapsed
            resize_ns += resize_elapsed
            available_after = now()
            pose_ns += available_after - tick

    score_start = now()
    result = classifier.predict_clip(poses, image_size=(frame.shape[1], frame.shape[0]))
    end = now()
    stages = {**metadata, "pose_ready_from_file_ms": pose_setup_ms,
              "pose_calls": len(poses), "pose_count": sum(pose is not None for pose in poses),
              "decode_ms": decode_ns / 1e6 + metadata["decoder_setup_ms"],
              "resize_ms": resize_ns / 1e6, "pose_ms": pose_ns / 1e6,
              "source_wait_ms": source_wait_ns / 1e6,
              "score_ms": (end - score_start) / 1e6, "file_ready_to_result_ms": (end - start) / 1e6}
    return result, stages
