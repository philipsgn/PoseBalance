"""Conservative motion check for quality-accepted webcam pose sequences."""
from __future__ import annotations

import numpy as np

from .gait_preprocessor import pose_frames_to_array


def has_walking_motion(frames, image_size):
    """Require alternating ankle lift, knee excursion and projected body travel."""
    if len(frames) < 120:
        return False
    poses = pose_frames_to_array(frames)[:, [5, 6, 11, 12, 13, 14, 15, 16], :]
    if not np.isfinite(poses).all() or (poses[..., 2] < .5).any():
        return False
    xy = poses[..., :2] * np.asarray(image_size)
    hips = xy[:, 2:4].mean(axis=1)
    torso = np.linalg.norm(xy[:, :2].mean(axis=1) - hips, axis=1)
    scale = float(np.median(torso))
    if scale < .05 * image_size[1] or (torso <= 0).any():
        return False
    # Allow straight-on approach through apparent torso-scale change.
    pelvis_spread = np.diff(np.percentile(hips, [10, 90], axis=0), axis=0)[0]
    scale_spread = np.diff(np.percentile(torso, [10, 90]))[0]
    if np.linalg.norm(pelvis_spread) / scale < .25 and scale_spread / scale < .18:
        return False
    leg_y = (xy[:, 4:, 1] - xy[:, [2, 3, 2, 3], 1]) / torso[:, None]
    knee_spread = np.diff(np.percentile(leg_y[:, :2], [10, 90], axis=0), axis=0)[0]
    if (knee_spread < .07).any():
        return False
    ankle_gap = leg_y[:, 2] - leg_y[:, 3]
    phases = np.where(ankle_gap >= .10, 1, np.where(ankle_gap <= -.10, -1, 0))
    # A single tracker spike cannot establish a swing phase.
    last_phase = 0
    alternations = 0
    for index in range(2, len(phases)):
        phase = phases[index]
        if phase and phase != last_phase and phase == phases[index - 1] == phases[index - 2]:
            alternations += int(last_phase != 0)
            last_phase = phase
    return alternations >= 2
