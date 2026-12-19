"""Transient upper-body movement cues. No breathing classification or recording."""
from collections import deque

import cv2
import numpy as np


def mirror_pose(joints):
    """Sparse visual rig only. Mirror once, like the local front-camera preview."""
    if joints is None:
        return None
    def point(index):
        x, y, confidence = joints[index]
        if not np.isfinite([x, y, confidence]).all() or confidence < .65 or not (0 <= x <= 1 and 0 <= y <= 1):
            return None
        return [round(1 - float(x), 4), round(float(y), 4)]

    rig = [point(i) for i in (0, 5, 6, 7, 8, 9, 10)]
    if not all(rig[:3]) or abs(rig[1][0] - rig[2][0]) < .12:
        return None
    return rig


class ShoulderObserver:
    """Heuristic feedback relative to the seated user's own quiet baseline."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None
        self.samples = deque(maxlen=12)
        self.lift = 0
        self.previous = None
        self.last = None

    def update(self, image, joints, now):
        if self.last is not None and not 0 < now - self.last < 1.0:
            self.reset()
        self.last = now
        if joints is None:
            self.reset()
            return "frame"
        points = joints[[0, 5, 6]]
        if not np.isfinite(points).all() or np.min(points[:, 2]) < .7 or (
            (points[:, :2] < .04) | (points[:, :2] > .96)
        ).any():
            self.reset()
            return "frame"
        h, w = image.shape[:2]
        nose, a, b = points[:, :2] * [w, h]
        mid = (a + b) / 2
        span = abs(a[0] - b[0])
        if (span < .18*w or abs(nose[0]-mid[0]) > span*.24 or
                mid[1] + .55*span >= h or nose[1] >= mid[1]):
            self.reset()
            return "frame"
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x, y = mid.astype(int)
        r = int(.32*span)
        chest = gray[y:y+int(.5*span), x-r:x+r]
        if chest.mean() < 28 or chest.mean() > 235:
            self.reset()
            return "light"
        # Sparse flow only rejects large motion. Clothing motion is not respiration.
        crop = cv2.resize(chest, (80, 60))
        prev, self.previous = self.previous, crop
        if prev is not None:
            pts = cv2.goodFeaturesToTrack(prev, 24, .03, 5)
            if pts is not None and len(pts) >= 6:
                dst, ok, err = cv2.calcOpticalFlowPyrLK(prev, crop, pts, None, maxLevel=1)
                valid = (ok[:, 0] == 1) & (err[:, 0] < 20)
                if valid.sum() >= 6 and np.median(np.linalg.norm((dst-pts)[valid, 0], axis=1)) > 6:
                    self.reset()
                    return "moving"
        sample = np.array([*nose, span, a[1], b[1]])
        if self.reference is None:
            self.samples.append(sample)
            if len(self.samples) < self.samples.maxlen:
                return "settle"
            if np.ptp(self.samples, axis=0).max() > .08*span:
                return "moving"
            self.reference = np.median(self.samples, axis=0)
        ref = self.reference
        if np.linalg.norm(ref[:2]-nose) > .06*span or abs(ref[2]-span) > .08*span:
            self.reset()
            return "moving"
        raised = np.min(ref[3:] - sample[3:]) > .075*span
        self.lift = self.lift + 1 if raised else 0
        if self.lift >= 4:
            return "raised"
        return "visible"


class MotionCycles:
    """Causal reversals of *visible* expansion, independently of the guide clock."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.turns = deque(maxlen=6)
        self.direction = 0
        self.position = self.extreme = 0.
        self.extreme_at = self.last = self.last_motion = None
        self.velocity = deque(maxlen=3)

    def sample(self, now, displacement):
        if self.last is not None and not 0 < now - self.last < 1:
            self.reset()
        self.last = now
        self.velocity.append(displacement)
        speed = float(np.median(self.velocity))
        self.position += speed
        if abs(speed) >= .00015:
            self.last_motion = now
        sign = self.direction
        if not sign:
            if abs(self.position) < .004:
                return {"state": "weak"}
            self.direction = 1 if self.position > 0 else -1
            self.extreme, self.extreme_at = self.position, now
        elif sign * (self.position - self.extreme) > 0:
            self.extreme, self.extreme_at = self.position, now
        elif sign * (self.extreme - self.position) >= .004:
            if self.turns and self.extreme_at - self.turns[-1][0] < .85:
                self.reset()
                return {"state": "unstable"}
            self.turns.append((self.extreme_at, self.extreme))
            self.direction = -sign
            self.extreme, self.extreme_at = self.position, now
        if (self.last_motion is None or now-self.last_motion > 3.5 or
                now-self.extreme_at > 6 or (self.turns and now-self.turns[-1][0] > 13)):
            self.reset()
            return {"state": "weak"}
        if now - self.last_motion > 1.2:
            return {"state": "quiet"}
        result = {"state": "learning", "direction": self.direction,
                  "trend": int(np.sign(speed)) if abs(speed) >= .00015 else 0}
        if len(self.turns) < 5:
            return result
        times, levels = np.array(self.turns).T
        periods = times[2:] - times[:-2]
        period = float(np.median(periods))
        amplitudes = np.abs(np.diff(levels))
        if (not 2.8 <= period <= 21 or np.ptp(periods) > .22*period
                or amplitudes.min() < .006 or amplitudes.max() > 3*amplitudes.min()):
            return {"state": "unstable"}
        result.update(state="tracking", period=round(period, 2))
        return result


class TorsoMotion:
    """Bilateral optical motion of clothing. No inference of lung or diaphragm function."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.last = None
        self.chest = MotionCycles()
        self.abdomen = MotionCycles()
        self.reference_flow = deque(maxlen=6)

    @staticmethod
    def _flow(prev, gray, x, top, bottom, span):
        # Measure in original pixel coordinates, never a moving/rescaled pose crop.
        if top < 0 or bottom > gray.shape[0] or bottom-top < 12:
            return None
        sides = []
        for sign in (-1, 1):
            lo, hi = sorted((int(x + sign*.09*span), int(x + sign*.36*span)))
            if lo < 0 or hi > gray.shape[1]:
                return None
            patch = prev[top:bottom, lo:hi]
            if patch.std() < 3:
                return None
            pts = cv2.goodFeaturesToTrack(patch, 20, .025, 4)
            if pts is None or len(pts) < 4:
                return None
            sides.append(pts + np.array([lo, top], np.float32))
        points = np.concatenate(sides)
        opts = dict(winSize=(13, 13), maxLevel=1)
        dest, ok, err = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, **opts)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, prev, dest, None, **opts)
        good = ((ok[:, 0] == 1) & (rev[:, 0] == 1) & (err[:, 0] < 14)
                & (np.linalg.norm((points-back)[:, 0], axis=1) < .6))
        flow = (dest-points)[:, 0, :]
        offsets = []
        for sl in (slice(None, len(sides[0])), slice(len(sides[0]), None)):
            v = flow[sl][good[sl]]
            if len(v) < 4 or not np.isfinite(v).all():
                return None
            median = np.median(v, axis=0)
            if np.median(np.linalg.norm(v-median, axis=1)) > .7:
                return None
            offsets.append(median)
        left, right = offsets
        if max(np.linalg.norm(left), np.linalg.norm(right)) > .035*span:
            return None
        # Translation cancels. Reject lateral sway or one-sided sleeve movement.
        if abs(left[0]+right[0]) > .006*span + abs(right[0]-left[0]):
            return None
        return float((right[0]-left[0])/span)

    def update(self, bgr, joints, now, cue):
        if cue != "visible" or (self.last is not None and not .08 <= now-self.last < 1):
            self.reset()
            return None
        self.last = now
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        prev, self.previous = self.previous, gray
        if prev is None:
            return {"state": "learning"}
        a, b = joints[[5, 6], :2] * [gray.shape[1], gray.shape[0]]
        span = abs(a[0]-b[0])
        x, y = (a+b)/2
        # An apparent expansion above the shoulders can be camera zoom or
        # fore/aft sway. Reject the interval instead of assigning a pace.
        nose_x, nose_y = joints[0, :2] * [gray.shape[1], gray.shape[0]]
        reference = self._flow(prev, gray, nose_x, max(0, int(nose_y-.25*span)),
                               min(int(y-.09*span), int(nose_y+.22*span)), span)
        if reference is None:
            self.reference_flow.clear()
        else:
            self.reference_flow.append(reference)
        if reference is None or abs(sum(self.reference_flow)) > .003:
            self.chest.reset()
            self.abdomen.reset()
            return {"state": "weak" if reference is None else "unstable"}
        readings = []
        for band, first, end, tracker in (("chest", .11, .49, self.chest),
                                          ("abdomen", .53, .91, self.abdomen)):
            delta = self._flow(prev, gray, x, int(y+first*span), int(y+end*span), span)
            if delta is None:
                tracker.reset()
                continue
            readings.append(dict(tracker.sample(now, delta), band=band))
        if not readings:
            return {"state": "weak"}
        valid = [r for r in readings if r["state"] == "tracking"]
        if len(valid) == 2:
            if (abs(valid[0]["period"]-valid[1]["period"]) > .2*valid[0]["period"]
                    or valid[0]["direction"] != valid[1]["direction"]
                    or valid[0]["trend"] * valid[1]["trend"] < 0):
                return {"state": "unstable"}
        if valid:
            return valid[0]
        return next((r for r in readings if r["state"] == "learning"), readings[0])
