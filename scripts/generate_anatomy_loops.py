"""Generate 10 lightweight offline 480x480 .webm 3D-style anatomy motion loops.

Replaces heavy real-time WebGL rendering so 4-core/8GB laptops sustain <35 ms/frame.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "web" / "static" / "assets" / "anatomy_loops"
SIZE = 480
FPS = 20.0
FRAMES = 60  # 3.0s seamless loop

BG = (32, 18, 11)       # #0B1220 in BGR
GRID = (52, 34, 24)
BONE = (232, 224, 210)
SPINE = (242, 211, 34)  # #22D3EE in BGR
ACCENT = (178, 145, 8)  # #0891B2 in BGR
PELVIS = (190, 175, 148)
TEXT_MUTED = (184, 163, 148)
TEXT_BRIGHT = (248, 244, 240)
TARGET_GREEN = (129, 185, 16)  # #10B981 in BGR


def _pt(x: float, y: float) -> tuple[int, int]:
    return (int(round(x)), int(round(y)))


def _draw_stage(title: str, camera_deg: str, cue: str) -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), BG, dtype=np.uint8)
    for x in range(40, SIZE, 40):
        cv2.line(img, (x, 60), (x, 430), GRID, 1)
    for y in range(60, 440, 40):
        cv2.line(img, (30, y), (450, y), GRID, 1)
    cv2.line(img, (240, 72), (240, 425), (85, 65, 45), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cam_label = f"CAM {camera_deg}"
    (cam_w, _), _ = cv2.getTextSize(cam_label, font, 0.48, 2)
    pill_right = 14 + cam_w + 18
    cv2.rectangle(img, (14, 14), (pill_right, 42), ACCENT, -1)
    cv2.putText(img, cam_label, (23, 34), font, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

    title_x = pill_right + 12
    avail_title_w = max(80, SIZE - 14 - title_x)
    title_scale = 0.56
    (title_w, _), _ = cv2.getTextSize(title, font, title_scale, 2)
    if title_w > avail_title_w:
        title_scale = max(0.36, title_scale * (avail_title_w / float(title_w)))
    cv2.putText(img, title, (title_x, 34), font, title_scale, TEXT_BRIGHT, 2, cv2.LINE_AA)

    cue_scale = 0.48
    (cue_w, _), _ = cv2.getTextSize(cue, font, cue_scale, 1)
    if cue_w > SIZE - 32:
        cue_scale = max(0.34, cue_scale * ((SIZE - 32) / float(cue_w)))
    cv2.putText(img, cue, (16, 458), font, cue_scale, TEXT_MUTED, 1, cv2.LINE_AA)
    return img


def _draw_vertebrae(img: np.ndarray, pts: list[tuple[float, float]], color=SPINE) -> None:
    for i in range(len(pts) - 1):
        cv2.line(img, _pt(*pts[i]), _pt(*pts[i + 1]), color, 4, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, _pt(*p), 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, _pt(*p), 6, (255, 255, 255), 1, cv2.LINE_AA)


def _limb(img: np.ndarray, a: tuple[float, float], b: tuple[float, float], col=BONE, w: int = 4) -> None:
    cv2.line(img, _pt(*a), _pt(*b), col, w, cv2.LINE_AA)
    cv2.circle(img, _pt(*a), 6, SPINE, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(*b), 5, SPINE, -1, cv2.LINE_AA)


def _frontal_skeleton(phase: float, *, arm_mode: str = "rest", leg_mode: str = "rest", squat: float = 0.0, walk: float = 0.0) -> Callable[[np.ndarray], None]:
    def render(img: np.ndarray) -> None:
        drop = squat * 52.0
        bob = abs(math.sin(walk * 2 * math.pi)) * 6.0
        hip_y = 258.0 + drop - bob
        sh_y = 152.0 + drop - bob
        head_y = 104.0 + drop - bob
        cx = 240.0

        # Head + ribcage + pelvis silhouettes
        cv2.circle(img, _pt(cx, head_y), 20, BONE, 2, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, (sh_y + hip_y) / 2 - 12), (42, 46), 0, 0, 360, PELVIS, 1, cv2.LINE_AA)
        cv2.line(img, _pt(cx - 46, sh_y), _pt(cx + 46, sh_y), BONE, 4, cv2.LINE_AA)
        cv2.line(img, _pt(cx - 32, hip_y), _pt(cx + 32, hip_y), PELVIS, 5, cv2.LINE_AA)

        spine_pts = [(cx, sh_y + (hip_y - sh_y) * t) for t in np.linspace(0.0, 1.0, 7)]
        _draw_vertebrae(img, spine_pts)

        # Arms
        if arm_mode == "abduction":
            ang = math.radians(15.0 + 150.0 * phase)
            for side in (-1, 1):
                sx, sy = cx + side * 46, sh_y
                ex, ey = sx + side * math.sin(ang) * 52, sy + math.cos(ang) * 52
                wx, wy = ex + side * math.sin(ang) * 48, ey + math.cos(ang) * 48
                _limb(img, (sx, sy), (ex, ey), TARGET_GREEN, 5)
                _limb(img, (ex, ey), (wx, wy), TARGET_GREEN, 4)
        elif arm_mode == "vw":
            # V (arms wide overhead) <-> W (elbows bent down & retracted)
            for side in (-1, 1):
                sx, sy = cx + side * 46, sh_y
                ex = sx + side * (56 - 10 * phase)
                ey = sy + (38 - 76 * phase)
                wx = ex + side * (22 + 12 * phase)
                wy = sy - (45 + 48 * phase)
                _limb(img, (sx, sy), (ex, ey), TARGET_GREEN, 5)
                _limb(img, (ex, ey), (wx, wy), TARGET_GREEN, 4)
        elif arm_mode == "walk":
            sw = math.sin(walk * 2 * math.pi) * 18.0
            _limb(img, (cx - 46, sh_y), (cx - 56, sh_y + 48 + sw), BONE)
            _limb(img, (cx + 46, sh_y), (cx + 56, sh_y + 48 - sw), BONE)
        else:
            for side in (-1, 1):
                _limb(img, (cx + side * 46, sh_y), (cx + side * 56, sh_y + 54))
                _limb(img, (cx + side * 56, sh_y + 54), (cx + side * 60, sh_y + 102))

        # Legs
        if leg_mode == "abduction":
            la = math.radians(40.0 * phase)
            _limb(img, (cx - 32, hip_y), (cx - 32, hip_y + 74), BONE)
            _limb(img, (cx - 32, hip_y + 74), (cx - 32, hip_y + 144), BONE)
            kx = (cx + 32) + math.sin(la) * 72
            ky = hip_y + math.cos(la) * 72
            ax = (cx + 32) + math.sin(la) * 140
            ay = hip_y + math.cos(la) * 140
            _limb(img, (cx + 32, hip_y), (kx, ky), TARGET_GREEN, 5)
            _limb(img, (kx, ky), (ax, ay), TARGET_GREEN, 4)
        elif leg_mode == "lunge":
            lunge_dx = 34.0 * phase
            _limb(img, (cx - 28, hip_y), (cx - 28 - lunge_dx, hip_y + 58 - 10 * phase), TARGET_GREEN, 5)
            _limb(img, (cx - 28 - lunge_dx, hip_y + 58 - 10 * phase), (cx - 28 - lunge_dx, 405), TARGET_GREEN, 4)
            _limb(img, (cx + 28, hip_y), (cx + 28 + lunge_dx, hip_y + 66), BONE)
            _limb(img, (cx + 28 + lunge_dx, hip_y + 66), (cx + 28 + lunge_dx, 405), BONE)
        elif squat > 0.0:
            knee_out = 26.0 * squat
            _limb(img, (cx - 30, hip_y), (cx - 34 - knee_out, 326 + squat * 10), TARGET_GREEN, 5)
            _limb(img, (cx - 34 - knee_out, 326 + squat * 10), (cx - 34, 404), TARGET_GREEN, 4)
            _limb(img, (cx + 30, hip_y), (cx + 34 + knee_out, 326 + squat * 10), TARGET_GREEN, 5)
            _limb(img, (cx + 34 + knee_out, 326 + squat * 10), (cx + 34, 404), TARGET_GREEN, 4)
        elif arm_mode == "walk":
            stride = math.sin(walk * 2 * math.pi) * 26.0
            _limb(img, (cx - 28, hip_y), (cx - 28, hip_y + 72 + stride * 0.4), TARGET_GREEN)
            _limb(img, (cx - 28, hip_y + 72 + stride * 0.4), (cx - 28, 404 - max(0.0, stride * 0.6)), TARGET_GREEN)
            _limb(img, (cx + 28, hip_y), (cx + 28, hip_y + 72 - stride * 0.4), BONE)
            _limb(img, (cx + 28, hip_y + 72 - stride * 0.4), (cx + 28, 404 - max(0.0, -stride * 0.6)), BONE)
        else:
            for side in (-1, 1):
                _limb(img, (cx + side * 30, hip_y), (cx + side * 30, hip_y + 74))
                _limb(img, (cx + side * 30, hip_y + 74), (cx + side * 30, 404))

    return render


def _side_skeleton(trunk_bend_deg: float, cva_shift: float = 0.0, pushup: float = 0.0) -> Callable[[np.ndarray], None]:
    def render(img: np.ndarray) -> None:
        if pushup > 0.0 or trunk_bend_deg < 0:
            # Elevated Push-ups (90 deg side view leaning onto elevated surface)
            ank = (105.0, 395.0)
            knee = (165.0, 330.0)
            hip = (225.0, 265.0 + 18.0 * pushup)
            sh = (315.0, 178.0 + 34.0 * pushup)
            head = (348.0, 145.0 + 34.0 * pushup)
            # Bench / wall prop
            cv2.rectangle(img, (345, 232), (420, 402), (75, 65, 55), 2)
            _limb(img, ank, knee, BONE, 4)
            _limb(img, knee, hip, BONE, 4)
            _draw_vertebrae(img, [(hip[0] + (sh[0] - hip[0]) * t, hip[1] + (sh[1] - hip[1]) * t) for t in np.linspace(0, 1, 6)])
            cv2.circle(img, _pt(*head), 18, BONE, 2, cv2.LINE_AA)
            elb = (sh[0] - 18.0 * pushup, sh[1] + 44.0)
            hand = (362.0, 232.0)
            _limb(img, sh, elb, TARGET_GREEN, 5)
            _limb(img, elb, hand, TARGET_GREEN, 4)
            return

        hip = (210.0, 262.0)
        rad = math.radians(trunk_bend_deg)
        torso_len = 112.0
        sh = (hip[0] + math.sin(rad) * torso_len, hip[1] - math.cos(rad) * torso_len)
        head = (sh[0] + math.sin(rad) * 38.0 + cva_shift, sh[1] - math.cos(rad) * 38.0)

        # Curved vertebrae for forward bend
        spine_pts = []
        for t in np.linspace(0, 1, 7):
            arch = math.sin(t * math.pi) * (trunk_bend_deg / 85.0) * 14.0
            sx = hip[0] + (sh[0] - hip[0]) * t - math.cos(rad) * arch
            sy = hip[1] + (sh[1] - hip[1]) * t - math.sin(rad) * arch
            spine_pts.append((sx, sy))
        _draw_vertebrae(img, spine_pts)
        cv2.circle(img, _pt(*head), 18, BONE, 2, cv2.LINE_AA)
        _limb(img, hip, (212.0, 336.0), BONE, 4)
        _limb(img, (212.0, 336.0), (212.0, 404.0), BONE, 4)
        _limb(img, sh, (sh[0] + 6.0, sh[1] + 58.0), TARGET_GREEN if trunk_bend_deg > 20 else BONE, 4)
        _limb(img, (sh[0] + 6.0, sh[1] + 58.0), (sh[0] + 10.0, sh[1] + 108.0), TARGET_GREEN if trunk_bend_deg > 20 else BONE, 3)

    return render


SPECS: list[tuple[str, str, str, str, Callable[[int], Callable[[np.ndarray], None]]]] = [
    ("tab1_step1_frontal.webm", "Tab 1 Step 1 · Frontal Stand", "0 deg", "Hold still 3.0s · Shoulders & Pelvis level", lambda i: _frontal_skeleton(0.0)),
    ("tab1_step2_sagittal.webm", "Tab 1 Step 2 · Side Profile", "90 deg", "Turn 90 deg · Measure Ear-Shoulder CVA", lambda i: _side_skeleton(4.0, cva_shift=math.sin(i / FRAMES * 2 * math.pi) * 6.0)),
    ("tab1_step3_bend90.webm", "Tab 1 Step 3 · 90 deg Forward Bend", "90 deg", "Turn 90 deg · Smooth hip hinge · Avoid self-occlusion", lambda i: _side_skeleton(5.0 + 70.0 * 0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)))),
    ("tab1_step4_gait.webm", "Tab 1 Step 4 · Natural Gait", "0/180 deg", "Walk naturally toward/away camera 5-10s", lambda i: _frontal_skeleton(0.0, arm_mode="walk", walk=i / FRAMES)),
    ("arm_abduction.webm", "Tab 3 · Arm Abduction", "0 deg", "Target 150-170 deg · Keep torso upright", lambda i: _frontal_skeleton(0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)), arm_mode="abduction")),
    ("arm_v_w.webm", "Tab 3 · Arm V-W", "0 deg", "Alternate overhead V and retracted W smoothly", lambda i: _frontal_skeleton(0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)), arm_mode="vw")),
    ("elevated_push_ups.webm", "Tab 3 · Elevated Push-ups", "90 deg", "Keep spine neutral · Bend elbows ~90 deg", lambda i: _side_skeleton(-1.0, pushup=0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)))),
    ("leg_abduction.webm", "Tab 3 · Leg Abduction", "0 deg", "Lift lateral leg cleanly · Keep trunk vertical", lambda i: _frontal_skeleton(0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)), leg_mode="abduction")),
    ("leg_lunge.webm", "Tab 3 · Leg Lunge", "0 deg", "Bend front knee ~90 deg · Upright torso", lambda i: _frontal_skeleton(0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)), leg_mode="lunge")),
    ("squats.webm", "Tab 3 · Symmetrical Squats", "0 deg", "Equal Left/Right knee depth · Neutral spine", lambda i: _frontal_skeleton(0.0, squat=0.5 * (1 - math.cos(i / FRAMES * 2 * math.pi)))),
]


def generate_all(out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"VP80")
    written: list[Path] = []
    for filename, title, cam_deg, cue, frame_fn in SPECS:
        dest = out_dir / filename
        writer = cv2.VideoWriter(str(dest), fourcc, FPS, (SIZE, SIZE))
        if not writer.isOpened():
            raise RuntimeError(f"Failed opening VideoWriter for {dest}")
        try:
            for idx in range(FRAMES):
                canvas = _draw_stage(title, cam_deg, cue)
                frame_fn(idx)(canvas)
                writer.write(canvas)
        finally:
            writer.release()
        if not dest.is_file() or dest.stat().st_size == 0:
            raise RuntimeError(f"Empty WebM output: {dest}")
        written.append(dest)
    return written


if __name__ == "__main__":
    files = generate_all()
    for f in files:
        print(f"Generated {f.name}: {f.stat().st_size} bytes")
