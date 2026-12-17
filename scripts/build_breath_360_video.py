"""Build the cropped 3:4 portrait 4-2-6 (12.0 s) silent WebM loop and matching poster from tho.mp4."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_3D = REPO_ROOT / "web" / "static" / "assets" / "mannequin_3d"
DEFAULT_SRC = ASSETS_3D / "video" / "thở.mp4"
DEFAULT_OUT = ASSETS_3D / "breath_360_3d.webm"
DEFAULT_POSTER = ASSETS_3D / "breath_360_3d.webp"
DEFAULT_BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")

OUT_SIZE = (540, 720)       # Exact 3:4 portrait matching .plate
POSTER_SIZE = (720, 960)    # Exact 3:4 still resolution expected by web tests
CROP_X0, CROP_X1 = 370, 910  # Centers mannequin and removes bottom-right watermark
FPS = 24
DURATION_S = 12
TOTAL_FRAMES = FPS * DURATION_S  # 288 frames = 12.000 s exact
TARGET_MAX_BYTES = 450_000

# Cycle 2 from thở.mp4: steadiest camera pan with clear ribcage & hand motion
F_TROUGH_START = 144
F_PEAK = 175
F_HOLD_AMPLITUDE = 2.0  # Gentle 175 -> 177 -> 175 float during 2s hold
F_TROUGH_END = 204
LOOP_BLEND_FRAMES = 12  # Last 0.5 s smoothstep dissolve into stabilized start frame


def _load_source_frames(src_path: Path) -> list[np.ndarray]:
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing breathing source video: {src_path}")
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video: {src_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) <= F_TROUGH_END + 2:
        raise RuntimeError(
            f"Source video has {len(frames)} frames; expected > {F_TROUGH_END + 2}"
        )
    return frames


def _compute_stabilized_cycle(full_frames: list[np.ndarray]) -> dict[int, np.ndarray]:
    """Remove slow linear camera push-in across Cycle 2 while keeping chest lift."""
    ref_gray = cv2.cvtColor(full_frames[F_TROUGH_END], cv2.COLOR_BGR2GRAY)
    start_gray = cv2.cvtColor(full_frames[F_TROUGH_START], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(ref_gray)
    mask[40:190, 520:760] = 255   # Head/neck region
    mask[450:700, 480:800] = 255  # Static shorts region

    warp_start = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
    _, warp_start = cv2.findTransformECC(
        ref_gray,
        start_gray,
        warp_start,
        cv2.MOTION_AFFINE,
        criteria,
        inputMask=mask,
    )
    identity = np.eye(2, 3, dtype=np.float32)
    stabilized: dict[int, np.ndarray] = {}
    span = float(F_TROUGH_END - F_TROUGH_START)
    for idx in range(F_TROUGH_START, F_TROUGH_END + 3):
        alpha = max(0.0, min(1.0, (idx - F_TROUGH_START) / span))
        warp = (1.0 - alpha) * warp_start + alpha * identity
        warped = cv2.warpAffine(
            full_frames[idx],
            warp,
            (full_frames[idx].shape[1], full_frames[idx].shape[0]),
            flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        stabilized[idx] = warped[:, CROP_X0:CROP_X1].astype(np.float32)
    return stabilized


def _sample_frame(stabilized: dict[int, np.ndarray], pos: float) -> np.ndarray:
    lo = int(math.floor(pos))
    hi = min(F_TROUGH_END + 2, lo + 1)
    frac = pos - lo
    if frac <= 1e-6 or lo == hi:
        return stabilized[lo]
    return (1.0 - frac) * stabilized[lo] + frac * stabilized[hi]


def _source_index_at(t_sec: float) -> float:
    """Map exact 4-2-6 cycle time in [0, 12) seconds onto Cycle 2 source frames."""
    if t_sec < 4.0:
        u = (1.0 - math.cos(math.pi * (t_sec / 4.0))) / 2.0
        return F_TROUGH_START + u * (F_PEAK - F_TROUGH_START)
    if t_sec < 6.0:
        h = (t_sec - 4.0) / 2.0
        pulse = (1.0 - math.cos(2.0 * math.pi * h)) / 2.0
        return F_PEAK + F_HOLD_AMPLITUDE * pulse
    w = (1.0 - math.cos(math.pi * ((t_sec - 6.0) / 6.0))) / 2.0
    return F_PEAK + w * (F_TROUGH_END - F_PEAK)


def _obsidian_spatial_fields(
    height: int = OUT_SIZE[1],
    width: int = OUT_SIZE[0],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute smooth spatial fields matching the Obsidian #090e1a backdrop."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    in_shorts = np.exp(-((xx - width * 0.5) / 98.0) ** 4) * np.clip((yy - 465.0) / 35.0, 0.0, 1.0)
    glow = np.exp(-(((xx - width * 0.5) / 165.0) ** 2 + ((yy - 340.0) / 210.0) ** 2))
    obsidian = np.array([26.0, 14.0, 9.0], np.float32)  # #090e1a in BGR
    target_bg = obsidian + glow[..., None] * np.array([15.0, 10.0, 7.0], np.float32)
    rx = np.clip((np.abs(xx - width * 0.5) - 215.0) / 55.0, 0.0, 1.0)
    ry_top = np.clip((36.0 - yy) / 36.0, 0.0, 1.0)
    ry_bot = np.clip((yy - 595.0) / 115.0, 0.0, 1.0)
    fade = np.maximum.reduce([rx, ry_top, ry_bot])
    fade = (fade * fade * (3.0 - 2.0 * fade))[..., None]
    return in_shorts, target_bg, fade


def _grade_to_obsidian(
    frame_f: np.ndarray,
    in_shorts: np.ndarray,
    target_bg: np.ndarray,
    fade: np.ndarray,
) -> np.ndarray:
    """Shift neutral grey wall toward #090e1a without harsh contour seams or haloing."""
    obsidian = np.array([26.0, 14.0, 9.0], np.float32)
    luma = 0.114 * frame_f[:, :, 0] + 0.587 * frame_f[:, :, 1] + 0.299 * frame_f[:, :, 2]
    chroma = frame_f.max(axis=2) - frame_f.min(axis=2)
    s_luma = np.clip((84.0 - luma) / 34.0, 0.0, 1.0)
    s_luma = s_luma * s_luma * (3.0 - 2.0 * s_luma)
    s_chroma = np.clip((26.0 - chroma) / 18.0, 0.0, 1.0)
    strength = ((0.94 - 0.52 * in_shorts) * s_luma * s_chroma)[..., None]
    graded = frame_f * (1.0 - strength) + target_bg * strength
    return graded * (1.0 - fade) + obsidian * fade


def _render_sequence(stabilized: dict[int, np.ndarray]) -> list[np.ndarray]:
    rendered: list[np.ndarray] = []
    start_ref = stabilized[F_TROUGH_START]
    in_shorts, target_bg, fade = _obsidian_spatial_fields()
    for k in range(TOTAL_FRAMES):
        t_sec = k / FPS
        frame_f = _sample_frame(stabilized, _source_index_at(t_sec))
        tail_idx = k - (TOTAL_FRAMES - LOOP_BLEND_FRAMES)
        if tail_idx >= 0:
            p = (tail_idx + 1) / float(LOOP_BLEND_FRAMES)
            alpha = p * p * (3.0 - 2.0 * p)  # smoothstep seam dissolve
            frame_f = (1.0 - alpha) * frame_f + alpha * start_ref
        graded = _grade_to_obsidian(frame_f, in_shorts, target_bg, fade)
        rendered.append(np.clip(np.rint(graded), 0, 255).astype(np.uint8))
    return rendered


def _find_blender(explicit: Path | None) -> Path | None:
    if explicit and explicit.is_file():
        return explicit
    which = shutil.which("blender")
    if which:
        return Path(which)
    if DEFAULT_BLENDER.is_file():
        return DEFAULT_BLENDER
    return None


def _encode_with_blender(
    blender_exe: Path,
    rendered: list[np.ndarray],
    out_path: Path,
    crf: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix="breath_vse_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for i, frame in enumerate(rendered, start=1):
            if not cv2.imwrite(str(tmp_dir / f"frame_{i:04d}.png"), frame):
                raise OSError(f"Failed writing temporary frame {i}")

        vse_script = tmp_dir / "encode_webm.py"
        vse_script.write_text(
            f"""import bpy
scene = bpy.context.scene
scene.render.resolution_x = {OUT_SIZE[0]}
scene.render.resolution_y = {OUT_SIZE[1]}
scene.render.resolution_percentage = 100
scene.render.fps = {FPS}
scene.render.fps_base = 1.0
scene.frame_start = 1
scene.frame_end = {len(rendered)}
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.render.image_settings.media_type = "VIDEO"
scene.render.ffmpeg.format = "WEBM"
scene.render.ffmpeg.codec = "WEBM"
scene.render.ffmpeg.constant_rate_factor = {crf!r}
scene.render.ffmpeg.audio_codec = "NONE"
scene.render.filepath = {str(out_path)!r}
se = scene.sequence_editor_create()
strip = se.strips.new_image(
    name="breath_360",
    filepath={str(tmp_dir / "frame_0001.png")!r},
    channel=1,
    frame_start=1,
)
for idx in range(2, {len(rendered) + 1}):
    strip.elements.append(f"frame_{{idx:04d}}.png")
bpy.ops.render.render(animation=True)
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(blender_exe), "--background", "--factory-startup", "--python", str(vse_script)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender WebM encode failed (code {proc.returncode}): {proc.stderr[-600:]}"
            )


def _encode_with_opencv_fallback(rendered: list[np.ndarray], out_path: Path) -> None:
    """Fallback when Blender is unavailable: 420x560 @ 16fps VP8 WebM (192 frames = 12s)."""
    fb_size = (420, 560)
    fb_fps = 16
    fb_frames = DURATION_S * fb_fps
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"VP80"), fb_fps, fb_size)
    if not writer.isOpened():
        raise RuntimeError("OpenCV VP80 WebM encoder unavailable")
    try:
        for k in range(fb_frames):
            src_idx = min(len(rendered) - 1, round(k * FPS / fb_fps))
            writer.write(cv2.resize(rendered[src_idx], fb_size, interpolation=cv2.INTER_AREA))
    finally:
        writer.release()


def _patch_webm_track_uid(path: Path, stem: str) -> None:
    data = path.read_bytes()
    header, *rest = data.split(bytes.fromhex("1f43b675"), 1)
    marker = bytes.fromhex("73c588")
    if marker in header and rest:
        pos = header.index(marker) + len(marker)
        uid = header[pos : pos + 8]
        patched_uid = hashlib.sha256(stem.encode()).digest()[:8]
        path.write_bytes(header.replace(uid, patched_uid, 1) + bytes.fromhex("1f43b675") + rest[0])


def _write_poster(frame0: np.ndarray, poster_path: Path) -> None:
    poster_path.parent.mkdir(parents=True, exist_ok=True)
    upscaled = cv2.resize(frame0, POSTER_SIZE, interpolation=cv2.INTER_LANCZOS4)
    if not cv2.imwrite(str(poster_path), upscaled, [cv2.IMWRITE_WEBP_QUALITY, 88]):
        raise OSError(f"Failed writing poster image: {poster_path}")


def _write_verify_strip(poster_path: Path, out_path: Path, verify_path: Path) -> None:
    verify_path.parent.mkdir(parents=True, exist_ok=True)
    poster_bgr = cv2.imread(str(poster_path))
    if poster_bgr is None:
        raise RuntimeError(f"Cannot read poster: {poster_path}")
    cap = cv2.VideoCapture(str(out_path))
    try:
        samples = []
        for idx, label in [(0, "webm t=0.0s (f000)"), (96, "webm t=4.0s (f096)"), (216, "webm t=9.0s (f216)")]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok:
                raise RuntimeError(f"Failed reading decoded frame {idx} from {out_path}")
            tile = cv2.resize(fr, (360, 480), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 241, 252), 2, cv2.LINE_AA)
            samples.append(tile)
    finally:
        cap.release()
    poster_tile = cv2.resize(poster_bgr, (360, 480), interpolation=cv2.INTER_AREA)
    cv2.putText(poster_tile, "poster webp (720x960)", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 241, 252), 2, cv2.LINE_AA)
    cv2.imwrite(str(verify_path), np.hstack([poster_tile, *samples]))


def build_breath_video(
    src_path: Path = DEFAULT_SRC,
    out_path: Path = DEFAULT_OUT,
    poster_path: Path = DEFAULT_POSTER,
    verify_path: Path | None = None,
    blender_path: Path | None = None,
) -> Path:
    full_frames = _load_source_frames(src_path)
    stabilized = _compute_stabilized_cycle(full_frames)
    rendered = _render_sequence(stabilized)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_poster(rendered[0], poster_path)

    blender_exe = _find_blender(blender_path)
    if blender_exe is not None:
        _encode_with_blender(blender_exe, rendered, out_path, crf="MEDIUM")
        if out_path.stat().st_size > TARGET_MAX_BYTES:
            _encode_with_blender(blender_exe, rendered, out_path, crf="LOW")
    else:
        _encode_with_opencv_fallback(rendered, out_path)

    _patch_webm_track_uid(out_path, out_path.stem)
    if verify_path is not None:
        _write_verify_strip(poster_path, out_path, verify_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 12s 4-2-6 breath_360_3d.webm and matching poster.")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--poster", type=Path, default=DEFAULT_POSTER)
    parser.add_argument("--verify-strip", type=Path, default=None)
    parser.add_argument("--blender", type=Path, default=None)
    args = parser.parse_args()
    out = build_breath_video(args.src, args.out, args.poster, args.verify_strip, args.blender)
    cap = cv2.VideoCapture(str(out))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    poster_bgr = cv2.imread(str(args.poster))
    print(
        f"Built {out} ({out.stat().st_size} bytes, {w}x{h}, {frames} frames @ {fps:.2f} fps = {frames / fps:.3f}s) | "
        f"poster {args.poster} ({args.poster.stat().st_size} bytes, {poster_bgr.shape[1]}x{poster_bgr.shape[0]})"
    )


if __name__ == "__main__":
    main()
