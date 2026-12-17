"""Build silent Academy illustrations and stills locally with OpenCV."""
from pathlib import Path
import hashlib
import math

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "web/static/assets"
OUT = ASSETS / "academy_loops"
FPS = 12
SIZE = (480, 320)
INK, JADE, AMBER = (74, 72, 22), (121, 135, 21), (48, 106, 194)


def frame(t, breathing):
    canvas = np.full((640, 960, 3), (240, 247, 242), np.uint8)

    def point(x, y):
        return round(x * 2), round(y * 2)

    def line(points, color=INK, weight=2):
        cv2.polylines(canvas, [np.array([point(*p) for p in points])], False,
                      color, weight * 2, cv2.LINE_AA)

    def torso(x, tilt):
        cv2.ellipse(canvas, point(x, 45), (42, 54), 0, 0, 360, (200, 223, 208), -1)
        for side in (-1, 1):
            def at(dx, y):
                return x + dx * side, y
            shoulder, hip = 99 + side * tilt, 235 - side * tilt * .6
            outline = [at(15, 69), at(16, 81), at(54, shoulder - 5), at(66, shoulder),
                       at(74, shoulder + 12), at(85, 184), at(88, 250)]
            line(outline)
            line([at(58, 126), at(52, 188), at(62, hip), at(57, 286)])
            line([at(58, 126), at(67, 187), at(70, 250)])
        for y in range(84, 274, 10):
            line([(x, y), (x, y + 4)], (168, 186, 141), 1)

    if breathing:
        torso(240, 0)
        progress = t / 4 if t < 4 else min(1, (12 - t) / 6)
        expansion = (1 - math.cos(math.pi * progress)) / 2
        width = 38 + 12 * expansion
        for side in (-1, 1):
            for i in range(5):
                y = 110 + 12 * i
                line([(240 + side * 5, y), (240 + side * width * .7, y - 6),
                      (240 + side * width, y + 1), (240 + side * width, y + 7)], JADE, 3)
            x = 240 + side * (106 + 27 * expansion)
            direction = side if t < 6 else -side
            line([(x - direction * 18, 162), (x + direction * 18, 162)], JADE, 3)
            line([(x + direction * 9, 153), (x + direction * 18, 162),
                  (x + direction * 9, 171)], JADE, 3)
        line([(240 + u, 186 + expansion * 18 + (u / 46)**2 * (18 - expansion * 10))
              for u in range(-46, 47)], AMBER, 4)
        for y in (224, 238, 252):
            w = 27 + expansion * 12
            line([(240 - w, y), (240, y + 3), (240 + w, y)], JADE, 2)
    else:
        for x, tilt in [(122, 0), (358, 15 * (1 - math.cos(t * math.pi / 3)) / 2)]:
            torso(x, tilt)
            for y, delta, radius in [(99, tilt, 65), (235, -tilt * .6, 61)]:
                for u in range(-96, 96, 8):
                    line([(x + u, y), (x + u + 4, y)], INK, 1)
                ends = [(x - radius, y - delta), (x + radius, y + delta)]
                color = JADE if x == 122 else AMBER
                line(ends, color, 3)
                for p in ends:
                    cv2.circle(canvas, point(*p), 12, color, -1, cv2.LINE_AA)
    return cv2.resize(canvas, SIZE, interpolation=cv2.INTER_AREA)


def poster(stem, image):
    if not cv2.imwrite(str(OUT / (stem + ".webp")), image, [cv2.IMWRITE_WEBP_QUALITY, 86]):
        raise OSError(stem)


def generate(stem, seconds, breathing):
    path = OUT / (stem + ".webm")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError("VP8 encoder unavailable")
    try:
        for i in range(seconds * FPS):
            writer.write(frame(i / FPS, breathing))
    finally:
        writer.release()
    # FFmpeg randomizes TrackUID and its matching tag target in WebM headers.
    data = path.read_bytes()
    header = data.split(bytes.fromhex("1f43b675"), 1)[0]
    marker = bytes.fromhex("73c588")
    if marker in header:
        pos = header.index(marker) + len(marker)
        uid = header[pos:pos + 8]
        path.write_bytes(header.replace(uid, hashlib.sha256(stem.encode()).digest()[:8])
                         + data[len(header):])
    if not 0 < path.stat().st_size < 300_000:
        raise ValueError(path)
    poster(stem, frame(3, breathing))
    print(path.name, path.stat().st_size)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    generate("breath_360", 12, True)
    generate("posture_levels", 6, False)
    for source in sorted((ASSETS / "anatomy_loops").glob("*.webm")):
        reader = cv2.VideoCapture(str(source))
        try:
            reader.set(cv2.CAP_PROP_POS_FRAMES, int(reader.get(cv2.CAP_PROP_FRAME_COUNT) / 3))
            ok, image = reader.read()
            if not ok:
                raise ValueError(source)
            poster(source.stem, image)
        finally:
            reader.release()
