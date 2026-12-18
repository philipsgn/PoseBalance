"""Grade the original 720×960 academy stills once, leaving the breathing pair intact."""
from pathlib import Path
import argparse

import cv2
import numpy as np

BG = np.array([26, 14, 9], np.float32)


def smooth(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def grade(image):
    bgr = image.astype(np.float32)
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    chroma = np.ptp(bgr, axis=2)
    # Blend the low-luminance neutral wall, preserving highlights and saturated muscle colour.
    amount = smooth((110-y)/40) * smooth((44-chroma)/20)
    return np.rint(bgr + (BG-bgr)*amount[..., None]).astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for path in sorted(args.folder.glob("*_3d.webp")):
        image = cv2.imread(str(path))
        if image.shape != (960,720,3):
            raise ValueError(path)
        if path.stem == "breath_360_3d" or np.max(abs(image[::959,::719]-BG)) <= 4:
            continue
        ok, buf = cv2.imencode(".webp", grade(image), [cv2.IMWRITE_WEBP_QUALITY, 92])
        if not ok or np.max(abs(cv2.imdecode(buf,1)[::959,::719]-BG)) > 4:
            raise ValueError(path)
        path.write_bytes(buf.tobytes())
        print(path.name, len(buf))
