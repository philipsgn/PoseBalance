"""Serve a local, camera-free replay against the real PoseBalance WebSockets."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
import uvicorn

from web.app import STATIC_DIR, create_app
from web.model_registry import ModelRegistry


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/2026-12-16/tab1_v2_live"
CLIP = OUTPUT / "local_squats_PM008_c17.mp4"
SOURCE = "Ex6/PM_008-Camera17-30fps.mp4"
BOOT = Path(__file__).with_name("edge_replay_boot.js")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not CLIP.is_file():
        with ZipFile(ROOT / "dataset/REHAB24-6/videos.zip") as archive:
            with archive.open(SOURCE) as source, CLIP.open("wb") as dest:
                shutil.copyfileobj(source, dest)
    app = create_app(ModelRegistry(db_path=OUTPUT / "edge_replay_local.db"))

    @app.get("/__replay")
    async def page():
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("</head>", '<script src="/__replay/boot.js"></script></head>', 1))

    @app.get("/__replay/boot.js")
    async def boot():
        return FileResponse(BOOT, media_type="text/javascript")

    @app.get("/__replay/squats.mp4")
    async def video():
        return FileResponse(CLIP, media_type="video/mp4")

    @app.post("/__replay/save")
    async def save(request: Request, run: int, exercise: int, cadence: int, compare_build: bool = False,
                   compare_raf: bool = False):
        if run not in (1, 2, 3) or (exercise, cadence) not in ((0, 0), (6, 34), (6, 55)):
            raise HTTPException(400, "Invalid replay arm")
        if request.headers.get("origin") != "http://127.0.0.1:8767":
            raise HTTPException(403, "Replay origin required")
        data = await request.json()
        data["replay"] = {"source": SOURCE, "kind": "local_canvas_stream",
                          "width": 640, "height": 480, "fps": 20,
                          "clip_seconds": [3, 24.3] if exercise else [3, 3]}
        name = f"edge_replay_squats_{cadence}.json" if exercise else f"edge_replay_standing_{run}.json"
        if compare_build:
            name = f"edge_replay_build_{run}.json"
        if compare_raf:
            name = f"edge_replay_raf_{run}.json"
        (OUTPUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"saved": name}

    uvicorn.run(app, host="127.0.0.1", port=8767, log_level="info")


if __name__ == "__main__":
    main()
