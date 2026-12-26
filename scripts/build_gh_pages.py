"""Build static GitHub Pages bundle for PoseBalance Knowledge Portal & Pre-Screen."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_SRC = REPO_ROOT / "web" / "static"
CONTENT_HUB_PATH = REPO_ROOT / "web" / "content_hub.py"


def _load_content_hub():
    spec = importlib.util.spec_from_file_location("posebalance_content_hub", CONTENT_HUB_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load content hub module at {CONTENT_HUB_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rewrite_json_asset_urls(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _rewrite_json_asset_urls(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_json_asset_urls(v) for v in node]
    if isinstance(node, str) and node.startswith("/assets/"):
        return "." + node
    return node


def _rewrite_web_paths(text: str) -> str:
    text = text.replace("/static/", "./")
    text = text.replace("/assets/", "./assets/")
    text = text.replace("/vendor/", "./vendor/")
    return text


def _verify_relative_assets(out_dir: Path, texts: list[str]) -> None:
    pattern = re.compile(r"\./(?:assets|vendor)/[^\s\"'`()<>]+|\./(?:styles\.css|app\.js|webcam-jpeg-worker\.js|api/content/(?:portal|news)\.json)")
    checked: set[str] = set()
    for text in texts:
        for raw_ref in pattern.findall(text):
            if "${" in raw_ref:
                continue
            rel = raw_ref.split("?", 1)[0].split("#", 1)[0]
            if rel.startswith("./"):
                rel = rel[2:]
            if rel in checked:
                continue
            checked.add(rel)
            target = out_dir / rel
            if not target.is_file():
                raise FileNotFoundError(f"Missing static asset referenced in built Pages bundle: {target}")
    for required in (
        out_dir / ".nojekyll",
        out_dir / "index.html",
        out_dir / "styles.css",
        out_dir / "app.js",
        out_dir / "spine3d.js",
        out_dir / "anatomy.js",
        out_dir / "museum.js",
        out_dir / "breath-room.js",
        out_dir / "coach-mirror.js",
        out_dir / "assets" / "atlas" / "credits.txt",
        out_dir / "webcam-jpeg-worker.js",
        out_dir / "api" / "content" / "portal.json",
        out_dir / "api" / "content" / "news.json",
    ):
        if not required.is_file() or (required.name != ".nojekyll" and required.stat().st_size == 0):
            raise RuntimeError(f"Required static artifact missing or empty: {required}")


def _exclude_studies(directory: str, names: list[str]) -> set[str]:
    """Keep the same public assets in a developer checkout and in Pages CI."""
    relative = Path(directory).relative_to(STATIC_SRC)
    excluded = shutil.ignore_patterns("*.mp4", "video", "gif")(directory, names)
    if relative == Path("."):
        excluded.update({"atlas-worker.js", "figure.js"})
    elif relative == Path("assets"):
        excluded.update({"atlas_m8", "monograph"})
    elif relative == Path("assets/atlas"):
        excluded.update(set(names) - {"credits.txt"})
    return excluded


def build_site(out_dir: Path) -> None:
    if not STATIC_SRC.is_dir():
        raise FileNotFoundError(f"Missing static directory: {STATIC_SRC}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(STATIC_SRC, out_dir, ignore=_exclude_studies)

    # Keep the existing MP4 exclusion for unrelated offline exports.
    core = Path("assets/training/core60v4")
    for name in ("01-dead-bug", "02-bird-dog", "03a-side-plank", "03b-side-plank",
                 "04-bridge", "05-plank", "plank-level", "06-cat-cow",
                 "07-pelvic-tilt", "08-childs-pose", "PoseBalance-Core-v4"):
        shutil.copy2(STATIC_SRC / core / f"{name}.mp4", out_dir / core)
    rehab = Path("assets/training/rehab60v1")
    for name in (
        "01-arm-abduction", "02-arm-vw", "03-elevated-pushup",
        "04-leg-abduction", "05-leg-lunge", "06-squat", "10-wall-slide",
    ):
        shutil.copy2(STATIC_SRC / rehab / f"{name}.mp4", out_dir / rehab)
    gym = Path("assets/training/gym60v1")
    for name in (
        "01-pushup", "02-goblet-squat", "03-dumbbell-row", "04-overhead-press",
        "05-dumbbell-rdl", "06-lateral-raise", "07a-dumbbell-lunge", "07b-dumbbell-lunge",
    ):
        shutil.copy2(STATIC_SRC / gym / f"{name}.mp4", out_dir / gym)
    breath = Path("assets/training/breath60v1")
    for name in ("01-breath-front", "02-breath-side"):
        shutil.copy2(STATIC_SRC / breath / f"{name}.mp4", out_dir / breath)
    shutil.copy2(
        STATIC_SRC / "assets" / "atlas_m9" / "selfcheck-4step.mp4",
        out_dir / "assets" / "atlas_m9",
    )

    hub = _load_content_hub()
    portal_payload = _rewrite_json_asset_urls(hub.get_portal_content(True))
    news_payload = _rewrite_json_asset_urls(hub.fetch_scoliosis_news(True))

    api_dir = out_dir / "api" / "content"
    api_dir.mkdir(parents=True, exist_ok=True)
    portal_json = json.dumps(portal_payload, ensure_ascii=False, indent=2)
    news_json = json.dumps(news_payload, ensure_ascii=False, indent=2)
    (api_dir / "portal.json").write_text(portal_json, encoding="utf-8")
    (api_dir / "news.json").write_text(news_json, encoding="utf-8")

    rewritten_texts: list[str] = [portal_json, news_json]
    for filename in ("index.html", "styles.css", "app.js"):
        file_path = out_dir / filename
        content = _rewrite_web_paths(file_path.read_text(encoding="utf-8"))
        if filename == "index.html":
            marker = '<script type="module" src="./app.js'
            if marker not in content:
                raise RuntimeError("Could not find module app.js script tag in index.html")
            injection = "<script>window.POSEBALANCE_STATIC_PAGES = true;</script>\n  " + marker
            content = content.replace(marker, injection, 1)
        file_path.write_text(content, encoding="utf-8")
        rewritten_texts.append(content)

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    _verify_relative_assets(out_dir, rewritten_texts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PoseBalance static GitHub Pages site.")
    parser.add_argument("--out", default=str(REPO_ROOT / "_site"), help="Output directory (default: _site)")
    args = parser.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    build_site(out_dir)
    print(f"Built static GitHub Pages site in {out_dir}")


if __name__ == "__main__":
    main()
