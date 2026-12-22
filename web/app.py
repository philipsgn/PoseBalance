"""FastAPI application for PoseBalance Unified Web Platform (Phase 5)."""
from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.advisor import generate_vietnamese_pdf
from src.tab1_gait import analyze_rear_bend_contour, analyze_static_standing_photo
from src.tab1_gait.clip_upload import score_uploaded_clip
from src.tab2_xray.runtime import analyze_upload
from src.tab3_coach import EXERCISE_META, check_user_query_safety
from .content_hub import fetch_scoliosis_news, get_portal_content, retrieve_grounded_knowledge
from .model_registry import ModelRegistry
from .routes_ws import router as ws_router

STATIC_DIR = Path(__file__).resolve().parent / "static"
REAR_BEND_MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_TAB1_PHOTO_BYTES = 10 * 1024 * 1024
MAX_TAB2_XRAY_BYTES = 15 * 1024 * 1024
MAX_TAB1_CLIP_BYTES = 25 * 1024 * 1024
NO_STORE_HEADER = "private, no-store"


async def _read_upload_limited(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    buf = bytearray()
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} vượt quá giới hạn {max_bytes // (1024 * 1024)} MiB.",
            )
        buf.extend(chunk)
    return bytes(buf)


def _analyze_rear_bend_upload(raw: bytearray, level_roll_deg: float | None) -> dict[str, Any]:
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or not bgr.size:
        raise HTTPException(status_code=400, detail="Không đọc được ảnh tải lên.")
    return analyze_rear_bend_contour(bgr, level_roll_deg=level_roll_deg)


class RegisterRequest(BaseModel):
    email: str
    password: str
    guest_profile_id: str | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class SetSummaryRequest(BaseModel):
    profile_id: str | None = None
    set_summary: dict[str, Any]
    cobb_max_deg: float | None = None


class AdvisorSummarizeRequest(BaseModel):
    source_tab: str
    payload: dict[str, Any] = {}


class AdvisorQARequest(BaseModel):
    question: str
    cobb_max_deg: float | None = None


def _resolve_profile(
    registry: ModelRegistry,
    session_token: str | None = None,
    profile_id: str | None = None,
) -> str:
    session = registry.store.resolve_session(session_token) if session_token else None
    if session is None:
        raise HTTPException(status_code=401, detail="Valid session required")
    if profile_id and profile_id != session["profile_id"]:
        raise HTTPException(status_code=403, detail="Profile does not match session")
    return session["profile_id"]


class _CapturingXRayProxy:
    """Forwards predict()/infer() once while capturing landmarks for canvas overlay."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last_xy: np.ndarray | None = None
        self.last_conf: np.ndarray | None = None

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy, conf = self._inner.predict(image)
        self.last_xy = xy
        self.last_conf = conf
        return xy, conf

    def infer(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.predict(image)


def create_app(registry: ModelRegistry | None = None) -> FastAPI:
    reg = registry or ModelRegistry()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await reg.advisor.start()
        try:
            yield
        finally:
            await reg.advisor.stop()

    app = FastAPI(title="PoseBalance", version="1.0.0-baseline", lifespan=lifespan)
    app.state.registry = reg
    app.include_router(ws_router)

    assets_dir = STATIC_DIR / "assets"
    vendor_dir = STATIC_DIR / "vendor"
    assets_dir.mkdir(parents=True, exist_ok=True)
    vendor_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    app.mount("/vendor", StaticFiles(directory=str(vendor_dir)), name="vendor")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "baseline_version": "v1",
            "disclaimer_vi": "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng.",
            "exercises": EXERCISE_META,
            "models": reg.health_summary(),
        }

    @app.get("/api/content/portal")
    async def content_portal(offline: bool = Query(default=False)) -> dict[str, Any]:
        return await asyncio.to_thread(get_portal_content, offline)

    @app.get("/api/content/news")
    async def content_news(offline: bool = Query(default=False)) -> dict[str, Any]:
        return await asyncio.to_thread(fetch_scoliosis_news, offline)

    @app.post("/api/auth/guest")
    async def auth_guest(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = NO_STORE_HEADER
        return reg.store.create_guest_session()

    @app.post("/api/auth/register")
    async def auth_register(
        body: RegisterRequest,
        response: Response,
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = NO_STORE_HEADER
        if body.guest_profile_id:
            _resolve_profile(reg, x_session_token, body.guest_profile_id)
        try:
            return reg.store.register_user(
                body.email, body.password, guest_profile_id=body.guest_profile_id,
                guest_token=x_session_token,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/auth/login")
    async def auth_login(body: LoginRequest, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = NO_STORE_HEADER
        try:
            return reg.store.login_user(body.email, body.password)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.post("/api/auth/logout")
    async def auth_logout(
        response: Response,
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = NO_STORE_HEADER
        if not reg.store.logout_session(x_session_token):
            raise HTTPException(status_code=401, detail="Valid session required")
        return {"logged_out": True}

    @app.get("/api/profile")
    async def get_profile(
        response: Response,
        profile_id: str | None = Query(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        pid = _resolve_profile(reg, x_session_token, profile_id)
        try:
            response.headers["Cache-Control"] = NO_STORE_HEADER
            return reg.store.get_profile_bundle(pid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/profile")
    async def delete_profile(
        response: Response,
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = NO_STORE_HEADER
        deleted = reg.store.delete_profile(x_session_token)
        if deleted is None:
            raise HTTPException(status_code=401, detail="Valid session required")
        return deleted

    @app.get("/api/profile/report.pdf")
    async def download_profile_pdf(
        profile_id: str | None = Query(default=None),
        x_session_token: str | None = Header(default=None),
    ) -> Response:
        pid = _resolve_profile(reg, x_session_token, profile_id)
        try:
            bundle = reg.store.get_profile_bundle(pid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        profile = bundle["profile"]
        source_tab = "tab2_xray" if profile.get("tab2_xray") else "tab1_gait"
        source_payload = profile.get("tab2_xray") or profile.get("tab1_screening") or {}
        advisor_payload = await reg.advisor.submit(source_tab, source_payload)

        with tempfile.TemporaryDirectory(prefix="posebalance-") as out_dir:
            pdf = generate_vietnamese_pdf(
                profile,
                advisor_payload=advisor_payload,
                workout_sets=bundle.get("workout_sets"),
                output_path=Path(out_dir) / "report.pdf",
            ).read_bytes()
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Cache-Control": "private, no-store",
                     "Content-Disposition": 'attachment; filename="PoseBalance.pdf"'},
        )

    @app.post("/api/tab1/photo")
    async def tab1_static_photo(
        file: UploadFile = File(...),
        view_mode: str = Form("static_photo_rear"),
        profile_id: str | None = Form(None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        pid = _resolve_profile(reg, x_session_token, profile_id)
        if view_mode not in {"static_photo_front", "static_photo_rear"}:
            raise HTTPException(status_code=400, detail="view_mode must be static_photo_front or static_photo_rear")
        raw = await _read_upload_limited(file, MAX_TAB1_PHOTO_BYTES, "Ảnh tư thế")
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or not bgr.size:
            raise HTTPException(status_code=400, detail="Could not decode uploaded photo")

        result = analyze_static_standing_photo(
            bgr,
            view_mode=view_mode,
            pose_extractor=reg.static_pose_extractor,
        )
        if result.get("accepted") and result.get("posture_output"):
            po = result["posture_output"]
            flat = {
                "input_mode": view_mode,
                "shd_norm": po["shd_norm"]["value"],
                "phd_norm": po["phd_norm"]["value"],
                "trunk_tilt_deg": (po.get("trunk_tilt") or po.get("trunk_tilt_deg") or {}).get("value"),
                "unit_policy": po.get("unit_policy"),
            }
            reg.store.save_screening_run(pid, "tab1_static", flat)
        return {"profile_id": pid, **result}

    @app.post("/api/tab1/rear-bend")
    async def tab1_rear_bend(
        request: Request,
        level_roll_deg: float | None = Query(None, ge=-90, le=90),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_profile(reg, x_session_token)
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if not media_type.startswith("image/") and media_type != "application/octet-stream":
            raise HTTPException(status_code=415, detail="Gửi nội dung ảnh trực tiếp.")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > REAR_BEND_MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Ảnh vượt quá 8 MiB.")
            raw.extend(chunk)
        if not raw:
            raise HTTPException(status_code=400, detail="Ảnh tải lên trống.")
        return await asyncio.to_thread(_analyze_rear_bend_upload, raw, level_roll_deg)

    @app.post("/api/tab1/clip")
    async def tab1_walking_clip(
        file: UploadFile = File(...),
        profile_id: str | None = Form(None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        pid = _resolve_profile(reg, x_session_token, profile_id)
        suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
        raw = await _read_upload_limited(file, MAX_TAB1_CLIP_BYTES, "Video dáng đi")
        if not raw:
            raise HTTPException(status_code=400, detail="Empty video upload")
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = Path(tmp.name)
            gait_out, clip_meta = score_uploaded_clip(
                tmp_path,
                reg.get_gait_model(),
                num_poses=2,
                sample_hz=6.0,
                decoder_threads=3,
                pose_cpu_threads=2,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Clip scoring error: {exc}") from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        if gait_out.get("selective_prediction", {}).get("accepted"):
            reg.store.save_screening_run(pid, "tab1_gait", {**gait_out, "gait_status": "CLASSIFIED"})
        return {"profile_id": pid, "gait_screening": gait_out, "clip_meta": clip_meta}

    @app.post("/api/tab2/xray")
    async def tab2_xray_upload(
        file: UploadFile = File(...),
        apply_clahe: bool = Form(True),
        apply_pii_redaction: bool = Form(True),
        manual_boxes: str = Form("[]"),
        profile_id: str | None = Form(None),
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        pid = _resolve_profile(reg, x_session_token, profile_id)
        raw = await _read_upload_limited(file, MAX_TAB2_XRAY_BYTES, "Ảnh X-quang")
        gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or not gray.size:
            raise HTTPException(status_code=400, detail="Could not decode X-ray image")

        try:
            parsed_boxes = json.loads(manual_boxes) if manual_boxes else []
            boxes = [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in parsed_boxes]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid manual_boxes JSON: {exc}") from exc

        proxy = _CapturingXRayProxy(reg.get_xray_model())
        result, work = analyze_upload(
            gray,
            apply_clahe=apply_clahe,
            apply_pii_redaction=apply_pii_redaction,
            manual_boxes=boxes or None,
            model=proxy,
        )

        ok, png_buf = cv2.imencode(".png", work)
        preview_url = (
            "data:image/png;base64," + base64.b64encode(png_buf.tobytes()).decode("ascii")
            if ok
            else None
        )
        h, w = work.shape[:2]
        result["image_width"] = int(w)
        result["image_height"] = int(h)
        if proxy.last_xy is not None and proxy.last_conf is not None and w > 0 and h > 0:
            result["landmarks_norm"] = [
                [round(float(x / w), 4), round(float(y / h), 4), round(float(c), 3)]
                for (x, y), c in zip(proxy.last_xy, proxy.last_conf)
            ]
        else:
            result["landmarks_norm"] = []
        result["redacted_preview_data_url"] = preview_url

        metrics_only = {
            k: v
            for k, v in result.items()
            if k not in {"redacted_preview_data_url", "landmarks_norm"}
        }
        reg.store.save_screening_run(pid, "tab2_xray", metrics_only)
        return {"profile_id": pid, **result}

    @app.post("/api/tab3/set-summary")
    async def tab3_save_set(
        body: SetSummaryRequest,
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        pid = _resolve_profile(reg, x_session_token, body.profile_id)
        summary = dict(body.set_summary)
        advisor_in = dict(summary)
        if body.cobb_max_deg is not None:
            advisor_in["cobb_max_deg"] = body.cobb_max_deg
        advisor_out = await reg.advisor.submit("tab3_coach", advisor_in)
        saved = reg.store.save_workout_set(pid, summary)
        return {"profile_id": pid, "saved": saved, "set_summary": summary, "advisor": advisor_out}

    @app.post("/api/advisor/summarize")
    async def advisor_summarize(
        body: AdvisorSummarizeRequest,
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_profile(reg, x_session_token)
        return await reg.advisor.submit(body.source_tab, body.payload)

    @app.post("/api/advisor/qa")
    async def advisor_qa(
        body: AdvisorQARequest,
        x_session_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_profile(reg, x_session_token)
        safety = check_user_query_safety(body.question)
        rag = retrieve_grounded_knowledge(body.question, top_k=2)
        advisor_out = await reg.advisor.submit(
            "tab3_coach",
            {"user_question": body.question, "cobb_max_deg": body.cobb_max_deg},
        )
        return {
            "query_safety": safety,
            "advisor": advisor_out,
            "rag_answer_vi": safety["guidance_vi"] if safety.get("blocked") else rag["answer_vi"],
            "citations": rag["citations"],
            "grounded_context": rag["grounded_context"],
        }

    return app


app = create_app()
