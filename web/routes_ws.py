"""Real-time WebSocket endpoints for Tab 1 (Steps 1-4) and Tab 3 Smart Mirror."""
from __future__ import annotations

from collections import deque
import json
from time import perf_counter_ns
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner
from src.core_vision.quality_gate import QualityGate
from src.tab1_gait.posture_fsm import POSTURE_STEPS, PostureScreeningFSM
from src.tab1_gait.gait_motion_gate import has_walking_motion
from src.tab3_coach import (
    ANGLE_NAMES,
    EXERCISE_META,
    ExerciseCoach,
    WorkoutSetTracker,
    angles_to_dict,
    coco17_joint_confidences_to_angles9,
    compute_angles_coco17,
)
from src.tab3_coach.safety_guardrails import evaluate_cobb_safety
from src.tab3_coach.web_runtime import Ft1WebCoachAdapter, WebAngleCalibratorOnnx, WebExerciseCoach
from src.tab1_gait.gait_preprocessor import pose_frames_to_array

router = APIRouter()

TAB1_STEP_LOOPS = {
    1: {"name": "Bước 1 · Đứng thẳng chính diện", "recommended_camera_deg": "0", "anatomy_loop_path": "assets/anatomy_loops/tab1_step1_frontal.webm"},
    2: {"name": "Bước 2 · Đứng quay lưng", "recommended_camera_deg": "180", "anatomy_loop_path": None},
    3: {"name": "Bước 3 · Đứng nghiêng", "recommended_camera_deg": "90", "anatomy_loop_path": "assets/anatomy_loops/tab1_step2_sagittal.webm"},
    4: {"name": "Bước 4 · Cúi vừa phải", "recommended_camera_deg": "90", "anatomy_loop_path": "assets/anatomy_loops/tab1_step3_bend90.webm"},
    5: {"name": "Bước 5 · Đi bộ tự nhiên", "recommended_camera_deg": "0/180", "anatomy_loop_path": "assets/anatomy_loops/tab1_step4_gait.webm"},
}

# Primary bilateral angle pair (left_idx, right_idx, badge_joint_pair) rendered per exercise.
_EXERCISE_ANGLE_PAIR = {
    1: (2, 3, ("left_shoulder", "right_shoulder")),
    2: (0, 1, ("left_elbow", "right_elbow")),
    3: (0, 1, ("left_elbow", "right_elbow")),
    4: (4, 5, ("left_hip", "right_hip")),
    5: (6, 7, ("left_knee", "right_knee")),
    6: (6, 7, ("left_knee", "right_knee")),
}


def _decode_jpeg_resized(raw: bytes, max_side: int = 640) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or not bgr.size:
        return None
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return bgr


def _create_video_runner(registry: Any, *, cpu_threads: int | None = None) -> Any:
    if registry is not None and registry.video_pose_factory is not None:
        return registry.video_pose_factory()
    return MediaPipeTasksRunner(
        model_variant="full", running_mode="VIDEO", num_poses=1, cpu_threads=cpu_threads,
    )


def _pose_frame_to_joints17(pose_frame: dict[str, Any]) -> np.ndarray:
    return pose_frames_to_array([pose_frame])[0]


@router.websocket("/ws/tab1/posture")
async def ws_tab1_posture(websocket: WebSocket) -> None:
    await websocket.accept()
    registry = websocket.app.state.registry
    runner = _create_video_runner(registry, cpu_threads=3)
    fsm = PostureScreeningFSM()
    gait_gate = QualityGate()
    gait_buffer: deque[dict[str, Any] | None] = deque(maxlen=120)
    step_by_state = {state.value: i for i, state in enumerate(POSTURE_STEPS, 1)}
    step_by_state.update(IDLE=1, READY_FOR_STEP5=5)
    active_step = 1
    frame_idx = 0
    last_ts_ms = 0.0
    last_image_size = (640, 480)
    latest_gait: dict[str, Any] | None = None

    session_token: str | None = None
    authenticated_profile_id: str | None = None
    debug_timing = False
    gait_started = False
    motion_status = "WAITING_FOR_START"
    saved = None

    def _active_session() -> dict[str, Any] | None:
        if not session_token:
            return None
        return registry.store.resolve_session(session_token)

    def save_scan(result):
        session = _active_session()
        if not session:
            return None
        front, rear, side, bend = fsm.snapshot()["posture_outputs"]
        payload = {
            "shd_norm": front["shd_norm"]["value"], "phd_norm": front["phd_norm"]["value"],
            "trunk_tilt_deg": front["trunk_tilt"]["value"],
            "shd_rear_norm": rear["shd_norm"]["value"], "phd_rear_norm": rear["phd_norm"]["value"],
            "trunk_tilt_rear_deg": rear["trunk_tilt"]["value"],
            "cva_deg": side["craniovertebral_angle_deg"], "side_forward_bend_deg": bend["side_forward_bend_angle_deg"],
            "posture_outputs": [front, rear, side, bend],
            "gait_status": result["gait_status"], "predicted_class": result.get("predicted_class"),
            "gait_class": result.get("predicted_class"), "probabilities": result.get("probabilities"),
            "positive_probability": result.get("positive_probability"),
            "positive_vs_rest_threshold": result.get("positive_vs_rest_threshold"),
            "screening_signal": result.get("screening_signal"),
            "screening_signal_vi": result.get("screening_signal_vi"),
            "selective_prediction": result.get("selective_prediction"),
        }
        return registry.store.save_screening_run(session["profile_id"], "tab1_static", payload)

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "reset":
                    fsm.reset()
                    gait_buffer.clear()
                    latest_gait = None
                    active_step = 1
                    gait_started = False
                    motion_status = "WAITING_FOR_START"
                    saved = None
                elif mtype == "config":
                    debug_timing = data.get("debug_timing") is True
                    if isinstance(runner, MediaPipeTasksRunner):
                        runner.profile_stages = debug_timing
                        runner.reuse_rgb_buffer = debug_timing and data.get("reuse_rgb_buffer") is True
                    candidate_token = data["session_token"] if "session_token" in data else session_token
                    if not isinstance(candidate_token, str) or not candidate_token:
                        session_token = None
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    resolved = registry.store.resolve_session(candidate_token)
                    if resolved is None:
                        session_token = None
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    session_token = candidate_token
                    authenticated_profile_id = resolved["profile_id"]
                elif mtype == "start_gait" and active_step == 5 and not gait_started and latest_gait is None:
                    if authenticated_profile_id is None or _active_session() is None:
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    gait_started = True
                    motion_status = "COLLECTING"
                elif mtype == "skip_gait" and active_step == 5 and latest_gait is None:
                    if authenticated_profile_id is None or _active_session() is None:
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    latest_gait = {"gait_status": "SKIPPED_SPACE", "predicted_class": None}
                    saved = save_scan(latest_gait)
                await websocket.send_json(
                    {
                        "type": "config_ack",
                        "step": active_step,
                        "step_meta": TAB1_STEP_LOOPS.get(active_step, TAB1_STEP_LOOPS[1]),
                        "fsm_state": fsm.state.value,
                        "fsm": fsm.snapshot(),
                        "gait_buffer_frames": len(gait_buffer),
                        "gait_motion_status": motion_status,
                        "gait_result": latest_gait,
                        "saved": saved,
                    }
                )
                continue

            raw_bytes = msg.get("bytes")
            if not raw_bytes:
                continue
            if authenticated_profile_id is None or _active_session() is None:
                authenticated_profile_id = None
                await websocket.send_json({
                    "type": "error",
                    "code": "AUTH_REQUIRED",
                    "detail": "Yêu cầu phiên làm việc hợp lệ trước khi gửi khung hình.",
                })
                continue
            t0 = perf_counter_ns()
            bgr = _decode_jpeg_bytes(raw_bytes)
            decoded = perf_counter_ns()
            if bgr is None:
                await websocket.send_json({"type": "error", "detail": "Invalid frame JPEG"})
                continue

            image_size = (int(bgr.shape[1]), int(bgr.shape[0]))
            ts_ms = max(last_ts_ms + 1.0, perf_counter_ns() / 1e6)
            if image_size != last_image_size or ts_ms - last_ts_ms > 1000 * fsm.MAX_FRAME_GAP_SECONDS:
                gait_buffer.clear()
                if gait_started:
                    motion_status = "COLLECTING"
            last_image_size = image_size
            last_ts_ms = ts_ms
            pose_frame = runner.process_frame(bgr, frame_idx, ts_ms)
            posed = perf_counter_ns()
            frame_idx += 1

            fsm_out = fsm.step(pose_frame, bgr, timestamp=ts_ms / 1000.0)
            active_step = step_by_state[fsm.state.value]
            quality = fsm_out.get("gate")
            gait_evidence_frame = False
            if gait_started and fsm_out["gait_ready"] and latest_gait is None:
                quality = gait_gate.evaluate(bgr, pose_frame, domain="gait_clip", full_scan=True).to_dict()
                if quality["accepted"]:
                    gait_buffer.append(pose_frame)
                else:
                    gait_buffer.clear()
                    motion_status = "COLLECTING"
                if len(gait_buffer) == gait_buffer.maxlen and (motion_status == "COLLECTING" or frame_idx % 6 == 0):
                    if has_walking_motion(gait_buffer, last_image_size):
                        if _active_session() is None:
                            authenticated_profile_id = None
                            await websocket.send_json({
                                "type": "error",
                                "code": "AUTH_REQUIRED",
                                "detail": "Phiên làm việc đã hết hạn hoặc bị thu hồi.",
                            })
                            continue
                        gait = registry.get_gait_model()
                        latest_gait = gait.predict_clip(list(gait_buffer), image_size=last_image_size)
                        latest_gait["gait_status"] = "CLASSIFIED" if latest_gait.get("predicted_class") else "ABSTAINED"
                        saved = save_scan(latest_gait)
                        gait_evidence_frame = True
                    else:
                        motion_status = "NO_WALKING_MOTION"

            finished = perf_counter_ns()
            latency_ms = (finished - t0) / 1e6
            stages = {}
            if debug_timing:
                pose_ms = (posed - decoded) / 1e6
                stages = {"decode": (decoded - t0) / 1e6, "pose": pose_ms, "rules": (finished - posed) / 1e6}
                profile = getattr(runner, "last_stage_ms", None)
                if profile is not None:
                    prepare_ms, inference_ms = profile
                    stages.update(pose_prepare=prepare_ms, pose_inference=inference_ms,
                                  pose_post=max(0.0, pose_ms - prepare_ms - inference_ms))
                    stages["reuse_rgb_buffer"] = getattr(runner, "reuse_rgb_buffer", False)
            await websocket.send_json(
                {
                    "type": "tab1_frame",
                    "step": active_step,
                    "step_meta": TAB1_STEP_LOOPS.get(active_step, TAB1_STEP_LOOPS[1]),
                    "pose_frame": pose_frame,
                    "fsm": fsm_out,
                    "quality_gate": quality,
                    "gait_evidence_frame": gait_evidence_frame,
                    "gait_motion_status": motion_status,
                    "saved": saved,
                    "gait_buffer_frames": len(gait_buffer),
                    "gait_result": latest_gait,
                    "latency_ms": round(latency_ms, 3),
                    **({"stage_ms": stages} if debug_timing else {}),
                }
            )
    except WebSocketDisconnect:
        pass
    finally:
        if hasattr(runner, "close"):
            runner.close()


@router.websocket("/ws/tab3/coach")
async def ws_tab3_coach(websocket: WebSocket) -> None:
    await websocket.accept()
    registry = websocket.app.state.registry
    runner = _create_video_runner(registry, cpu_threads=3)
    quality_gate = QualityGate()

    exercise_id = 2  # Arm V-W default flagship
    target_reps = 10
    cobb_deg: float | None = None
    cobb_uncertainty_deg: float | None = None
    film_scope_status = "FULL_SPINE_OK"
    use_calibrator = True
    advisory_acknowledged = False
    debug_timing = False
    session_token_current: str | None = None
    authenticated_profile_id: str | None = None

    def _active_t3_session() -> dict[str, Any] | None:
        if not session_token_current:
            return None
        return registry.store.resolve_session(session_token_current)

    def _load_server_tab2_context(profile_id: str) -> tuple[float | None, float | None, str]:
        try:
            bundle = registry.store.get_profile_bundle(profile_id)
        except KeyError:
            return None, None, "FULL_SPINE_OK"
        tab2 = bundle.get("profile", {}).get("tab2_xray")
        if not isinstance(tab2, dict):
            return None, None, "FULL_SPINE_OK"
        scope = str(tab2.get("film_scope_status") or "FULL_SPINE_OK")
        raw_cobb = tab2.get("cobb_max_deg")
        raw_unc = tab2.get("cobb_uncertainty_deg")
        return (
            float(raw_cobb) if raw_cobb is not None else None,
            float(raw_unc) if raw_unc is not None else None,
            scope,
        )

    ft1_sessions = registry.get_ft1_sessions()
    calibrator: WebAngleCalibratorOnnx | None = (
        None if ft1_sessions is not None else registry.create_calibrator_for_connection()
    )
    ft1_adapter: Ft1WebCoachAdapter | None = None
    coach: ExerciseCoach

    def _apply_coach_safety(target: ExerciseCoach) -> None:
        safety = evaluate_cobb_safety(
            cobb_deg=cobb_deg,
            film_scope_status=film_scope_status,
            cobb_uncertainty_deg=cobb_uncertainty_deg,
        )
        req_ack = bool(safety.get("acknowledgement_required"))
        safety["advisory_acknowledged"] = bool(advisory_acknowledged) if req_ack else True
        safety["coaching_paused_for_ack"] = bool(req_ack and not advisory_acknowledged)
        target.safety = safety

    if ft1_sessions is not None:
        ft1_adapter = Ft1WebCoachAdapter(
            ft1_sessions[0],
            ft1_sessions[1],
            exercise_id,
            dimensions=(640, 480),
            target_reps=target_reps,
            cobb_deg=cobb_deg,
            film_scope_status=film_scope_status,
            pad_mode="edge",
        )
        coach = ft1_adapter.coach
    else:
        assert calibrator is not None
        calibrator.reset()
        coach = WebExerciseCoach(exercise_id, target_reps=target_reps, cobb_deg=cobb_deg, film_scope_status=film_scope_status)
    _apply_coach_safety(coach)
    tracker = WorkoutSetTracker(sample_hz=12.0)

    def _badge_text() -> str:
        return "FT-1 Pixel-Metric ONNX · 1-thread CPU" if ft1_adapter is not None else "Baseline v1 · Cross-View đang tối ưu"

    frame_idx = 0
    last_ts_ms = 0.0
    prev_rep_count = 0
    rep_start_s: float | None = None

    def _reset_session() -> None:
        nonlocal ft1_adapter, coach, tracker, prev_rep_count, rep_start_s
        if ft1_sessions is not None:
            ft1_adapter = Ft1WebCoachAdapter(
                ft1_sessions[0],
                ft1_sessions[1],
                exercise_id,
                dimensions=(640, 480),
                target_reps=target_reps,
                cobb_deg=cobb_deg,
                film_scope_status=film_scope_status,
                pad_mode="edge",
            )
            coach = ft1_adapter.coach
        else:
            assert calibrator is not None
            calibrator.reset()
            coach = WebExerciseCoach(exercise_id, target_reps=target_reps, cobb_deg=cobb_deg, film_scope_status=film_scope_status)
        _apply_coach_safety(coach)
        tracker = WorkoutSetTracker(sample_hz=12.0)
        prev_rep_count = 0
        rep_start_s = None

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "config":
                    prev_cobb = cobb_deg
                    prev_scope = film_scope_status
                    candidate_token = data.get("session_token") if "session_token" in data else session_token_current
                    if not isinstance(candidate_token, str) or not candidate_token:
                        session_token_current = None
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    resolved = registry.store.resolve_session(candidate_token)
                    if resolved is None:
                        session_token_current = None
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    session_token_current = candidate_token
                    authenticated_profile_id = resolved["profile_id"]
                    if data.get("exercise_id") is not None:
                        exercise_id = int(data["exercise_id"])
                    if data.get("target_reps") is not None:
                        target_reps = int(data["target_reps"])
                    # Server-authoritative: always resolve Cobb / film scope from ProfileStore,
                    # ignoring client-supplied cobb_deg / cobb_uncertainty_deg / film_scope_status.
                    cobb_deg, cobb_uncertainty_deg, film_scope_status = _load_server_tab2_context(authenticated_profile_id)
                    if "use_calibrator" in data:
                        use_calibrator = bool(data["use_calibrator"])
                    debug_timing = data.get("debug_timing") is True
                    if isinstance(runner, MediaPipeTasksRunner):
                        runner.profile_stages = debug_timing
                    if "advisory_acknowledged" in data:
                        advisory_acknowledged = data["advisory_acknowledged"] is True
                    elif cobb_deg != prev_cobb or film_scope_status != prev_scope:
                        advisory_acknowledged = False
                    _reset_session()
                    meta = EXERCISE_META[exercise_id]
                    await websocket.send_json(
                        {
                            "type": "config_ack",
                            "exercise_id": exercise_id,
                            "exercise": meta["name"],
                            "anatomy_loop_path": meta["anatomy_loop_path"],
                            "recommended_camera_deg": meta["recommended_camera_deg"],
                            "safety": coach.safety,
                            "use_calibrator": use_calibrator,
                            "baseline_badge": _badge_text(),
                        }
                    )
                elif mtype == "acknowledge_advisory":
                    if authenticated_profile_id is None or _active_t3_session() is None:
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    advisory_acknowledged = data.get("acknowledged") is True
                    _apply_coach_safety(coach)
                    await websocket.send_json({"type": "advisory_ack", "safety": coach.safety})
                elif mtype == "finish_set":
                    if authenticated_profile_id is None or _active_t3_session() is None:
                        authenticated_profile_id = None
                        await websocket.send_json({
                            "type": "error",
                            "code": "AUTH_REQUIRED",
                            "detail": "Phiên làm việc đã hết hạn hoặc không hợp lệ.",
                        })
                        continue
                    summary = tracker.generate_set_summary(
                        exercise=EXERCISE_META[exercise_id]["name"],
                        total_reps=coach.total_reps,
                    )
                    await websocket.send_json(
                        {
                            "type": "set_summary",
                            "set_summary": summary,
                            "use_calibrator": use_calibrator,
                            "baseline_badge": _badge_text(),
                        }
                    )
                continue

            raw_bytes = msg.get("bytes")
            if not raw_bytes:
                continue
            if authenticated_profile_id is None or _active_t3_session() is None:
                authenticated_profile_id = None
                await websocket.send_json({
                    "type": "error",
                    "code": "AUTH_REQUIRED",
                    "detail": "Yêu cầu phiên làm việc hợp lệ trước khi gửi khung hình.",
                })
                continue
            t0 = perf_counter_ns()
            bgr = _decode_jpeg_bytes(raw_bytes)
            decoded = perf_counter_ns()
            if bgr is None:
                await websocket.send_json({"type": "error", "detail": "Invalid frame JPEG"})
                continue

            ts_ms = max(last_ts_ms + 1.0, perf_counter_ns() / 1e6)
            last_ts_ms = ts_ms
            t_sec = ts_ms / 1000.0
            pose_frame = runner.process_frame(bgr, frame_idx, ts_ms)
            posed = perf_counter_ns()
            frame_idx += 1

            def _build_stage_ms(calib_ms: float | None = None, rules_ns: int | None = None) -> dict[str, Any]:
                if not debug_timing:
                    return {}
                pose_ms = (posed - decoded) / 1e6
                stages: dict[str, Any] = {
                    "decode": (decoded - t0) / 1e6,
                    "pose": pose_ms,
                    "rules": ((rules_ns if rules_ns is not None else perf_counter_ns()) - posed) / 1e6,
                }
                if calib_ms is not None:
                    stages["calib"] = calib_ms
                    stages["rules"] = max(0.0, stages["rules"] - calib_ms)
                profile = getattr(runner, "last_stage_ms", None)
                if profile is not None:
                    prepare_ms, inference_ms = profile
                    stages.update(
                        pose_prepare=prepare_ms,
                        pose_inference=inference_ms,
                        pose_post=max(0.0, pose_ms - prepare_ms - inference_ms),
                    )
                return stages

            is_side = EXERCISE_META[exercise_id]["recommended_camera_deg"] == "90"
            qg = quality_gate.evaluate(bgr, pose_frame, domain="webcam_pose", side_profile=is_side).to_dict()
            if pose_frame is None or not qg.get("accepted", False):
                finished = perf_counter_ns()
                latency_ms = (finished - t0) / 1e6
                await websocket.send_json(
                    {
                        "type": "tab3_frame",
                        "pose_frame": pose_frame,
                        "quality_gate": qg,
                        "coach": coach.update(np.zeros(9, dtype=np.float32), latency_ms=latency_ms) if False else None,
                        "safety": coach.safety,
                        "gesture_progress": tracker.gesture_progress,
                        "trigger_finish": False,
                        "latency_ms": round(latency_ms, 3),
                        "use_calibrator": use_calibrator,
                        "baseline_badge": _badge_text(),
                        **({"stage_ms": _build_stage_ms(rules_ns=finished)} if debug_timing else {}),
                    }
                )
                continue

            if coach.safety.get("coaching_paused_for_ack"):
                finished = perf_counter_ns()
                latency_ms = (finished - t0) / 1e6
                await websocket.send_json(
                    {
                        "type": "tab3_frame",
                        "pose_frame": pose_frame,
                        "quality_gate": qg,
                        "coach": {
                            "exercise_locked": False,
                            "forward_blocked": False,
                            "coaching_paused_for_ack": True,
                            "total_reps": coach.total_reps,
                            "correct_reps": coach.correct_reps,
                            "wrong_reps": coach.wrong_reps,
                            "fsm_state": "AWAITING_ACK",
                            "checkpoints": [],
                            "active_error_joints": [],
                            "latency_ms": float(latency_ms),
                        },
                        "safety": coach.safety,
                        "coaching_paused_for_ack": True,
                        "angles_deg": {},
                        "checkpoints": [],
                        "gesture_progress": tracker.gesture_progress,
                        "trigger_finish": False,
                        "latency_ms": round(latency_ms, 3),
                        "use_calibrator": use_calibrator,
                        "baseline_badge": _badge_text(),
                        **({"stage_ms": _build_stage_ms(rules_ns=finished)} if debug_timing else {}),
                    }
                )
                continue

            t_calib0 = perf_counter_ns()
            joints = _pose_frame_to_joints17(pose_frame)
            if ft1_adapter is not None:
                h_img, w_img = bgr.shape[:2]
                raw_angles9, calibrated_angles9, coach_out = ft1_adapter.update(
                    joints,
                    use_calibrator=use_calibrator,
                    valid=True,
                    latency_ms=0.0,
                    dimensions=(float(w_img), float(h_img)),
                )
                calib_ms = (perf_counter_ns() - t_calib0) / 1e6
                active_angles = calibrated_angles9 if use_calibrator else raw_angles9
                latency_ms = (perf_counter_ns() - t0) / 1e6
                coach_out["latency_ms"] = float(latency_ms)
                coach_out["observable_2d_angle_deg"] = float(raw_angles9[_EXERCISE_ANGLE_PAIR[exercise_id][0]])
                coach_out["calibrated_3d_angle_deg"] = (
                    float(calibrated_angles9[_EXERCISE_ANGLE_PAIR[exercise_id][0]]) if use_calibrator else None
                )
            else:
                raw_angles9 = compute_angles_coco17(joints[None, ...])[0]
                conf9 = coco17_joint_confidences_to_angles9(joints)
                assert calibrator is not None
                calibrated_angles9, calib_meta = calibrator.predict_step(raw_angles9, conf9, exercise_id=exercise_id)
                calib_ms = (perf_counter_ns() - t_calib0) / 1e6
                active_angles = calibrated_angles9 if (use_calibrator and not calib_meta.get("passthrough", False)) else raw_angles9

                latency_ms = (perf_counter_ns() - t0) / 1e6
                coach_out = coach.update(active_angles, latency_ms=latency_ms)
                coach_out["observable_2d_angle_deg"] = float(raw_angles9[_EXERCISE_ANGLE_PAIR[exercise_id][0]])
                coach_out["calibrated_3d_angle_deg"] = float(calibrated_angles9[_EXERCISE_ANGLE_PAIR[exercise_id][0]]) if not calib_meta.get("passthrough", False) else None

            if coach.state != "IDLE" and rep_start_s is None:
                rep_start_s = t_sec
            rep_completed = coach.total_reps > prev_rep_count
            rep_dur = None
            if rep_completed:
                prev_rep_count = coach.total_reps
                rep_dur = max(0.3, t_sec - (rep_start_s or t_sec))
                rep_start_s = t_sec if coach.state != "IDLE" else None

            l_idx, r_idx, joint_pair = _EXERCISE_ANGLE_PAIR[exercise_id]
            kps = {kp["name"]: kp for kp in pose_frame.get("keypoints", [])}
            l_sh_y = kps.get("left_shoulder", {}).get("y_norm", 0.3)
            r_sh_y = kps.get("right_shoulder", {}).get("y_norm", 0.3)
            l_hip_y = kps.get("left_hip", {}).get("y_norm", 0.6)
            r_hip_y = kps.get("right_hip", {}).get("y_norm", 0.6)
            torso_len = max(0.08, abs(((l_hip_y + r_hip_y) * 0.5) - ((l_sh_y + r_sh_y) * 0.5)))

            mistakes = [cp["name"] for cp in coach_out["checkpoints"] if cp["status"] == "RED"]
            gesture = tracker.update_frame(
                t_sec,
                float(active_angles[l_idx]),
                float(active_angles[r_idx]),
                left_wrist_y=kps.get("left_wrist", {}).get("y_norm"),
                right_wrist_y=kps.get("right_wrist", {}).get("y_norm"),
                nose_y=kps.get("nose", {}).get("y_norm"),
                torso_len=torso_len,
                rep_completed=rep_completed,
                rep_duration_s=rep_dur,
                common_mistakes=mistakes,
            )

            set_summary = None
            if gesture.get("trigger_finish"):
                set_summary = tracker.generate_set_summary(
                    exercise=EXERCISE_META[exercise_id]["name"],
                    total_reps=coach.total_reps,
                )

            # FT-1 update includes its integrated FSM. End all clocks together.
            finished = perf_counter_ns()
            latency_ms = (finished - t0) / 1e6
            coach_out["latency_ms"] = latency_ms
            await websocket.send_json(
                {
                    "type": "tab3_frame",
                    "pose_frame": pose_frame,
                    "quality_gate": qg,
                    "angles_deg": angles_to_dict(active_angles),
                    "raw_angles_deg": angles_to_dict(raw_angles9),
                    "calibrated_angles_deg": angles_to_dict(calibrated_angles9),
                    "display_joints": {
                        "left_joint": joint_pair[0],
                        "left_deg": round(float(active_angles[l_idx]), 1),
                        "right_joint": joint_pair[1],
                        "right_deg": round(float(active_angles[r_idx]), 1),
                    },
                    "coach": coach_out,
                    "checkpoints": coach_out["checkpoints"],
                    "gesture_progress": gesture["gesture_progress"],
                    "gesture_side": gesture.get("gesture_side"),
                    "trigger_finish": gesture["trigger_finish"],
                    "set_summary": set_summary,
                    "latency_ms": round(latency_ms, 3),
                    "use_calibrator": use_calibrator,
                    "baseline_badge": _badge_text(),
                    **({"stage_ms": _build_stage_ms(calib_ms=calib_ms, rules_ns=finished)} if debug_timing else {}),
                }
            )
    except WebSocketDisconnect:
        pass
    finally:
        if hasattr(runner, "close"):
            runner.close()


_decode_jpeg_bytes = _decode_jpeg_resized


@router.websocket("/ws/academy/shoulders")
async def ws_academy_shoulders(websocket: WebSocket) -> None:
    """Same-origin loopback only. Fixed RGB frames, no profile or disk writes."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from .breathing import ShoulderObserver, TorsoMotion, mirror_pose

    host = websocket.headers.get("host", "")
    local = {"localhost", "127.0.0.1", "::1"}
    if (not websocket.client or websocket.client.host not in local
            or websocket.url.hostname not in local
            or websocket.headers.get("origin") != ("https://" if websocket.url.scheme == "wss" else "http://") + host):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    loop = asyncio.get_running_loop()
    worker = ThreadPoolExecutor(max_workers=1)
    observer = ShoulderObserver()
    motion = TorsoMotion()
    runner = None

    def observe(raw, index):
        nonlocal runner
        if runner is None:
            runner = _create_video_runner(websocket.app.state.registry, cpu_threads=3)
        rgb = np.frombuffer(raw, np.uint8).reshape(288, 384, 4)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
        ms = perf_counter_ns() // 1_000_000
        pose = runner.process_frame(bgr, index, ms)
        joints = _pose_frame_to_joints17(pose) if pose else None
        cue = observer.update(bgr, joints, ms / 1000)
        report = motion.update(bgr, joints, ms / 1000, cue)
        return {"cue": cue, "rig": mirror_pose(joints), **({"motion": report} if report else {})}

    try:
        index = 0
        while True:
            msg = await asyncio.wait_for(websocket.receive(), timeout=15)
            if msg["type"] == "websocket.disconnect":
                break
            raw = msg.get("bytes")
            if not raw or len(raw) != 384*288*4:
                await websocket.close(code=1003)
                break
            response = await loop.run_in_executor(worker, observe, raw, index)
            await websocket.send_json(response)
            index += 1
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    except Exception:
        await websocket.close(code=1011)
    finally:
        def cleanup():
            if runner is not None:
                runner.close()
        worker.submit(cleanup)
        worker.shutdown(wait=False)
