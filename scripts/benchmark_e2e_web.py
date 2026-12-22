"""Branch 5C E2E Web Latency & RSS Memory Benchmark Harness (CPU-only, 0 GPU).

Measures real FastAPI + WebSocket + MediaPipe/ONNX/FSM end-to-end processing time
and process RSS memory on the local machine:
- Pass 1 Tab 1: ``/ws/tab1/posture`` (Gate: median & mean < 35 ms, p95 < 45 ms)
- Pass 1 Tab 3: ``/ws/tab3/coach`` (Gate: median & mean < 35 ms, p95 < 45 ms)
- Tab 2 X-Ray HTTP: ``POST /api/tab2/xray`` (Gate C: p95 <= 1,000 ms/image)

Synthetic JPEG/PNG inputs measure server-side pipeline overhead and RSS only;
live webcam capture, speaker output, battery throttling, and human rep accuracy
remain ``UNVERIFIED`` until completed by the operator in Focus Studio.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PASS1_MEDIAN_MEAN_LIMIT_MS = 35.0
PASS1_P95_LIMIT_MS = 45.0
TAB2_P95_LIMIT_MS = 1000.0

DEFAULT_AASCE_IMAGES = (
    "sunhl-1th-02-Jan-2017-162 A AP.jpg",
    "sunhl-1th-20-Jul-2016-20 C AP.jpg",
    "sunhl-1th-30-Dec-2016-161 A AP.jpg",
)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return sha256(path.read_bytes()).hexdigest().lower()


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb(*, peak: bool = False) -> float | None:
    """MiB. Windows peak is process lifetime high-water, not per endpoint."""
    try:
        import psutil  # type: ignore[import-untyped]

        info = psutil.Process(os.getpid()).memory_info()
        return round(float(info.peak_wset if peak else info.rss) / 2**20, 2)
    except Exception:
        pass

    if os.name == "nt":
        try:
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = ctypes.c_void_p(k32.GetCurrentProcess())
            fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(handle, ctypes.byref(counters), counters.cb):
                size = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
                return round(float(size) / 2**20, 2)
        except Exception:
            return None
    return None


def _power_source() -> str:
    if os.name == "nt":
        status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS, ACLineStatus first
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return {0: "battery", 1: "ac"}.get(status[0], "unknown")
    return "unknown"


def summarize_latencies(samples_ms: list[float], *, gate_type: str) -> dict[str, Any]:
    """Summarize millisecond latencies and evaluate locked PoseBalance gates."""
    if not samples_ms:
        return {
            "n": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "fps_median": None,
            "gate_type": gate_type,
            "gate_pass": False,
        }
    arr = np.asarray(samples_ms, dtype=np.float64)
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Invalid latency measurement")
    mean_ms = float(np.mean(arr))
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    max_ms = float(np.max(arr))
    if gate_type == "pass1":
        gate_pass = bool(
            median_ms < PASS1_MEDIAN_MEAN_LIMIT_MS
            and mean_ms < PASS1_MEDIAN_MEAN_LIMIT_MS
            and p95_ms < PASS1_P95_LIMIT_MS
        )
    elif gate_type == "tab2":
        gate_pass = bool(p95_ms <= TAB2_P95_LIMIT_MS)
    else:
        raise ValueError(f"Unsupported gate_type: {gate_type}")
    return {
        "n": int(arr.size),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(median_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "max_ms": round(max_ms, 2),
        "fps_median": round(1000.0 / median_ms, 2) if median_ms > 0.0 else None,
        "gate_type": gate_type,
        "gate_pass": gate_pass,
    }


def _make_synthetic_frame_jpeg(width: int = 640, height: int = 480) -> bytes:
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    cx = width // 2
    cv2.circle(img, (cx, 110), 34, (65, 85, 110), -1)
    cv2.rectangle(img, (cx - 48, 150), (cx + 48, 295), (50, 95, 130), -1)
    cv2.line(img, (cx - 48, 165), (cx - 95, 285), (50, 95, 130), 20)
    cv2.line(img, (cx + 48, 165), (cx + 95, 285), (50, 95, 130), 20)
    cv2.line(img, (cx - 24, 295), (cx - 28, 430), (45, 70, 95), 24)
    cv2.line(img, (cx + 24, 295), (cx + 28, 430), (45, 70, 95), 24)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("Failed to encode synthetic JPEG frame")
    return buf.tobytes()


def _make_synthetic_xray_png(width: int = 512, height: int = 1024) -> tuple[str, bytes, str]:
    img = np.full((height, width), 28, dtype=np.uint8)
    rng = np.random.default_rng(42)
    ys = np.linspace(120, height - 120, 17).astype(int)
    for idx, y in enumerate(ys):
        x = int(width // 2 + 18.0 * np.sin(idx / 3.0))
        cv2.rectangle(img, (x - 36, y - 16), (x + 36, y + 16), 190, -1)
    noise = rng.normal(0, 6, img.shape)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", noisy)
    if not ok:
        raise RuntimeError("Failed to encode synthetic X-ray PNG")
    return "synthetic_xray.png", buf.tobytes(), "image/png"


def _load_frame_bytes(frame_image: Path | None) -> tuple[bytes, bool, str]:
    if frame_image is not None:
        raw = frame_image.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or not img.size:
            raise ValueError(f"Could not decode --frame-image: {frame_image}")
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError(f"Failed to re-encode --frame-image to JPEG: {frame_image}")
        return buf.tobytes(), False, str(frame_image)
    return _make_synthetic_frame_jpeg(), True, "synthetic_silhouette_640x480.jpg"


def _discover_xray_inputs(xray_images: list[Path] | None) -> tuple[list[tuple[str, Path, str]], bool]:
    if xray_images is not None:
        chosen = xray_images
    else:
        for base in (REPO_ROOT / "dataset" / "AASCE" / "train", REPO_ROOT / "data" / "aasce"):
            chosen = [base / fname for fname in DEFAULT_AASCE_IMAGES]
            if all(p.is_file() for p in chosen):
                break
    if not chosen or not all(p.is_file() for p in chosen):
        raise ValueError("Incomplete X-ray inputs; refusing silent image substitution")
    items = []
    for path in chosen:
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        items.append((path.name, path, mime))
    return items, False


def _ort_threads(obj: Any) -> int | None:
    session = getattr(obj, "session", getattr(obj, "_session", obj))
    if session is None or not hasattr(session, "get_session_options"):
        return None
    try:
        return int(session.get_session_options().intra_op_num_threads)
    except Exception:
        return None


def _collect_provenance(registry: Any, power_mode: str) -> dict[str, Any]:
    paths = getattr(registry, "paths", {}) or {}
    models_info: dict[str, Any] = {}
    for key in ("tab1_gait", "tab2_xray", "tab3_calibrator", "tab3_ft1_geometry", "tab3_ft1_residual"):
        p = Path(paths[key]) if key in paths else None
        if p is not None:
            models_info[key] = {
                "path": str(p),
                "exists": p.is_file(),
                "sha256": _sha256_file(p),
            }
    threads: dict[str, int | None] = {}
    for label, getter in (
        ("tab1_gait", "get_gait_model"),
        ("tab2_xray", "get_xray_model"),
        ("tab3_calibrator", "get_calibrator_model"),
    ):
        threads[label] = _ort_threads(getattr(registry, getter)())
    for key, sess in zip(("tab3_ft1_geometry", "tab3_ft1_residual"), registry.get_ft1_sessions() or ()):
        threads[key] = _ort_threads(sess)
    import onnxruntime as ort
    manifest = REPO_ROOT / "models/models_manifest.json"
    known = {m["sha256"]: m["id"] for m in json.loads(manifest.read_text("utf8"))["models"]}
    for info in models_info.values():
        info["manifest_id"] = known.get(info["sha256"])
    pose = REPO_ROOT / "models/mediapipe/pose_landmarker_full.task"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "source_sha256": {p: _sha256_file(REPO_ROOT / p) for p in (
            "scripts/benchmark_e2e_web.py", "web/app.py", "web/model_registry.py", "web/routes_ws.py")},
        "ort_version": ort.__version__,
        "pose": {"variant": "full", "cpu_threads": 3, "sha256": _sha256_file(pose)},
        "power_start": _power_source(),
        "transport": "in-process FastAPI TestClient; no browser/network/camera",
        "memory": "MiB; rss_mb_peak sampled after responses; process_peak_rss_mb lifetime incl. previous endpoints",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "power_mode": power_mode,
        "models": models_info,
        "ort_intra_op_threads": threads,
    }


def benchmark_pass1_ws(
    registry: Any,
    *,
    ws_path: str,
    config_msg: dict[str, Any],
    frame_jpeg: bytes,
    warmup: int = 10,
    frames: int = 100,
    synthetic_input: bool = True,
    input_label: str = "synthetic_silhouette_640x480.jpg",
) -> dict[str, Any]:
    """Benchmark Pass 1 WebSocket frame processing latency and RSS memory."""
    from fastapi.testclient import TestClient
    from web.app import create_app

    rss_start = get_process_rss_mb()
    rss_peak = rss_start
    samples_ms: list[float] = []
    errors = warmup_errors = posed = accepted = completed = 0
    tab3 = ws_path == "/ws/tab3/coach"
    expected = "tab3_frame" if tab3 else "tab1_frame"

    with TestClient(create_app(registry)) as client, client.websocket_connect(ws_path) as ws:
        cfg = dict(config_msg)
        if "session_token" not in cfg:
            guest = client.post("/api/auth/guest")
            guest.raise_for_status()
            cfg["session_token"] = guest.json()["session_token"]
        ws.send_json(cfg)
        ack = ws.receive_json()
        if ack.get("type") != "config_ack":
            raise RuntimeError("WebSocket configuration failed")

        for i in range(warmup + frames):
            t0 = perf_counter()
            ws.send_bytes(frame_jpeg)
            resp = ws.receive_json()
            elapsed_ms = (perf_counter() - t0) * 1000.0
            invalid = resp.get("type") != expected
            if i < warmup:
                warmup_errors += int(invalid)
            if i >= warmup:
                errors += int(invalid)
                posed += int(resp.get("pose_frame") is not None)
                ok = (resp.get("quality_gate") or {}).get("accepted") is True
                accepted += int(ok)
                processed = (bool(resp.get("coach")) and len(resp.get("angles_deg") or {}) == 9
                             if tab3 else bool(resp.get("fsm")))
                completed += int(not invalid and ok and processed)
                samples_ms.append(elapsed_ms)
                cur_rss = get_process_rss_mb()
                if cur_rss is not None and (rss_peak is None or cur_rss > rss_peak):
                    rss_peak = cur_rss

    rss_end = get_process_rss_mb()
    summary = summarize_latencies(samples_ms, gate_type="pass1")
    summary.update(
        {
            "endpoint": ws_path,
            "warmup": warmup,
            "error_frames": errors,
            "warmup_errors": warmup_errors,
            "pose_frames": posed,
            "quality_accepted_frames": accepted,
            "completed_frames": completed,
            "baseline_badge": ack.get("baseline_badge"),
            "input_sha256": sha256(frame_jpeg).hexdigest(),
            "timing_scope": "pre-encoded JPEG send_bytes to receive_json, including rejected frames",
            "process_peak_rss_mb": get_process_rss_mb(peak=True),
            "synthetic_input": synthetic_input,
            "input_source": input_label,
            "rss_mb_start": rss_start,
            "rss_mb_peak": rss_peak,
            "rss_mb_end": rss_end,
            "raw_samples_ms": samples_ms,
        }
    )
    # Keep the locked numerical gate separate from evidence of path coverage.
    summary["full_path_observed"] = errors == 0 and completed == frames and frames > 0
    return summary


def benchmark_tab2_http(
    registry: Any,
    *,
    xray_items: list[tuple[str, bytes | Path, str]],
    warmup: int = 5,
    runs: int = 30,
    synthetic_input: bool = False,
) -> dict[str, Any]:
    """Benchmark Tab 2 multipart HTTP upload -> PII -> CLAHE -> HRNet -> Cobb."""
    from fastapi.testclient import TestClient
    from web.app import create_app

    rss_start = get_process_rss_mb()
    rss_peak = rss_start
    samples_ms: list[float] = []
    errors = warmup_errors = completed = inferred = redacted = 0
    scopes: Counter[str] = Counter()
    no_cobb: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    file_input = all(isinstance(item[1], Path) for item in xray_items)

    with TestClient(create_app(registry)) as client:
        guest = client.post("/api/auth/guest")
        guest.raise_for_status()
        client.headers["X-Session-Token"] = guest.json()["session_token"]
        for i in range(warmup + runs):
            fname, source, mime = xray_items[i % len(xray_items)]
            t0 = perf_counter()
            raw_bytes = source.read_bytes() if isinstance(source, Path) else source
            resp = client.post(
                "/api/tab2/xray",
                files={"file": (fname, raw_bytes, mime)},
                data={"apply_clahe": "true", "apply_pii_redaction": "true"},
            )
            result = resp.json() if resp.status_code == 200 else {}
            elapsed_ms = (perf_counter() - t0) * 1000.0
            invalid = resp.status_code != 200
            if i < warmup:
                warmup_errors += int(invalid)
            if i >= warmup:
                errors += int(invalid)
                counts[fname] += 1
                scopes[str(result.get("film_scope_status", "ERROR"))] += 1
                has_points = len(result.get("landmarks_norm") or []) == 68
                inferred += int(has_points)
                redacted += int(result.get("pii_redaction_applied") is True)
                cobb = (result.get("cobb_angles_deg") or {}).get("cobb_max")
                if cobb is None or not np.isfinite(cobb):
                    no_cobb.append({
                        "run": i - warmup, "filename": fname, "http_status": resp.status_code,
                        "reason": result.get("warning_code") or result.get("film_scope_status") or "NO_COBB",
                        "quality_reasons": (result.get("quality_gate") or {}).get("rejection_reasons", []),
                        "warnings": result.get("warnings", []),
                    })
                completed += int(has_points and result.get("landmarks_68_present") is True
                                 and cobb is not None and np.isfinite(cobb))
                samples_ms.append(elapsed_ms)
                cur_rss = get_process_rss_mb()
                if cur_rss is not None and (rss_peak is None or cur_rss > rss_peak):
                    rss_peak = cur_rss

    rss_end = get_process_rss_mb()
    summary = summarize_latencies(samples_ms, gate_type="tab2")
    summary.update(
        {
            "endpoint": "POST /api/tab2/xray",
            "warmup": warmup,
            "error_runs": errors,
            "warmup_errors": warmup_errors,
            "runs_by_image": dict(counts),
            "film_scopes": dict(scopes),
            "no_cobb": no_cobb,
            "landmark_runs": inferred,
            "cobb_runs": completed,
            "pii_applied_runs": redacted,
            "apply_clahe": True,
            "file_read_timed": file_input,
            "input_sha256": {name: _sha256_file(src) if isinstance(src, Path) else sha256(src).hexdigest()
                             for name, src, _ in xray_items},
            "process_peak_rss_mb": get_process_rss_mb(peak=True),
            "synthetic_input": synthetic_input,
            "images": [item[0] for item in xray_items],
            "rss_mb_start": rss_start,
            "rss_mb_peak": rss_peak,
            "rss_mb_end": rss_end,
            "raw_samples_ms": samples_ms,
        }
    )
    summary["full_path_observed"] = not synthetic_input and file_input and errors == 0 and completed == runs and runs > 0
    return summary


OPERATOR_CHECKLIST = [
    "Focus Studio live webcam Pass 1: confirm real lighting, full body in frame, record end-to-end timing export.",
    "Audio check: confirm Vietnamese voice prompt and beep/chime are audible on laptop speakers.",
    "Tab 2 battery check: unplug charger, verify Windows battery mode, run --mode tab2 --power-mode battery.",
    "Tab 3 real rep check: perform 1 short set (e.g., Squats), compare actual rep count against FSM rep counter.",
    "Scope note: solo n=1 locked for Capstone SP27; 20-30 multi-volunteer study remains deferred / UNVERIFIED.",
]


def _print_summary(report: dict[str, Any]) -> None:
    print(f"Branch 5C E2E Benchmark | HEAD={report['provenance']['git_head']} | power={report['provenance']['power_mode']}")
    for name, sec in report["benchmarks"].items():
        gate_label = "PASS" if sec["gate_pass"] else "FAIL"
        syn = "synthetic" if sec["synthetic_input"] else "real"
        print(
            f"  [latency={gate_label}, full_path={sec['full_path_observed']}] {name} ({syn}, n={sec['n']}): "
            f"mean={sec['mean_ms']}ms median={sec['median_ms']}ms p95={sec['p95_ms']}ms "
            f"max={sec['max_ms']}ms sampled_peak_rss={sec['rss_mb_peak']}MiB"
        )
    print("Operator Checklist (UNVERIFIED until physically executed):")
    for idx, item in enumerate(OPERATOR_CHECKLIST, 1):
        print(f"  {idx}. {item}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Branch 5C E2E Web Latency & RSS Benchmark (0 GPU).")
    parser.add_argument("--mode", choices=("pass1", "tab2", "all"), default="all")
    parser.add_argument("--power-mode", choices=("ac", "battery", "unknown"), default="ac")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--xray-runs", type=int, default=30)
    parser.add_argument("--xray-warmup", type=int, default=5)
    parser.add_argument("--frame-image", type=Path, default=None)
    parser.add_argument("--xray-images", type=Path, nargs="*", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if min(args.frames, args.xray_runs) <= 0 or min(args.warmup, args.xray_warmup) < 0:
        parser.error("Measured counts must be positive and warmups nonnegative")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    from web.model_registry import ModelRegistry

    out_path = args.output_json or (REPO_ROOT / "results" / "branch5c" / f"benchmark_e2e_web_{args.power_mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pb_bench5c_", ignore_cleanup_errors=True) as tmp_dir:
        registry = ModelRegistry(db_path=Path(tmp_dir) / "bench.db")
        try:
            provenance = _collect_provenance(registry, args.power_mode)
            if args.power_mode != "unknown" and provenance["power_start"] not in ("unknown", args.power_mode):
                raise RuntimeError("Requested power mode differs from observed power source")
            benchmarks: dict[str, Any] = {}

            if args.mode in ("pass1", "all"):
                frame_jpeg, frame_syn, frame_label = _load_frame_bytes(args.frame_image)
                benchmarks["tab1_pass1_ws"] = benchmark_pass1_ws(
                    registry,
                    ws_path="/ws/tab1/posture",
                    config_msg={"type": "config", "debug_timing": True},
                    frame_jpeg=frame_jpeg,
                    warmup=args.warmup,
                    frames=args.frames,
                    synthetic_input=frame_syn,
                    input_label=frame_label,
                )
                benchmarks["tab3_pass1_ws"] = benchmark_pass1_ws(
                    registry,
                    ws_path="/ws/tab3/coach",
                    config_msg={
                        "type": "config",
                        "exercise_id": 2,
                        "target_reps": 8,
                        "cobb_deg": 22.0,
                        "use_calibrator": True,
                        "advisory_acknowledged": True,
                    },
                    frame_jpeg=frame_jpeg,
                    warmup=args.warmup,
                    frames=args.frames,
                    synthetic_input=frame_syn,
                    input_label=frame_label,
                )

            if args.mode in ("tab2", "all"):
                xray_items, xray_syn = _discover_xray_inputs(args.xray_images)
                benchmarks["tab2_http_xray"] = benchmark_tab2_http(
                    registry,
                    xray_items=xray_items,
                    warmup=args.xray_warmup,
                    runs=args.xray_runs,
                    synthetic_input=xray_syn,
                )
        finally:
            close_fn = getattr(registry.store, "close", None)
            if callable(close_fn):
                close_fn()

    provenance["power_end"] = _power_source()
    provenance["power_confirmed"] = args.power_mode != "unknown" and (
        provenance["power_start"] == provenance["power_end"] == args.power_mode)
    report = {
        "schema_version": "branch5c_e2e_v2",
        "provenance": provenance,
        "gates": {
            "scope": "gate_pass is latency only. Check full_path_observed, errors and input before interpretation. No live webcam gate decision.",
            "pass1_median_mean_ms_lt": PASS1_MEDIAN_MEAN_LIMIT_MS,
            "pass1_p95_ms_lt": PASS1_P95_LIMIT_MS,
            "tab2_p95_ms_le": TAB2_P95_LIMIT_MS,
        },
        "benchmarks": benchmarks,
        "operator_checklist": OPERATOR_CHECKLIST,
        "unverified_physical_checks": [
            "real_webcam_focus_studio_capture",
            "laptop_speaker_vietnamese_audio_and_beep",
            "unplugged_battery_operator_check",
            "tab3_real_human_rep_count_accuracy",
            "multi_volunteer_20_30_study_deferred",
        ],
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(report)
    print(f"Saved report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
