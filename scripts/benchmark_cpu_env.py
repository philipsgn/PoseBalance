import ctypes
import importlib
import os
import platform
import subprocess
import sys
import time


def get_windows_cpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or "UNKNOWN_CPU"


def get_total_ram_gb() -> str:
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return f"{mem.ullTotalPhys / (1024 ** 3):.2f} GB"
    except Exception:
        pass
    return "UNVERIFIED"


def check_packages(pkgs: tuple[str, ...]) -> dict[str, str]:
    status = {}
    for pkg in pkgs:
        try:
            mod = importlib.import_module(pkg)
            status[pkg] = getattr(mod, "__version__", "INSTALLED (no __version__)")
        except Exception:
            status[pkg] = "NOT_INSTALLED"
    return status


def benchmark_mediapipe_if_available(pkg_status: dict[str, str]):
    if pkg_status.get("mediapipe") == "NOT_INSTALLED" or pkg_status.get("numpy") == "NOT_INSTALLED":
        print("MEDIAPIPE_BENCHMARK: UNVERIFIED (mediapipe/numpy not installed in current Python env)")
        return
    try:
        import mediapipe as mp
        import numpy as np

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
            print("MEDIAPIPE_BENCHMARK: UNVERIFIED (mediapipe.solutions.pose unavailable in this build)")
            return

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1) as pose:
            for _ in range(5):
                pose.process(frame)
            t0 = time.perf_counter()
            n_frames = 30
            for _ in range(n_frames):
                pose.process(frame)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_frames
            print(f"MEDIAPIPE_BENCHMARK (640x480 model_complexity=1, CPU): {elapsed_ms:.2f} ms/frame ({1000.0/elapsed_ms:.1f} FPS)")
    except Exception as exc:
        print(f"MEDIAPIPE_BENCHMARK: UNVERIFIED (runtime error: {exc})")


def main():
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"OS: {platform.platform()}")
    print(f"CPU_Model: {get_windows_cpu_name()}")
    print(f"Logical_Cores: {os.cpu_count()}")
    print(f"Total_RAM: {get_total_ram_gb()}")

    pkgs = ("numpy", "cv2", "mediapipe", "onnxruntime", "torch", "ultralytics", "mmpose")
    pkg_status = check_packages(pkgs)
    for k, v in pkg_status.items():
        print(f"Package[{k}]: {v}")

    benchmark_mediapipe_if_available(pkg_status)
    print("RTMPOSE_BENCHMARK: UNVERIFIED (requires RTMPose ONNX weights + detector end-to-end check)")


if __name__ == "__main__":
    main()
