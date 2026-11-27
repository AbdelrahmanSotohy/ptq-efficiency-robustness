"""Record hardware and software versions (no user names, host names or paths)."""
from __future__ import annotations

import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import psutil

PACKAGES = ["torch", "torchvision", "onnx", "onnxruntime", "onnxconverter-common",
            "numpy", "pandas", "pillow", "pyyaml", "psutil", "matplotlib"]


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def os_name() -> str:
    release = platform.release()
    if sys.platform == "win32":
        # Python can report Windows 11 as "10"; builds >= 22000 are Windows 11.
        try:
            if int(platform.version().split(".")[-1]) >= 22000:
                release = "11"
        except ValueError:
            pass
    return f"{platform.system()} {release} (build {platform.version()})"


def collect() -> dict:
    pkgs = {}
    for p in PACKAGES:
        try:
            pkgs[p] = version(p)
        except PackageNotFoundError:
            pkgs[p] = "not installed"
    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "os": os_name(),
        "python": platform.python_version(),
        "packages": pkgs,
    }
