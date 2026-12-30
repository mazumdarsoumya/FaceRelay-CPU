"""Print the CPU environment and fail if an accelerator is visible."""
import glob
import importlib.metadata as metadata
import json
import os
import platform
import sys

report = {"python": platform.python_version(), "machine": platform.machine(), "cpus": os.cpu_count(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
try:
    report["cpu_model"] = next(line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
except (OSError, StopIteration):
    report["cpu_model"] = platform.processor()
for name in ("numpy", "scipy", "mediapipe", "opencv-python", "Pillow", "pandas", "matplotlib"):
    try:
        report[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        report[name] = None
problems = []
if glob.glob("/dev/nvidia[0-9]*") and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    problems.append("An NVIDIA device is visible. Export CUDA_VISIBLE_DEVICES= first.")
if "torch" in sys.modules or report.get("torch"):
    problems.append("PyTorch is not expected in this project.")
report["accelerator_problems"] = problems
print(json.dumps(report, indent=2))
raise SystemExit(bool(problems))
