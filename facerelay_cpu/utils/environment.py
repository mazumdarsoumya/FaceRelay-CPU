import importlib.metadata
import importlib.util
import platform
import shutil
import sys

from facerelay_cpu.utils.assets import default_model_path
from facerelay_cpu.version import __version__


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info() -> dict:
    return {"codec_version": __version__, "python": platform.python_version(),
            "os": platform.system(), "os_release": platform.release(), "architecture": platform.machine(),
            "apple_silicon": sys.platform == "darwin" and platform.machine() == "arm64",
            "numpy": package_version("numpy"), "Pillow": package_version("Pillow"),
            "mediapipe": package_version("mediapipe"),
            "opencv": package_version("opencv-python") or package_version("opencv-python-headless"),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "selected_backend": "CPU / NumPy; MediaPipe CPU delegate for perception"}


def doctor_info(camera: bool = False, model=None) -> dict:
    from facerelay_cpu.utils.selftest import run_self_test
    result = environment_info()
    result["model_available"] = (model or default_model_path()).is_file()
    result["camera"] = "not probed; use doctor --camera to explicitly open and release camera 0"
    if camera:
        from facerelay_cpu.media.video import require_cv2
        cv2 = require_cv2()
        capture = cv2.VideoCapture(0)
        result["camera"] = "available" if capture.isOpened() else "unavailable; check permission and device index"
        capture.release()
    result["torch"] = package_version("torch")
    result["cuda_available"] = False
    result["mps_available"] = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
            result["cuda_available"] = bool(torch.cuda.is_available())
            result["mps_available"] = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        except (ImportError, RuntimeError, OSError):
            result["torch_status"] = "installed but could not load; the codec does not require it"
    result["self_test"] = run_self_test()
    from facerelay_cpu.renderer.portrait.selftest import run_portrait_selftest
    from facerelay_cpu.renderer.portrait.config import RENDERER_VERSION
    result["portrait"] = {"renderer": "deterministic CPU", "renderer_version": RENDERER_VERSION,
        "comparison_protocol": "same SCL1 + same profile; frozen V2.1 baseline included",
        "live_reference": "current webcam capture or explicitly supplied user image; fixtures blocked",
        "persistent_reference_cache_default": "disabled", "available": True,
                          "custom_training_required": False, "fine_tuning_required": False,
                          "identity_training_required": False, "renderer_training_required": False,
                          "cpu_supported": True, "gpu_required": False, "cuda_required": False,
                          "mps_required": False,
                          "reference_preprocessing": "ready" if result["model_available"] and result["mediapipe"] else "install perception extra and model for new photographs; prepared profiles and fixtures work offline",
                          "video_writer_available": result["ffmpeg_available"] or bool(result["opencv"]),
                          "self_test": run_portrait_selftest()}
    result["perception_setup"] = "ready for integration testing" if result["model_available"] and result["mediapipe"] == "0.10.32" and result["opencv"] else "python -m pip install -e '.[perception]'; facerelay_cpu model"
    return result
