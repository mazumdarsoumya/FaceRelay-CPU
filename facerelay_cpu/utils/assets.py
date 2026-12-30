import hashlib
import os
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

from facerelay_cpu.errors import MediaError


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_NAMES = {"face_detector.tflite", "face_landmarks_detector.tflite", "face_blendshapes.tflite"}
MAX_MODEL_SIZE = 30_000_000


def default_model_path() -> Path:
    if (os.environ.get("FACERELAY_MODEL") or os.environ.get("SEMANTICODEC_MODEL")):
        return Path(os.environ.get("FACERELAY_MODEL") or os.environ["SEMANTICODEC_MODEL"]).expanduser()
    if sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return root / "facerelay-cpu" / "face_landmarker.task"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_model(path: Path, expected_sha256: str | None = None) -> str:
    if not path.is_file():
        raise MediaError("MediaPipe model missing. Run 'facerelay model' or provide --model face_landmarker.task.")
    if not 1_000_000 <= path.stat().st_size <= MAX_MODEL_SIZE:
        raise MediaError("Model asset size is invalid; obtain the upstream Face Landmarker task bundle.")
    try:
        with zipfile.ZipFile(path) as archive:
            if not MODEL_NAMES.issubset(set(archive.namelist())) or archive.testzip() is not None:
                raise MediaError("Model bundle is incomplete or damaged.")
    except zipfile.BadZipFile as exc:
        raise MediaError("Model is not a valid Face Landmarker task bundle.") from exc
    digest = sha256_file(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise MediaError("Model SHA-256 does not match the requested checksum.")
    return digest


def obtain_model(path: Path | None = None, expected_sha256: str | None = None) -> Path:
    path = path or default_model_path()
    checksum_path = path.with_suffix(".sha256")
    if path.exists():
        known = expected_sha256 or (checksum_path.read_text().strip() if checksum_path.exists() else None)
        validate_model(path, known)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as target:
            temporary = Path(target.name)
            with urllib.request.urlopen(MODEL_URL, timeout=30) as source:
                size = 0
                expected_size = int(source.headers.get("Content-Length", "0"))
                while block := source.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_MODEL_SIZE:
                        raise MediaError("Upstream model exceeds the permitted asset size.")
                    target.write(block)
                if expected_size and size != expected_size:
                    raise MediaError("Model download was truncated; retry facerelay model.")
        digest = validate_model(temporary, expected_sha256)
        temporary.replace(path)
        checksum_path.write_text(digest + "\n")
        return path
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MediaError("Model download unavailable. Enable internet for 'facerelay model', or supply the upstream .task file with --model.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
