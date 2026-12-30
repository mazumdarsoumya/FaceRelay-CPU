import importlib.util
from pathlib import Path
import shutil
import subprocess
from typing import Iterator
import numpy as np

from facerelay_cpu.errors import MediaError


def require_cv2():
    try:
        import cv2
        return cv2
    except (ImportError, OSError) as exc:
        raise MediaError("OpenCV is unavailable. Install: python -m pip install -e '.[perception]'") from exc


class VideoSource:
    def __init__(self, source: str | int, fps: float | None = None) -> None:
        self.cv2 = require_cv2()
        self.camera = isinstance(source, int)
        self.capture = self.cv2.VideoCapture(source)
        if not self.capture.isOpened():
            message = "Camera cannot open. Check camera index and macOS Camera permission for Terminal." if self.camera else "Input video cannot decode. Check the file and its installed OpenCV/FFmpeg codec support."
            raise MediaError(message)
        measured = self.capture.get(self.cv2.CAP_PROP_FPS)
        self.fps = fps or (measured if np.isfinite(measured) and 0 < measured <= 240 else 30.0)
        self.capture.set(self.cv2.CAP_PROP_BUFFERSIZE, 1)

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self.capture.read()
            if not ok:
                return
            yield self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.capture.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class VideoWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = size
        self.process = None
        self.writer = None
        self.cv2 = None
        self.backend = ""
        if importlib.util.find_spec("cv2") is not None:
            self.cv2 = require_cv2()
            code = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.writer = self.cv2.VideoWriter(str(self.path), self.cv2.VideoWriter_fourcc(*code), fps, size)
            if self.writer.isOpened():
                self.backend = "opencv-" + code
                return
            self.writer.release()
            self.writer = None
        executable = shutil.which("ffmpeg")
        if executable:
            codec = ["-c:v", "mpeg4", "-q:v", "4"]
            args = [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps),
                    "-i", "pipe:0", "-an", *codec, "-pix_fmt", "yuv420p", str(self.path)]
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.backend = "ffmpeg-mpeg4"
        else:
            raise MediaError("Video writing requires OpenCV (perception extra) or optional FFmpeg. Use --no-video for the synthetic demo.")

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape != (self.size[1], self.size[0], 3) or rgb.dtype != np.uint8:
            raise MediaError("Rendered video frame has incorrect dimensions or pixel type.")
        if self.writer is not None:
            self.writer.write(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        else:
            try:
                self.process.stdin.write(rgb.tobytes())
            except (BrokenPipeError, OSError) as exc:
                raise MediaError("FFmpeg could not write the output video; try an .avi or .mp4 filename.") from exc

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
        if self.process is not None:
            self.process.stdin.close()
            try:
                status = self.process.wait(timeout=30)
            except subprocess.TimeoutExpired as exc:
                self.process.kill()
                self.process.wait()
                raise MediaError("FFmpeg did not finish within 30 seconds.") from exc
            if status != 0:
                raise MediaError("FFmpeg video output failed.")

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
