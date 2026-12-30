from pathlib import Path
import math
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.media.video import VideoWriter


class TimestampVideoWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise CodecError("Portrait video FPS must be finite and in (0, 240].")
        self.writer = VideoWriter(path, fps, size)
        self.fps = fps
        self.path = path
        self.origin = self.last_timestamp = None
        self.last_frame = None
        self.frames = 0
        self.closed = False

    def _write_until(self, end_us: float) -> None:
        target = math.ceil((end_us-0.500001)*self.fps/1e6-1e-7)
        if target-self.frames > round(60*self.fps):
            raise CodecError("Portrait output timestamp gap exceeds 60 seconds. Split long discontinuous sessions before rendering.")
        while self.frames < target:
            self.writer.write(self.last_frame)
            self.frames += 1

    def submit(self, frame: np.ndarray, timestamp_us: int) -> None:
        if self.closed:
            raise CodecError("Portrait video writer is closed.")
        if frame.dtype != np.uint8 or frame.shape != (self.writer.size[1], self.writer.size[0], 3):
            raise CodecError("Portrait output frame must match the video dimensions and have uint8 RGB pixels.")
        if not isinstance(timestamp_us, int) or timestamp_us < 0:
            raise CodecError("Portrait video timestamp must be a nonnegative integer.")
        if self.last_timestamp is not None and timestamp_us <= self.last_timestamp:
            raise CodecError("Portrait output timestamps must increase.")
        if self.origin is None:
            self.origin = timestamp_us
        else:
            self._write_until(timestamp_us-self.origin)
        self.last_timestamp, self.last_frame = timestamp_us, frame.copy()

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self.last_frame is not None:
                self._write_until(self.last_timestamp-self.origin+1e6/self.fps)
        finally:
            self.writer.close()
            self.closed = True

    @property
    def duration(self) -> float:
        return self.frames/self.fps

    def __enter__(self) -> "TimestampVideoWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
