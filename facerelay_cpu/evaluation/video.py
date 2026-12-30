from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Iterator
import numpy as np
from facerelay_cpu.errors import MediaError

@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration_s: float
    bytes: int

def probe_video(path: Path) -> VideoInfo:
    if not Path(path).is_file():
        raise MediaError(f'Evaluation video cannot be read ({Path(path).name!r}).')
    executable = shutil.which('ffprobe')
    if not executable:
        raise MediaError('Video evaluation requires optional FFmpeg/ffprobe on PATH.')
    result = subprocess.run([executable, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate,duration:stream_side_data=rotation:format=duration', '-of', 'json', str(path)], capture_output=True, text=True)
    try:
        data = json.loads(result.stdout)
        stream = data['streams'][0]
        numerator, denominator = map(float, stream['avg_frame_rate'].split('/'))
        fps = numerator / denominator
        duration = float(stream.get('duration', data['format']['duration']))
        width, height = (int(stream['width']), int(stream['height']))
        if any((abs(item.get('rotation', 0)) % 180 == 90 for item in stream.get('side_data_list', []))):
            width, height = (height, width)
        if not math.isfinite(fps + duration) or min(width, height, fps, duration) <= 0:
            raise ValueError('invalid video metadata')
        return VideoInfo(width, height, fps, duration, Path(path).stat().st_size)
    except (ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
        raise MediaError('Evaluation input video cannot be decoded by ffprobe.') from exc

class EvaluationVideo:

    def __init__(self, path: Path, fps: float, size: tuple[int, int], max_frames: int | None=None) -> None:
        self.info = probe_video(path)
        if not math.isfinite(fps) or not 0 < fps <= 120 or min(size) < 32 or (max(size) > 4096):
            raise MediaError('Evaluation FPS must be in (0, 120] and dimensions in [32, 4096].')
        if max_frames is not None and max_frames <= 0:
            raise MediaError('Evaluation maximum frames must be positive.')
        executable = shutil.which('ffmpeg')
        if not executable:
            raise MediaError('Video evaluation requires optional FFmpeg on PATH.')
        self.fps, self.size, self.max_frames = (fps, size, max_frames)
        command = [executable, '-v', 'error', '-threads', '1', '-i', str(path), '-an', '-sn', '-vf', f'fps={fps}:start_time=0:round=near,scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease:flags=lanczos,pad={size[0]}:{size[1]}:(ow-iw)/2:(oh-ih)/2', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1']
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.closed = False

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        width, height = self.size
        count = width * height * 3
        index = 0
        while self.max_frames is None or index < self.max_frames:
            data = self.process.stdout.read(count)
            if not data:
                return
            if len(data) != count:
                raise MediaError('Truncated frame from evaluation video decoder.')
            yield (round(index * 1000000.0 / self.fps), np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy())
            index += 1

    def close(self) -> None:
        if not self.closed:
            self.process.stdout.close()
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait()
            self.closed = True

    def __enter__(self) -> 'EvaluationVideo':
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
