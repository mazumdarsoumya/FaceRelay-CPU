from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.video import EvaluationVideo, probe_video
from facerelay_cpu.media.video import VideoWriter

def comparison_video(inputs: list[Path], names: list[str], output: Path, fps: float, size: tuple[int, int], max_frames: int | None=None) -> dict:
    if len(inputs) != len(names) or not 2 <= len(inputs) <= 4:
        raise CodecError('A qualitative comparison needs two to four matching video/name pairs.')
    infos = [probe_video(p) for p in inputs]
    duration_limit = max_frames / fps if max_frames else float('inf')
    if max((min(i.duration_s, duration_limit) for i in infos)) - min((min(i.duration_s, duration_limit) for i in infos)) > 1 / fps + 0.002:
        raise CodecError('Qualitative videos must have matched duration.')
    if output.resolve() in {Path(p).resolve() for p in inputs}:
        raise CodecError('Comparison output must be separate from its input videos.')
    count = 0
    with ExitStack() as stack:
        readers = [stack.enter_context(EvaluationVideo(p, fps, size, max_frames)) for p in inputs]
        writer = stack.enter_context(VideoWriter(output, fps, (len(inputs) * size[0], size[1] + 40)))
        for records in zip_longest(*readers):
            if any((item is None for item in records)):
                raise CodecError('Qualitative input frame counts differ.')
            times = [item[0] for item in records]
            if len(set(times)) != 1:
                raise CodecError('Qualitative input timestamps differ.')
            canvas = Image.new('RGB', (len(inputs) * size[0], size[1] + 40), 'white')
            draw = ImageDraw.Draw(canvas)
            for index, (record, name) in enumerate(zip(records, names)):
                draw.text((index * size[0] + 6, 6), name, fill='black')
                draw.text((index * size[0] + 6, 23), f'Frame {count} | {times[0] / 1000000.0:.3f} s', fill='black')
                canvas.paste(Image.fromarray(record[1]), (index * size[0], 40))
            writer.write(np.asarray(canvas).copy())
            count += 1
    return {'frames': count, 'fps': fps, 'output_bytes': output.stat().st_size, 'names': names, 'sampling': 'All frames on shared CFR grid; identical aspect-fit and resampling.'}
