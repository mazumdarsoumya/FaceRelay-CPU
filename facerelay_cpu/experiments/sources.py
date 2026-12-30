from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Iterator
import numpy as np

from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.perception.synthetic import synthetic_sequence


@dataclass
class Sample:
    state: SemanticState
    source_rgb: np.ndarray | None = None
    perception_ms: float | None = None
    started_ns: int = 0


def synthetic_samples(channels: tuple[Channel, ...], frames: int, fps: float,
                      seed: int) -> Iterator[Sample]:
    for state in synthetic_sequence(channels, frames, fps, seed):
        yield Sample(state, started_ns=perf_counter_ns())


def video_samples(source, extractor, maximum_frames: int | None = None,
                  camera: bool = False) -> Iterator[Sample]:
    origin = perf_counter_ns()
    for index, rgb in enumerate(source):
        if maximum_frames is not None and index >= maximum_frames:
            return
        start = perf_counter_ns()
        timestamp = (start - origin) // 1000 if camera else round(index * 1e6 / source.fps)
        state = extractor.extract(rgb, timestamp)
        yield Sample(state, rgb, extractor.last_latency_ms, start)


def save_semantic_cache(path: Path, samples: Iterator[Sample], channels: tuple[Channel, ...],
                        fps: float) -> dict:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("wb") as stream:
        for sample in samples:
            import struct
            latency = sample.perception_ms if sample.perception_ms is not None else -1.0
            stream.write(struct.pack("!QBf", sample.state.timestamp_us, sample.state.detected, latency))
            stream.write(np.asarray(sample.state.values, dtype=">f4").tobytes())
            count += 1
    metadata = {"frames": count, "fps": fps, "channels": [c.name for c in channels],
                "record": "big endian uint64 timestamp_us, uint8 detected, float32 perception_ms, N float32 values"}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def cached_samples(path: Path, all_names: list[str], channels: tuple[Channel, ...]) -> Iterator[Sample]:
    import struct
    from facerelay_cpu.errors import CodecError
    indices = [all_names.index(c.name) for c in channels]
    header = struct.Struct("!QBf")
    size = header.size + len(all_names) * 4
    with path.open("rb") as stream:
        while record := stream.read(size):
            if len(record) != size:
                raise CodecError("Truncated local semantic experiment cache.")
            timestamp, detected, latency = header.unpack(record[:header.size])
            values = np.frombuffer(record[header.size:], dtype=">f4").astype(float)[indices]
            yield Sample(SemanticState(values, timestamp, bool(detected)), perception_ms=latency if latency >= 0 else None,
                         started_ns=perf_counter_ns())
