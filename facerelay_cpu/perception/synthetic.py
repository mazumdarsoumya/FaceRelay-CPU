import math
from typing import Iterator
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import SemanticState, from_mapping


def synthetic_sequence(channels: tuple[Channel, ...], frames: int = 180,
                       fps: float = 30.0, seed: int = 42) -> Iterator[SemanticState]:
    if frames <= 0 or fps <= 0:
        raise CodecError("Synthetic frames and FPS must be positive.")
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(-0.1, 0.1))
    for index in range(frames):
        t = index / fps
        active = min(1.0, max(0.0, (t - 0.35) * 3))
        pulse = lambda offset: max(0.0, 1 - abs(((t + offset) % 2.0) - 1) / 0.10)
        values = {c.name: 0.0 for c in channels}
        motion = {
            "jawOpen": active * (0.5 + 0.45 * math.sin(2 * math.pi * 1.3 * t + phase)),
            "jawLeft": active * max(0, 0.2 * math.sin(t * 2)),
            "jawRight": active * max(0, -0.2 * math.sin(t * 2)),
            "mouthPucker": active * max(0, 0.7 * math.sin(t * 3.2)),
            "mouthFunnel": active * max(0, 0.5 * math.cos(t * 3.2)),
            "mouthSmileLeft": active * max(0, 0.8 * math.sin(t * 1.1)),
            "mouthSmileRight": active * max(0, 0.7 * math.sin(t * 1.1)),
            "mouthUpperUpLeft": active * (0.2 + 0.2 * math.sin(t * 5)),
            "mouthUpperUpRight": active * (0.2 + 0.2 * math.sin(t * 5)),
            "mouthLowerDownLeft": active * (0.2 + 0.2 * math.cos(t * 5)),
            "mouthLowerDownRight": active * (0.2 + 0.2 * math.cos(t * 5)),
            "eyeBlinkLeft": active * pulse(0.0),
            "eyeBlinkRight": active * pulse(0.08),
            "browInnerUp": active * (0.25 + 0.25 * math.sin(t * 1.7)),
            "browOuterUpLeft": active * max(0, 0.45 * math.sin(t * 1.7)),
            "browOuterUpRight": active * max(0, 0.4 * math.sin(t * 1.7)),
            "yaw": active * 28 * math.sin(t * 0.9),
            "pitch": active * 15 * math.sin(t * 1.1),
            "roll": active * 12 * math.sin(t * 1.3),
        }
        values.update({k: v for k, v in motion.items() if k in values})
        yield from_mapping(values, channels, round(index * 1_000_000 / fps))
