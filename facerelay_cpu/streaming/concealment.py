import math
import numpy as np

from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import normalize


class Concealer:
    def __init__(self, channels: tuple[Channel, ...], mode: str = "hold") -> None:
        self.channels, self.mode = channels, mode
        self.last = np.zeros(len(channels))
        self.velocity = np.zeros(len(channels))
        self.timestamp = None

    def accept(self, values: np.ndarray, timestamp_us: int, reset: bool = False) -> None:
        if self.timestamp is not None and not reset:
            dt = max((timestamp_us - self.timestamp) / 1e6, 1e-6)
            bounds = np.array([c.maximum - c.minimum for c in self.channels])
            self.velocity = np.clip((values - self.last) / dt, -bounds * 2, bounds * 2)
        else:
            self.velocity.fill(0)
        self.last = values.copy()
        self.timestamp = timestamp_us

    def estimate(self, timestamp_us: int) -> np.ndarray:
        if self.timestamp is None:
            return self.last.copy()
        dt = max(0, (timestamp_us - self.timestamp) / 1e6)
        result = self.last.copy()
        if self.mode == "velocity":
            result += self.velocity * min(dt, 0.15)
        if self.mode in ("decay", "velocity") and dt > 0.25:
            result *= math.exp(-(dt - 0.25) / 0.75)
        return normalize(result, self.channels)
