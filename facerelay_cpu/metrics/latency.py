import random
import numpy as np


class LatencyAccumulator:
    def __init__(self, capacity: int = 4096) -> None:
        self.count = 0
        self.total = 0.0
        self.maximum = 0.0
        self.samples: list[float] = []
        self.capacity = capacity
        self.rng = random.Random(0)

    def add(self, milliseconds: float | None) -> None:
        if milliseconds is None:
            return
        self.count += 1
        self.total += milliseconds
        self.maximum = max(self.maximum, milliseconds)
        if len(self.samples) < self.capacity:
            self.samples.append(milliseconds)
        else:
            index = self.rng.randrange(self.count)
            if index < self.capacity:
                self.samples[index] = milliseconds

    def summary(self) -> dict:
        return {"count": self.count, "mean_ms": self.total / self.count if self.count else None,
                "p50_ms": float(np.percentile(self.samples, 50)) if self.samples else None,
                "p95_ms": float(np.percentile(self.samples, 95)) if self.samples else None,
                "max_ms": self.maximum if self.count else None,
                "quantiles": "exact" if self.count <= self.capacity else "deterministic_reservoir_4096"}
