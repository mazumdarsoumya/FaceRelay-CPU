import math
import numpy as np

from facerelay_cpu.config import CodecConfig
from facerelay_cpu.errors import CodecError


class CausalSmoother:
    def __init__(self, method: str = "none", alpha: float = 0.65,
                 min_cutoff: float = 1.0, beta: float = 0.03) -> None:
        if method not in ("none", "ema", "one-euro"):
            raise CodecError("Unknown causal smoother.")
        self.method, self.alpha, self.min_cutoff, self.beta = method, alpha, min_cutoff, beta
        self.filtered = None
        self.previous = None
        self.derivative = None
        self.timestamp = None

    @classmethod
    def from_config(cls, config: CodecConfig, receiver: bool = False) -> "CausalSmoother":
        return cls(config.receiver_smoothing if receiver else config.smoothing, config.ema_alpha,
                   config.one_euro_min_cutoff, config.one_euro_beta)

    def update(self, values: np.ndarray, timestamp_us: int, reset: bool = False) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if self.filtered is None or reset:
            self.filtered = values.copy()
            self.previous = values.copy()
            self.derivative = np.zeros_like(values)
            self.timestamp = timestamp_us
            return values.copy()
        if timestamp_us <= self.timestamp:
            raise CodecError("Causal smoothing requires increasing timestamps.")
        dt = (timestamp_us - self.timestamp) / 1_000_000
        if self.method == "ema":
            self.filtered += self.alpha * (values - self.filtered)
        elif self.method == "one-euro":
            derivative_alpha = 1 / (1 + 1 / (2 * math.pi * dt))
            self.derivative += derivative_alpha * ((values - self.previous) / dt - self.derivative)
            cutoff = self.min_cutoff + self.beta * np.abs(self.derivative)
            alpha = 1 / (1 + 1 / (2 * math.pi * cutoff * dt))
            self.filtered += alpha * (values - self.filtered)
        else:
            self.filtered = values.copy()
        self.previous = values.copy()
        self.timestamp = timestamp_us
        return self.filtered.copy()
