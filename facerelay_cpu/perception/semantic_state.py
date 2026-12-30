from dataclasses import dataclass
from typing import Mapping
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel, validate_schema


@dataclass(frozen=True)
class SemanticState:
    values: np.ndarray
    timestamp_us: int
    detected: bool = True

    def __post_init__(self) -> None:
        values = np.array(self.values, dtype=np.float64, copy=True)
        if values.ndim != 1 or not 1 <= len(values) <= 128 or not np.isfinite(values).all():
            raise CodecError("Semantic state must be a finite one-dimensional array of 1..128 values.")
        if not isinstance(self.timestamp_us, int) or not 0 <= self.timestamp_us < 2**64:
            raise CodecError("Timestamp must be a nonnegative uint64 number of microseconds.")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)

    def as_dict(self, channels: tuple[Channel, ...]) -> dict[str, float]:
        if len(channels) != len(self.values):
            raise CodecError("State and schema lengths differ.")
        return {c.name: float(v) for c, v in zip(channels, self.values)}


def normalize(values: np.ndarray, channels: tuple[Channel, ...]) -> np.ndarray:
    validate_schema(channels)
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(channels),):
        raise CodecError("State and channel schema lengths differ.")
    lower = np.array([c.minimum for c in channels])
    upper = np.array([c.maximum for c in channels])
    return np.clip(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), lower, upper)


def from_mapping(values: Mapping[str, float], channels: tuple[Channel, ...],
                 timestamp_us: int, detected: bool = True) -> SemanticState:
    missing = [c.name for c in channels if c.name not in values]
    if missing:
        raise CodecError("Missing semantic values: " + ", ".join(missing))
    return SemanticState(normalize(np.array([values[c.name] for c in channels]), channels),
                         timestamp_us, detected)
