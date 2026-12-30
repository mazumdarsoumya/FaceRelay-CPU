from dataclasses import dataclass
import math
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel, ChannelKind, validate_schema
from facerelay_cpu.perception.semantic_state import normalize


@dataclass(frozen=True)
class ScalarQuantizer:
    bits: int = 6

    def __post_init__(self) -> None:
        if self.bits not in range(4, 9):
            raise CodecError("Quantization bits must be 4..8.")

    def encode(self, value: float) -> int:
        if not math.isfinite(value):
            raise CodecError("Cannot quantize NaN or infinity.")
        return math.floor(min(1.0, max(0.0, value)) * (2**self.bits - 1) + 0.5)

    def decode(self, token: int) -> float:
        if not 0 <= token < 2**self.bits:
            raise CodecError("Expression token outside quantizer range.")
        return token / (2**self.bits - 1)


class SemanticQuantizer:
    def __init__(self, channels: tuple[Channel, ...]) -> None:
        from facerelay_cpu.quantization.pose import PoseQuantizer
        validate_schema(channels)
        self.channels = channels
        self.quantizers = [PoseQuantizer(c.bits, c.maximum) if c.kind == ChannelKind.POSE
                           else ScalarQuantizer(c.bits) for c in channels]
        self.minimum = np.array([-(2**(c.bits - 1) - 1) if c.kind == ChannelKind.POSE else 0
                                 for c in channels], dtype=np.int32)
        self.maximum = np.array([(2**(c.bits - 1) - 1) if c.kind == ChannelKind.POSE else 2**c.bits - 1
                                 for c in channels], dtype=np.int32)

    def encode(self, values: np.ndarray) -> np.ndarray:
        values = normalize(values, self.channels)
        return np.array([q.encode(float(v)) for q, v in zip(self.quantizers, values)], dtype=np.int32)

    def validate(self, tokens: np.ndarray) -> np.ndarray:
        tokens = np.asarray(tokens)
        if tokens.shape != self.minimum.shape or not np.issubdtype(tokens.dtype, np.integer):
            raise CodecError("Invalid quantized state shape or token type.")
        if np.any(tokens < self.minimum) or np.any(tokens > self.maximum):
            raise CodecError("Quantized state outside channel bounds.")
        return tokens.astype(np.int32)

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        tokens = self.validate(tokens)
        return np.array([q.decode(int(v)) for q, v in zip(self.quantizers, tokens)])
