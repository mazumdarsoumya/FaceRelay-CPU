from dataclasses import dataclass
import math

from facerelay_cpu.errors import CodecError


@dataclass(frozen=True)
class PoseQuantizer:
    bits: int = 7
    bound: float = 90.0

    def __post_init__(self) -> None:
        if self.bits not in range(4, 9) or not math.isfinite(self.bound) or self.bound <= 0:
            raise CodecError("Pose requires 4..8 bits and a finite positive angular bound.")

    def encode(self, value: float) -> int:
        if not math.isfinite(value):
            raise CodecError("Cannot quantize nonfinite pose.")
        value = max(-self.bound, min(self.bound, value)) / self.bound
        return int(math.copysign(math.floor(abs(value) * (2**(self.bits - 1) - 1) + 0.5), value))

    def decode(self, token: int) -> float:
        maximum = 2**(self.bits - 1) - 1
        if not -maximum <= token <= maximum:
            raise CodecError("Pose token outside signed range.")
        return token / maximum * self.bound
