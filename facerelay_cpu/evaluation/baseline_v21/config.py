from dataclasses import asdict, dataclass
import math

from facerelay_cpu.errors import CodecError


RENDERER_VERSION = "0.2.1"
PROFILE_VERSION = 1
PREPARATION_VERSION = 1


@dataclass(frozen=True)
class PortraitConfig:
    width: int = 384
    height: int = 384
    smoothing: str = "ema"
    alpha: float = 0.72
    yaw_limit: float = 15.0
    pitch_limit: float = 12.0
    roll_limit: float = 15.0
    expression_gain: float = 0.85
    velocity_limit: float = 12.0
    background: str = "reference"
    backend: str = "auto"

    def __post_init__(self) -> None:
        if any(not isinstance(n, int) or n % 2 or not 96 <= n <= 1536 for n in (self.width, self.height)):
            raise CodecError("Portrait output dimensions must be even integers between 96 and 1536.")
        if self.smoothing not in ("none", "ema", "one-euro"):
            raise CodecError("Portrait smoothing must be none, ema, or one-euro.")
        limits = (self.yaw_limit, self.pitch_limit, self.roll_limit)
        if any(not math.isfinite(v) or not 0 < v <= 30 for v in limits):
            raise CodecError("Portrait pose limits must be finite degrees in (0, 30]. Use moderate limits.")
        if not math.isfinite(self.alpha) or not 0 < self.alpha <= 1:
            raise CodecError("Portrait filter alpha must be in (0, 1].")
        if not math.isfinite(self.expression_gain) or not 0 <= self.expression_gain <= 1.5:
            raise CodecError("Portrait expression gain must be in [0, 1.5].")
        if not math.isfinite(self.velocity_limit) or not 0 <= self.velocity_limit <= 100:
            raise CodecError("Portrait expression velocity limit must be in [0, 100]; 0 disables limiting.")
        if self.background not in ("reference", "solid", "blur"):
            raise CodecError("Portrait background must be reference, solid, or blur.")
        if self.backend not in ("auto", "numpy", "opencv"):
            raise CodecError("Portrait sampling backend must be auto, numpy, or opencv.")

    def to_dict(self) -> dict:
        return asdict(self)
