from dataclasses import dataclass
from enum import IntEnum
import math

from facerelay_cpu.errors import CodecError


class ChannelKind(IntEnum):
    EXPRESSION = 0
    POSE = 1


BLENDSHAPES = tuple("""
_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight
eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft
eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight
eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose
mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel
mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight
mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower
mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight
mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight
""".split())
POSE_BOUNDS = {"yaw": 90.0, "pitch": 60.0, "roll": 90.0}
EXPRESSION_NAMES = tuple("""
jawOpen jawLeft jawRight mouthClose mouthFunnel mouthPucker mouthSmileLeft
mouthSmileRight mouthFrownLeft mouthFrownRight mouthLowerDownLeft
mouthLowerDownRight mouthUpperUpLeft mouthUpperUpRight mouthStretchLeft
mouthStretchRight mouthPressLeft mouthPressRight mouthRollLower mouthRollUpper
eyeBlinkLeft eyeBlinkRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight
browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
""".split())
CHANNEL_SETS = ("FULL", "MOUTH_ONLY", "MOUTH_EYES", "EXPRESSION", "EXPRESSION_POSE", "CUSTOM")


@dataclass(frozen=True)
class Channel:
    name: str
    kind: ChannelKind = ChannelKind.EXPRESSION
    bits: int = 6
    minimum: float = 0.0
    maximum: float = 1.0

    def __post_init__(self) -> None:
        if not self.name.isascii() or not self.name or len(self.name) > 63:
            raise CodecError("Channel names must be nonempty ASCII, at most 63 characters.")
        if self.kind not in (ChannelKind.EXPRESSION, ChannelKind.POSE):
            raise CodecError("Unsupported channel kind.")
        if self.bits not in range(4, 9):
            raise CodecError("Channel bit depth must be 4..8.")
        if not all(math.isfinite(v) for v in (self.minimum, self.maximum)):
            raise CodecError("Channel bounds must be finite.")
        if self.kind == ChannelKind.EXPRESSION and (self.minimum, self.maximum) != (0.0, 1.0):
            raise CodecError("Expression channels must use [0, 1].")
        if self.kind == ChannelKind.POSE and not (0 < self.maximum <= 180 and self.minimum == -self.maximum):
            raise CodecError("Pose channels must have symmetric bounds within [-180, 180].")


def validate_schema(channels: tuple[Channel, ...]) -> None:
    if not 1 <= len(channels) <= 128:
        raise CodecError("A schema must contain 1..128 channels.")
    if len({c.name for c in channels}) != len(channels):
        raise CodecError("Duplicate semantic channel names.")


def select_channels(name: str = "EXPRESSION_POSE", bits: int = 6, pose_bits: int = 7,
                    custom: tuple[str, ...] = ()) -> tuple[Channel, ...]:
    name = name.upper()
    mouths = tuple(n for n in BLENDSHAPES if n.startswith(("mouth", "jaw")))
    selections = {
        "FULL": BLENDSHAPES + tuple(POSE_BOUNDS),
        "MOUTH_ONLY": mouths,
        "MOUTH_EYES": mouths + tuple(n for n in BLENDSHAPES if n.startswith("eye")),
        "EXPRESSION": EXPRESSION_NAMES,
        "EXPRESSION_POSE": EXPRESSION_NAMES + tuple(POSE_BOUNDS),
        "CUSTOM": tuple(custom),
    }
    if name not in selections:
        raise CodecError("Unknown channel set; use " + ", ".join(CHANNEL_SETS))
    result = []
    for channel_name in selections[name]:
        if channel_name in POSE_BOUNDS:
            bound = POSE_BOUNDS[channel_name]
            result.append(Channel(channel_name, ChannelKind.POSE, pose_bits, -bound, bound))
        elif channel_name in BLENDSHAPES:
            result.append(Channel(channel_name, bits=bits))
        else:
            raise CodecError(f"Unknown MediaPipe semantic channel: {channel_name}")
    validate_schema(tuple(result))
    return tuple(result)


def validate_output_names(actual_names: list[str], channels: tuple[Channel, ...]) -> None:
    if len(set(actual_names)) != len(actual_names):
        raise CodecError("MediaPipe returned duplicate blendshape names.")
    missing = [c.name for c in channels if c.kind == ChannelKind.EXPRESSION and c.name not in actual_names]
    if missing:
        raise CodecError("MediaPipe model schema mismatch; missing channels: " + ", ".join(missing))
