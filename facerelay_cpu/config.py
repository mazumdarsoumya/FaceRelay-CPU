from dataclasses import asdict, dataclass, field
import math

from facerelay_cpu.errors import CodecError


@dataclass(frozen=True)
class CodecConfig:
    quant_bits: int = 6
    pose_bits: int = 7
    channel_set: str = "EXPRESSION_POSE"
    custom_channels: tuple[str, ...] = ()
    intra_interval: int = 30
    change_threshold: int = 1
    channel_thresholds: dict[str, int] = field(default_factory=dict)
    entropy: str = "huffman"
    coding: str = "delta"
    smoothing: str = "ema"
    ema_alpha: float = 0.65
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.03
    receiver_smoothing: str = "none"
    concealment: str = "hold"
    fps: float = 30.0

    def __post_init__(self) -> None:
        if self.quant_bits not in range(4, 9) or self.pose_bits not in range(4, 9):
            raise CodecError("Quantization bits must be one of 4, 5, 6, 7, 8.")
        if self.intra_interval < 0 or self.intra_interval > 1_000_000:
            raise CodecError("Intra interval must be 0..1000000; 0 disables periodic refresh.")
        if self.change_threshold < 0 or any(v < 0 for v in self.channel_thresholds.values()):
            raise CodecError("Change thresholds must be nonnegative integer token steps.")
        if self.entropy not in ("none", "huffman") or self.coding not in ("raw", "full", "delta"):
            raise CodecError("Use entropy none/huffman and coding raw/full/delta.")
        if self.smoothing not in ("none", "ema", "one-euro"):
            raise CodecError("Smoothing must be none, ema, or one-euro.")
        if self.receiver_smoothing not in ("none", "ema", "one-euro"):
            raise CodecError("Receiver smoothing must be none, ema, or one-euro.")
        if self.concealment not in ("hold", "decay", "velocity"):
            raise CodecError("Concealment must be hold, decay, or velocity.")
        if not math.isfinite(self.fps) or not 0 < self.fps <= 240:
            raise CodecError("FPS must be finite and in (0, 240].")
        if not math.isfinite(self.ema_alpha) or not 0 < self.ema_alpha <= 1:
            raise CodecError("EMA alpha must be in (0, 1].")
        if not math.isfinite(self.one_euro_min_cutoff) or self.one_euro_min_cutoff <= 0:
            raise CodecError("One Euro minimum cutoff must be positive.")
        if not math.isfinite(self.one_euro_beta) or self.one_euro_beta < 0:
            raise CodecError("One Euro beta must be nonnegative.")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class NetworkConfig:
    packet_loss: float = 0.0
    jitter_ms: float = 0.0
    delay_ms: float = 0.0
    reorder_probability: float = 0.0
    burst_loss: int = 1
    corruption: float = 0.0
    playout_ms: float = 60.0
    seed: int = 42
    capacity: int = 256

    def __post_init__(self) -> None:
        for value in (self.packet_loss, self.reorder_probability, self.corruption):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise CodecError("Network probabilities must be in [0, 1].")
        for value in (self.jitter_ms, self.delay_ms, self.playout_ms):
            if not math.isfinite(value) or not 0 <= value <= 10000:
                raise CodecError("Network delays must be finite and in [0, 10000] ms.")
        if not 1 <= self.burst_loss <= 10000 or not 4 <= self.capacity <= 4096:
            raise CodecError("Burst length must be 1..10000 and capacity 4..4096.")

    def to_dict(self) -> dict:
        return asdict(self)
