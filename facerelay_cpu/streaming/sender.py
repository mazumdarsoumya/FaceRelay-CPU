from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np

from facerelay_cpu.coding.entropy import compress
from facerelay_cpu.coding.temporal import TemporalEncoder
from facerelay_cpu.config import CodecConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import SemanticState, normalize
from facerelay_cpu.streaming.packet import NO_BASE, Packet, PacketType
from facerelay_cpu.utils.smoothing import CausalSmoother


@dataclass
class EncodedFrame:
    packet: Packet
    data: bytes
    reference: SemanticState
    tokens: np.ndarray
    raw_bytes: int
    quantized_bytes: int
    temporal_bytes: int
    changed_channels: int
    encode_ms: float
    entropy_ms: float
    packetization_ms: float


class Sender:
    def __init__(self, channels: tuple[Channel, ...], config: CodecConfig) -> None:
        self.channels, self.config = channels, config
        self.temporal = TemporalEncoder(channels, config)
        self.smoother = CausalSmoother.from_config(config)
        self.sequence = 0
        self.last_timestamp = -1

    def encode(self, state: SemanticState) -> EncodedFrame:
        if state.timestamp_us <= self.last_timestamp:
            raise CodecError("Sender timestamps must increase strictly.")
        start = perf_counter_ns()
        values = self.smoother.update(normalize(state.values, self.channels), state.timestamp_us)
        kind, payload, changed, tokens = self.temporal.encode(values, self.sequence)
        quantized = self.temporal.pack_full(self.temporal.quantizer.encode(values))
        reference = SemanticState(values, state.timestamp_us, state.detected)
        encoded_at = perf_counter_ns()
        wire_payload, compressed = compress(payload, self.config.entropy)
        entropy_at = perf_counter_ns()
        base = NO_BASE if kind in (PacketType.INTRA, PacketType.RAW_FLOAT) else self.sequence - 1
        packet = Packet(kind, self.sequence, base, state.timestamp_us, wire_payload, compressed, state.detected)
        data = packet.to_bytes()
        packet_at = perf_counter_ns()
        self.sequence += 1
        self.last_timestamp = state.timestamp_us
        return EncodedFrame(packet, data, reference, tokens, len(np.asarray(state.values, dtype=">f4").tobytes()),
                            len(quantized), len(payload), changed,
                            (encoded_at - start) / 1e6, (entropy_at - encoded_at) / 1e6,
                            (packet_at - entropy_at) / 1e6)

    def end_packet(self) -> Packet:
        timestamp = max(0, self.last_timestamp) + round(1_000_000 / self.config.fps)
        return Packet(PacketType.END, self.sequence, NO_BASE, timestamp, detected=False)
