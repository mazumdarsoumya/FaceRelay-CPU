from dataclasses import dataclass
import numpy as np

from facerelay_cpu.coding.entropy import decompress
from facerelay_cpu.coding.temporal import TemporalDecoder
from facerelay_cpu.config import CodecConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.streaming.concealment import Concealer
from facerelay_cpu.streaming.packet import NO_BASE, Packet, PacketType
from facerelay_cpu.utils.smoothing import CausalSmoother


@dataclass(frozen=True)
class DecodedFrame:
    state: SemanticState
    synchronized: bool
    concealed: bool
    recovered: bool
    recovery_ms: float | None
    tokens: np.ndarray | None


class DirectMotionDecoder:
    def __init__(self, channels: tuple[Channel, ...], config: CodecConfig | None = None) -> None:
        self.channels = channels
        self.config = config or CodecConfig()
        self.temporal = TemporalDecoder(channels)
        self.concealer = Concealer(channels, self.config.concealment)
        self.smoother = CausalSmoother.from_config(self.config, receiver=True)
        self.synchronized = False
        self.last_accepted = -1
        self.next_sequence = 0
        self.loss_started = None
        self.last_timestamp = -1
        self.missing = self.rejected = self.recoveries = 0

    def step(self, sequence: int, timestamp_us: int, packet: Packet | None) -> DecodedFrame:
        if sequence != self.next_sequence or timestamp_us <= self.last_timestamp:
            raise CodecError("Receiver playout must have contiguous sequences and increasing timestamps.")
        self.next_sequence += 1
        self.last_timestamp = timestamp_us
        recovered = False
        recovery_ms = None
        accepted = False
        if packet is not None:
            independent = packet.kind in (PacketType.INTRA, PacketType.RAW_FLOAT)
            valid_reference = ((independent and packet.base_sequence == NO_BASE) or
                               (not independent and self.synchronized and packet.base_sequence == self.last_accepted))
            if packet.sequence == sequence and packet.timestamp_us == timestamp_us and valid_reference:
                try:
                    values = self.temporal.decode(packet.kind, decompress(packet.payload, packet.compressed))
                    accepted = True
                except CodecError:
                    self.rejected += 1
            else:
                self.rejected += 1
        else:
            self.missing += 1
        if accepted:
            if self.loss_started is not None:
                recovered = True
                recovery_ms = (timestamp_us - self.loss_started) / 1000
                self.recoveries += 1
            self.concealer.accept(values, timestamp_us, reset=not self.synchronized)
            self.synchronized = True
            self.last_accepted = sequence
            self.loss_started = None
            detected = packet.detected
        else:
            if self.loss_started is None:
                self.loss_started = timestamp_us
            self.synchronized = False
            values = self.concealer.estimate(timestamp_us)
            detected = False
        output = self.smoother.update(values, timestamp_us, reset=recovered)
        tokens = self.temporal.tokens.copy() if accepted and self.temporal.tokens is not None else None
        return DecodedFrame(SemanticState(output, timestamp_us, detected), self.synchronized,
                            not accepted, recovered, recovery_ms, tokens)
