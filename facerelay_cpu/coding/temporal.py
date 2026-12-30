import numpy as np

from facerelay_cpu.coding.bits import pack_bits, unpack_bits
from facerelay_cpu.coding.delta import decode_delta, encode_delta
from facerelay_cpu.config import CodecConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.quantization.scalar import SemanticQuantizer
from facerelay_cpu.streaming.packet import PacketType


class TemporalEncoder:
    def __init__(self, channels: tuple[Channel, ...], config: CodecConfig) -> None:
        self.quantizer = SemanticQuantizer(channels)
        self.config = config
        self.widths = [c.bits for c in channels]
        self.previous = None
        unknown = set(config.channel_thresholds) - {c.name for c in channels}
        if unknown:
            raise CodecError("Threshold configured for absent channels: " + ", ".join(sorted(unknown)))
        self.thresholds = np.array([config.channel_thresholds.get(c.name, config.change_threshold)
                                    for c in channels])

    def pack_full(self, tokens: np.ndarray) -> bytes:
        tokens = self.quantizer.validate(tokens)
        return pack_bits((tokens - self.quantizer.minimum).tolist(), self.widths)

    def encode(self, values: np.ndarray, sequence: int) -> tuple[PacketType, bytes, int, np.ndarray]:
        tokens = self.quantizer.encode(values)
        if self.config.coding == "raw":
            raw = np.asarray(values, dtype=">f4").tobytes()
            return PacketType.RAW_FLOAT, raw, len(tokens), tokens
        intra = (self.previous is None or self.config.coding == "full" or
                 (self.config.intra_interval > 0 and sequence % self.config.intra_interval == 0))
        if intra:
            self.previous = tokens.copy()
            return PacketType.INTRA, self.pack_full(tokens), len(tokens), tokens
        payload, state, changed = encode_delta(self.previous, tokens, self.thresholds)
        self.previous = state
        if changed == 0:
            return PacketType.NO_CHANGE, b"", 0, state.copy()
        return PacketType.DELTA, payload, changed, state.copy()


class TemporalDecoder:
    def __init__(self, channels: tuple[Channel, ...]) -> None:
        self.quantizer = SemanticQuantizer(channels)
        self.widths = [c.bits for c in channels]
        self.tokens = None

    def decode(self, kind: PacketType, payload: bytes) -> np.ndarray:
        if kind == PacketType.RAW_FLOAT:
            if len(payload) != len(self.widths) * 4:
                raise CodecError("Raw float state has incorrect length.")
            values = np.frombuffer(payload, dtype=">f4").astype(np.float64)
            if not np.isfinite(values).all():
                raise CodecError("Nonfinite value in raw semantic packet.")
            if any(v < c.minimum or v > c.maximum for v, c in zip(values, self.quantizer.channels)):
                raise CodecError("Raw semantic values outside declared bounds.")
            return values
        if kind == PacketType.INTRA:
            tokens = np.array(unpack_bits(payload, self.widths)) + self.quantizer.minimum
        elif kind == PacketType.DELTA:
            if self.tokens is None:
                raise CodecError("Delta has no valid reference state.")
            tokens = decode_delta(self.tokens, payload)
        elif kind == PacketType.NO_CHANGE:
            if payload or self.tokens is None:
                raise CodecError("Invalid repeat packet or missing reference.")
            tokens = self.tokens.copy()
        else:
            raise CodecError("Packet does not contain a semantic state.")
        tokens = self.quantizer.validate(tokens)
        values = self.quantizer.decode(tokens)
        self.tokens = tokens
        return values
