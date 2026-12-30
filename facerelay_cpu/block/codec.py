"""SCL2: self-contained block datagrams. See docs/FORMAT_SCL2.md."""
import binascii
from dataclasses import dataclass
import struct
import zlib
import numpy as np

from facerelay_cpu.block.model import GROUPS, STEPS, BlockModel, dct_matrix, default_model
from facerelay_cpu.block.rangecoder import Decoder, Encoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import SemanticState, normalize

MAGIC = b"SCL2"
VERSION = 1                 # 34 controls, release 0.3
VERSION_RIGID = 2           # 37 controls, release 0.4
MARK, REDUNDANT, MASKED = 0x80, 0x20, 0x10
HEADER = struct.Struct("!BH")
CHECK = struct.Struct("!H")
OVERHEAD = HEADER.size + CHECK.size
SESSION = struct.Struct("!4sBBI8sB")


@dataclass(frozen=True)
class SessionHeader:
    """Sent once and reliably. The reference state is the pose and expression of the receiver's portrait."""
    group: int
    fps: float
    model: bytes
    reference: np.ndarray           # already dequantized values

    @staticmethod
    def quantize(reference: np.ndarray, channels: tuple[Channel, ...]) -> np.ndarray:
        lower, span = np.array([c.minimum for c in channels]), np.array([c.maximum - c.minimum for c in channels])
        return np.rint((normalize(reference, channels) - lower) / span * 65535).astype(">u2")

    @staticmethod
    def dequantize(tokens: np.ndarray, channels: tuple[Channel, ...]) -> np.ndarray:
        lower, span = np.array([c.minimum for c in channels]), np.array([c.maximum - c.minimum for c in channels])
        return lower + tokens.astype(float) / 65535 * span

    def to_bytes(self, channels: tuple[Channel, ...]) -> bytes:
        body = SESSION.pack(MAGIC, VERSION_RIGID if len(channels) == 37 else VERSION, self.group, round(self.fps * 1000), self.model, len(channels))
        body += self.quantize(self.reference, channels).tobytes()
        return body + struct.pack("!I", zlib.crc32(body))

    @classmethod
    def from_bytes(cls, data: bytes, channels: tuple[Channel, ...]) -> "SessionHeader":
        if len(data) != SESSION.size + 2 * len(channels) + 4 or zlib.crc32(data[:-4]) != struct.unpack("!I", data[-4:])[0]:
            raise CodecError("Damaged SCL2 session header.")
        magic, version, group, millihertz, model, count = SESSION.unpack(data[:SESSION.size])
        if magic != MAGIC or version != (VERSION_RIGID if len(channels) == 37 else VERSION) or group not in GROUPS or count != len(channels) or not millihertz:
            raise CodecError("Unsupported SCL2 session header.")
        reference = cls.dequantize(np.frombuffer(data[SESSION.size:-4], ">u2"), channels)
        return cls(group, millihertz / 1000, model, reference)


@dataclass(frozen=True)
class Datagram:
    block: int
    step: int
    redundant: bool
    detected: int               # bit i set: frame i of the block had a detected face
    body: bytes

    def to_bytes(self, group: int) -> bytes:
        complete = (1 << group) - 1
        masked = self.detected != complete
        flags = MARK | (REDUNDANT if self.redundant else 0) | (MASKED if masked else 0) | self.step
        data = HEADER.pack(flags, self.block & 0xFFFF) + (bytes([self.detected]) if masked else b"") + self.body
        return data + CHECK.pack(binascii.crc_hqx(data, 0xFFFF))

    @classmethod
    def from_bytes(cls, data: bytes, group: int, expected_block: int = 0) -> "Datagram":
        if len(data) < OVERHEAD or binascii.crc_hqx(data[:-2], 0xFFFF) != CHECK.unpack(data[-2:])[0]:
            raise CodecError("Damaged SCL2 datagram.")
        flags, low = HEADER.unpack(data[:3])
        if flags & 0xC8 != MARK:
            raise CodecError("Unknown SCL2 datagram type.")
        offset, detected = 3, (1 << group) - 1
        if flags & MASKED:
            if len(data) < OVERHEAD + 1 or data[3] >= 1 << group:
                raise CodecError("Invalid SCL2 detection mask.")
            offset, detected = 4, data[3]
        block = expected_block + ((low - expected_block + 0x8000) & 0xFFFF) - 0x8000    # 16-bit unwrapping
        if block < 0:
            raise CodecError("SCL2 block index precedes the session.")
        return cls(block, flags & 7, bool(flags & REDUNDANT), detected, data[offset:-2])


class _Transform:
    def __init__(self, channels: tuple[Channel, ...], group: int, reference: np.ndarray, model: BlockModel | None) -> None:
        self.model = model or default_model()
        if group not in GROUPS:
            raise CodecError(f"Block length must be one of {GROUPS}.")
        if tuple(c.name for c in channels) != self.model.names:
            raise CodecError("The channel schema does not match the SCL2 model.")
        self.channels, self.group = channels, group
        tokens = SessionHeader.quantize(np.asarray(reference, float), channels)
        self.reference = SessionHeader.dequantize(tokens, channels)
        self.time = dct_matrix(group) if self.model.temporal == "dct" else np.eye(group)
        self.inverse_time = self.time.T
        table = self.model.tables
        self.contexts = [[table[c] for c in self.model.classes[GROUPS.index(group), s, :group].ravel()] for s in range(len(STEPS))]
        self.lower = np.array([c.minimum for c in channels])
        self.upper = np.array([c.maximum for c in channels])

    def reconstruct(self, symbols: np.ndarray, step: int) -> np.ndarray:
        coefficients = symbols.reshape(self.group, -1)
        if self.model.temporal == "diff":
            coefficients = np.cumsum(coefficients, axis=0)
        return np.clip(self.inverse_time @ (coefficients * STEPS[step]) @ self.model.inverse + self.reference, self.lower, self.upper)


class BlockEncoder(_Transform):
    """Codes G consecutive frames into one datagram that depends on no other datagram.

    With redundancy=r, the previous block is repeated in the same codeword at a step r indices coarser.
    """

    def __init__(self, channels, group: int = 3, step: int = 1, reference=None, redundancy: int = 0,
                 dead_zone: float = 0.4, model: BlockModel | None = None) -> None:
        reference = np.zeros(len(channels)) if reference is None else reference
        super().__init__(channels, group, reference, model)
        if step not in range(len(STEPS)) or not 0 <= redundancy < len(STEPS) or not 0 < dead_zone <= 0.5:
            raise CodecError("Invalid SCL2 step, redundancy, or dead zone.")
        self.step, self.redundancy, self.dead_zone = step, redundancy, dead_zone
        self.block, self.previous = 0, None

    def session_header(self, fps: float) -> SessionHeader:
        return SessionHeader(self.group, fps, self.model.identifier, self.reference)

    def _symbols(self, coefficients: np.ndarray, step: int) -> np.ndarray:
        if self.model.temporal == "diff":
            tokens = np.rint(coefficients / STEPS[step]).astype(np.int64)
            return np.concatenate((tokens[:1], np.diff(tokens, axis=0)))
        scaled = np.abs(coefficients) / STEPS[step]
        return (np.sign(coefficients) * np.floor(scaled + self.dead_zone)).astype(np.int64)

    def encode(self, values: np.ndarray, detected=None) -> bytes:
        values = np.asarray(values, float)
        if values.shape != (self.group, len(self.channels)):
            raise CodecError("A block needs exactly G states of the session schema.")
        values = np.array([normalize(v, self.channels) for v in values])
        coefficients = self.time @ ((values - self.reference) @ self.model.forward)
        coder = Encoder()
        for symbol, table in zip(self._symbols(coefficients, self.step).ravel().tolist(), self.contexts[self.step]):
            coder.symbol(symbol, table)
        repeat = bool(self.redundancy and self.previous is not None)
        if repeat:
            coarse = min(self.step + self.redundancy, len(STEPS) - 1)
            for symbol, table in zip(self._symbols(self.previous, coarse).ravel().tolist(), self.contexts[coarse]):
                coder.symbol(symbol, table)
        self.previous = coefficients
        mask = (1 << self.group) - 1 if detected is None else sum(1 << i for i, d in enumerate(detected) if d)
        data = Datagram(self.block, self.step, repeat, mask, coder.finish()).to_bytes(self.group)
        self.block += 1
        return data


class BlockDecoder(_Transform):
    def __init__(self, channels, group: int, reference, redundancy: int = 0, model: BlockModel | None = None) -> None:
        super().__init__(channels, group, reference, model)
        self.redundancy = redundancy

    def decode(self, data: bytes, expected_block: int = 0) -> tuple[Datagram, np.ndarray, np.ndarray | None]:
        packet = Datagram.from_bytes(data, self.group, expected_block)
        coder = Decoder(packet.body)
        primary = self.reconstruct(np.array([coder.symbol(t) for t in self.contexts[packet.step]]), packet.step)
        repeated = None
        if packet.redundant:
            if not self.redundancy:
                raise CodecError("Datagram carries redundancy that the session did not declare.")
            coarse = min(packet.step + self.redundancy, len(STEPS) - 1)
            repeated = self.reconstruct(np.array([coder.symbol(t) for t in self.contexts[coarse]]), coarse)
        return packet, primary, repeated


class BlockReceiver:
    """Stores decodable blocks; play(b) returns G states and whether they had to be concealed (hold)."""

    def __init__(self, decoder: BlockDecoder) -> None:
        self.decoder, self.next = decoder, 0
        self.primary: dict[int, np.ndarray] = {}
        self.repeat: dict[int, np.ndarray] = {}
        self.last = decoder.reference.copy()
        self.damaged = self.late = self.repaired = self.lost = 0

    def push(self, data: bytes) -> bool:
        try:
            packet, primary, repeated = self.decoder.decode(data, self.next)
        except CodecError:
            self.damaged += 1
            return False
        if packet.block > self.next + 4096:
            self.damaged += 1
            return False
        if repeated is not None and packet.block - 1 >= self.next:
            self.repeat[packet.block - 1] = repeated
        if packet.block < self.next:
            self.late += 1
            return False
        self.primary[packet.block] = primary
        return True

    def play(self) -> tuple[np.ndarray, str]:
        block, self.next = self.next, self.next + 1
        primary, repeated = self.primary.pop(block, None), self.repeat.pop(block, None)
        if primary is None and repeated is None:
            self.lost += 1
            return np.repeat(self.last[None], self.decoder.group, 0), "concealed"
        status, values = ("ok", primary) if primary is not None else ("repaired", repeated)
        self.repaired += status == "repaired"
        self.last = values[-1].copy()
        return values, status


def states(values: np.ndarray, first_frame: int, fps: float) -> list[SemanticState]:
    return [SemanticState(v, round((first_frame + i) * 1e6 / fps)) for i, v in enumerate(values)]
