from dataclasses import dataclass
from enum import IntEnum
import struct
import zlib

from facerelay_cpu.errors import CodecError


class PacketType(IntEnum):
    INTRA = 1
    DELTA = 2
    NO_CHANGE = 3
    RAW_FLOAT = 4
    END = 255


PACKET_HEADER = struct.Struct("!2sBBIIQI")
CRC = struct.Struct("!I")
MAX_PAYLOAD = 8192
NO_BASE = 0xFFFFFFFF


@dataclass(frozen=True)
class Packet:
    kind: PacketType
    sequence: int
    base_sequence: int
    timestamp_us: int
    payload: bytes = b""
    compressed: bool = False
    detected: bool = True

    def to_bytes(self) -> bytes:
        if not 0 <= self.sequence < NO_BASE or not 0 <= self.base_sequence <= NO_BASE:
            raise CodecError("Packet sequence outside uint32 range.")
        if not 0 <= self.timestamp_us < 2**64 or len(self.payload) > MAX_PAYLOAD:
            raise CodecError("Invalid packet timestamp or excessive payload length.")
        if self.kind in (PacketType.NO_CHANGE, PacketType.END) and (self.payload or self.compressed):
            raise CodecError("Empty packet types cannot carry a payload.")
        flags = int(self.compressed) | (int(self.detected) << 1)
        header = PACKET_HEADER.pack(b"SP", int(self.kind), flags, self.sequence,
                                    self.base_sequence, self.timestamp_us, len(self.payload))
        body = header + self.payload
        return body + CRC.pack(zlib.crc32(body))

    @classmethod
    def from_bytes(cls, data: bytes) -> "Packet":
        if len(data) < PACKET_HEADER.size + CRC.size:
            raise CodecError("Truncated packet.")
        magic, kind, flags, sequence, base, timestamp, size = PACKET_HEADER.unpack(data[:PACKET_HEADER.size])
        if magic != b"SP" or flags & ~3 or size > MAX_PAYLOAD:
            raise CodecError("Invalid packet header.")
        if len(data) != PACKET_HEADER.size + size + CRC.size:
            raise CodecError("Packet payload length mismatch.")
        if zlib.crc32(data[:-4]) != CRC.unpack(data[-4:])[0]:
            raise CodecError("Damaged packet: CRC32 mismatch.")
        try:
            packet_type = PacketType(kind)
        except ValueError as exc:
            raise CodecError("Unsupported packet type.") from exc
        result = cls(packet_type, sequence, base, timestamp, data[PACKET_HEADER.size:-4],
                     bool(flags & 1), bool(flags & 2))
        result.to_bytes()
        return result
