from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import BinaryIO, Iterator
import zlib

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel, ChannelKind, validate_schema
from facerelay_cpu.streaming.packet import CRC, MAX_PAYLOAD, PACKET_HEADER, Packet, PacketType
from facerelay_cpu.version import FORMAT_VERSION


PREFIX = struct.Struct("!4sBBIdIHH")
CHANNEL_FIELDS = struct.Struct("!BBff")
MAGIC = b"SCL1"
TIMEBASE = 1_000_000
MAX_HEADER = 65536


def read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise CodecError("Truncated .scl stream.")
    return data


@dataclass(frozen=True)
class StreamHeader:
    channels: tuple[Channel, ...]
    fps: float = 30.0
    metadata: dict[str, str] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        import math
        validate_schema(self.channels)
        if not math.isfinite(self.fps) or not 0 < self.fps <= 240:
            raise CodecError("Invalid stream FPS.")
        descriptions = bytearray()
        for channel in self.channels:
            name = channel.name.encode("ascii")
            descriptions.extend(bytes([len(name)]) + name)
            descriptions.extend(CHANNEL_FIELDS.pack(int(channel.kind), channel.bits,
                                                    channel.minimum, channel.maximum))
        metadata = bytearray()
        for key, value in sorted(self.metadata.items()):
            k, v = key.encode("utf-8"), value.encode("utf-8")
            if not 0 < len(k) <= 255 or len(v) > 4096:
                raise CodecError("Invalid metadata field length.")
            metadata.extend(struct.pack("!BH", len(k), len(v)) + k + v)
        length = PREFIX.size + len(descriptions) + len(metadata) + 4
        if length > MAX_HEADER or len(metadata) > 65535:
            raise CodecError("Stream header too large.")
        body = PREFIX.pack(MAGIC, FORMAT_VERSION, 0, length, self.fps, TIMEBASE,
                           len(self.channels), len(metadata)) + descriptions + metadata
        return bytes(body) + CRC.pack(zlib.crc32(body))

    @classmethod
    def read(cls, stream: BinaryIO) -> "StreamHeader":
        prefix = read_exact(stream, PREFIX.size)
        magic, version, flags, size, fps, timebase, count, meta_size = PREFIX.unpack(prefix)
        if magic != MAGIC:
            raise CodecError("Not an SCL1 .scl file (expected SCL1).")
        if version != FORMAT_VERSION:
            raise CodecError(f"Unsupported .scl format version {version}; supported version is 1.")
        if flags or timebase != TIMEBASE or not 1 <= count <= 128:
            raise CodecError("Unsupported .scl header configuration.")
        if not PREFIX.size + 4 <= size <= MAX_HEADER:
            raise CodecError("Invalid .scl header length.")
        body = prefix + read_exact(stream, size - PREFIX.size)
        if zlib.crc32(body[:-4]) != CRC.unpack(body[-4:])[0]:
            raise CodecError("Corrupted .scl header: CRC32 mismatch.")
        position = PREFIX.size
        meta_start = size - 4 - meta_size
        channels = []
        try:
            for _ in range(count):
                name_size = body[position]
                position += 1
                name = body[position:position + name_size].decode("ascii")
                position += name_size
                kind, bits, lower, upper = CHANNEL_FIELDS.unpack(body[position:position + CHANNEL_FIELDS.size])
                position += CHANNEL_FIELDS.size
                channels.append(Channel(name, ChannelKind(kind), bits, lower, upper))
            if position != meta_start:
                raise CodecError("Channel descriptions overlap metadata.")
            metadata = {}
            while position < size - 4:
                nk, nv = struct.unpack("!BH", body[position:position + 3])
                position += 3
                if nk == 0 or nv > 4096 or position + nk + nv > size - 4:
                    raise CodecError("Malformed binary metadata.")
                key = body[position:position + nk].decode("utf-8")
                position += nk
                value = body[position:position + nv].decode("utf-8")
                position += nv
                if key in metadata:
                    raise CodecError("Duplicate metadata key.")
                metadata[key] = value
        except (IndexError, UnicodeError, struct.error, ValueError) as exc:
            raise CodecError("Malformed .scl channel schema or metadata.") from exc
        result = cls(tuple(channels), fps, metadata)
        result.to_bytes()
        return result


class SCLWriter:
    def __init__(self, path: Path, header: StreamHeader) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("wb")
        self.header_bytes = header.to_bytes()
        self.stream.write(self.header_bytes)
        self.total_bytes = len(self.header_bytes)
        self.last_sequence = -1
        self.last_timestamp = -1
        self.ended = False

    def write(self, packet: Packet) -> None:
        if self.ended or packet.sequence != self.last_sequence + 1 or packet.timestamp_us <= self.last_timestamp:
            raise CodecError("File packets must have contiguous sequences and increasing timestamps.")
        data = packet.to_bytes()
        self.stream.write(data)
        self.total_bytes += len(data)
        self.last_sequence = packet.sequence
        self.last_timestamp = packet.timestamp_us
        self.ended = packet.kind == PacketType.END

    def close(self) -> None:
        self.stream.close()

    def __enter__(self) -> "SCLWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class SCLReader:
    def __init__(self, path: Path) -> None:
        self.stream = Path(path).open("rb")
        try:
            self.header = StreamHeader.read(self.stream)
        except Exception:
            self.stream.close()
            raise
        self.header_size = self.stream.tell()

    def __iter__(self) -> Iterator[Packet]:
        last_sequence = -1
        last_timestamp = -1
        while True:
            head = self.stream.read(PACKET_HEADER.size)
            if not head:
                raise CodecError("Truncated .scl file: END packet is missing.")
            if len(head) != PACKET_HEADER.size:
                raise CodecError("Truncated .scl packet header.")
            size = PACKET_HEADER.unpack(head)[-1]
            if size > MAX_PAYLOAD:
                raise CodecError("Corrupted .scl payload length.")
            packet = Packet.from_bytes(head + read_exact(self.stream, size + CRC.size))
            if packet.sequence != last_sequence + 1 or packet.timestamp_us <= last_timestamp:
                raise CodecError("File sequence or timestamp discontinuity.")
            last_sequence, last_timestamp = packet.sequence, packet.timestamp_us
            if packet.kind == PacketType.END:
                if self.stream.read(1):
                    raise CodecError("Trailing data after END packet.")
                yield packet
                return
            yield packet

    def close(self) -> None:
        self.stream.close()

    def __enter__(self) -> "SCLReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
