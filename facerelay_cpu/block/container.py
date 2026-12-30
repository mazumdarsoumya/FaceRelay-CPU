"""Recorded SCL2 files: session header, length-prefixed datagrams, then a trailer with the frame count."""
from pathlib import Path
import struct
import zlib
import numpy as np

from facerelay_cpu.block.codec import OVERHEAD, SESSION, BlockDecoder, BlockEncoder, SessionHeader
from facerelay_cpu.block.model import BlockModel, default_model, rigid_channels, rigid_model
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel, select_channels


def schema(size: int, model: BlockModel | None = None) -> tuple[tuple[Channel, ...], BlockModel]:
    """34 controls: release 0.3 streams. 37 controls: release 0.4 streams."""
    if size not in (34, 37):
        raise CodecError("SCL2 streams carry 34 or 37 controls.")
    return (rigid_channels(), model or rigid_model()) if size == 37 else (select_channels("EXPRESSION_POSE"), model or default_model())


def write_scl2(path: Path, values: np.ndarray, fps: float, reference, detected=None, group: int = 3, step: int = 2,
               redundancy: int = 0, model: BlockModel | None = None) -> dict:
    channels, model = schema(np.asarray(values).shape[-1], model)
    encoder = BlockEncoder(channels, group, step, reference, redundancy, model=model)
    values = np.asarray(values, float)
    if not len(values):
        raise CodecError("SCL2 needs at least one frame.")
    detected = np.ones(len(values), bool) if detected is None else np.asarray(detected, bool)
    padding = -len(values) % group
    padded = np.concatenate((values, np.repeat(values[-1:], padding, 0)))
    mask = np.concatenate((detected, np.repeat(detected[-1:], padding)))
    header = encoder.session_header(fps).to_bytes(channels) + bytes([redundancy])
    body, sizes = bytearray(header), []
    for start in range(0, len(padded), group):
        data = encoder.encode(padded[start:start + group], mask[start:start + group])
        if len(data) > 65535:
            raise CodecError("SCL2 datagram too large.")
        body += struct.pack("!H", len(data)) + data
        sizes.append(len(data))
    body += struct.pack("!HI", 0, len(values))
    body += struct.pack("!I", zlib.crc32(body))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(body)
    return {"frames": len(values), "datagrams": len(sizes), "datagram_bytes": sum(sizes), "entropy_bytes": sum(sizes) - OVERHEAD * len(sizes),
            "session_header_bytes": len(header), "file_bytes": len(body)}


def read_scl2(path: Path, model: BlockModel | None = None) -> tuple[SessionHeader, np.ndarray]:
    data = Path(path).read_bytes()
    if len(data) < SESSION.size:
        raise CodecError("Damaged or truncated SCL2 file.")
    channels, model = schema(data[SESSION.size - 1], model)
    size = SESSION.size + 2 * len(channels) + 4
    if len(data) < size + 11 or zlib.crc32(data[:-4]) != struct.unpack("!I", data[-4:])[0]:
        raise CodecError("Damaged or truncated SCL2 file.")
    header = SessionHeader.from_bytes(data[:size], channels)
    if header.model != model.identifier:
        raise CodecError("SCL2 file was coded with a different model.")
    decoder = BlockDecoder(channels, header.group, header.reference, data[size], model)
    position, blocks = size + 1, []
    while True:
        length, = struct.unpack("!H", data[position:position + 2])
        position += 2
        if not length:
            break
        packet, primary, _ = decoder.decode(data[position:position + length], len(blocks))
        if packet.block != len(blocks):
            raise CodecError("SCL2 file block discontinuity.")
        blocks.append(primary)
        position += length
    frames, = struct.unpack("!I", data[position:position + 4])
    values = np.concatenate(blocks) if blocks else np.zeros((0, len(channels)))
    if position + 8 != len(data) or not len(values) - header.group < frames <= len(values):
        raise CodecError("SCL2 frame count or trailer mismatch.")
    return header, values[:frames]
