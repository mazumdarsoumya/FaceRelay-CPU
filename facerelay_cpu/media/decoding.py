import csv
from pathlib import Path

from facerelay_cpu.coding.bitstream import SCLReader
from facerelay_cpu.config import CodecConfig
from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.media.video import VideoWriter
from facerelay_cpu.renderer.avatar2d import Avatar2DRenderer
from facerelay_cpu.renderer.base import BaseRenderer
from facerelay_cpu.streaming.packet import PacketType


def decode_file(input_path: Path, output_path: Path, renderer_name: str = "avatar",
                smoothing: str = "none") -> dict:
    frames = 0
    with SCLReader(input_path) as reader:
        config = CodecConfig(fps=reader.header.fps, receiver_smoothing=smoothing)
        decoder = DirectMotionDecoder(reader.header.channels, config)
        renderer = (Avatar2DRenderer if renderer_name == "avatar" else BaseRenderer)(reader.header.channels)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".csv":
            with output_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sequence", "timestamp_us", "detected", *[c.name for c in reader.header.channels]])
                for packet in reader:
                    if packet.kind == PacketType.END:
                        break
                    decoded = decoder.step(packet.sequence, packet.timestamp_us, packet)
                    if decoded.concealed:
                        raise CodecError("Invalid semantic state or delta dependency in .scl file.")
                    writer.writerow([packet.sequence, packet.timestamp_us, decoded.state.detected, *decoded.state.values])
                    frames += 1
        else:
            with VideoWriter(output_path, reader.header.fps, (640, 480)) as writer:
                for packet in reader:
                    if packet.kind == PacketType.END:
                        break
                    decoded = decoder.step(packet.sequence, packet.timestamp_us, packet)
                    if decoded.concealed:
                        raise CodecError("Invalid semantic state or delta dependency in .scl file.")
                    rendered = renderer.render(decoded.state)
                    writer.write(rendered)
                    frames += 1
    if not frames:
        raise CodecError("The .scl stream contains no semantic frames.")
    return {"frames": frames, "output": output_path.name, "requires_original_video": False,
            "appearance": "schematic avatar" if renderer_name == "avatar" else "semantic control values"}


def inspect_file(path: Path, limit: int = 10) -> dict:
    result = {"format": "SCL1", "packets": [], "counts": {}, "file_bytes": path.stat().st_size}
    frames = 0
    with SCLReader(path) as reader:
        channels = reader.header.channels
        result["fps"] = reader.header.fps
        result["metadata"] = reader.header.metadata
        result["header_bytes"] = reader.header_size
        result["schema"] = [{"name": c.name, "kind": c.kind.name, "bits": c.bits,
                             "minimum": c.minimum, "maximum": c.maximum} for c in channels]
        decoder = DirectMotionDecoder(channels)
        for packet in reader:
            result["counts"][packet.kind.name] = result["counts"].get(packet.kind.name, 0) + 1
            if packet.kind == PacketType.END:
                break
            frame = decoder.step(packet.sequence, packet.timestamp_us, packet)
            if frame.concealed:
                raise CodecError("Semantic payload or delta dependency is invalid.")
            if limit < 0 or frames < limit:
                record = {"sequence": packet.sequence, "timestamp_us": packet.timestamp_us,
                          "type": packet.kind.name, "bytes": len(packet.to_bytes()),
                          "entropy": "huffman" if packet.compressed else "none", "detected": packet.detected,
                          "values": frame.state.as_dict(channels)}
                if frame.tokens is not None:
                    record["tokens"] = {c.name: int(v) for c, v in zip(channels, frame.tokens)}
                result["packets"].append(record)
            frames += 1
    result["frames"] = frames
    return result
