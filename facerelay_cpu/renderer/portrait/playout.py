from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterator

from facerelay_cpu.coding.bitstream import SCLReader
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.decoder.direct import DecodedFrame, DirectMotionDecoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.streaming.channel import NetworkSimulator
from facerelay_cpu.streaming.jitter_buffer import JitterBuffer
from facerelay_cpu.streaming.packet import Packet, PacketType


@dataclass(frozen=True)
class PortraitPacket:
    packet: Packet
    decoded: DecodedFrame
    decode_ms: float
    network_ms: float
    network_delay_ms: float | None


class PortraitPlayout:
    def __init__(self, path: Path, network_config: NetworkConfig | None = None,
                 concealment: str = "hold") -> None:
        self.reader = SCLReader(path)
        self.header = self.reader.header
        self.config = network_config or NetworkConfig()
        self.network = NetworkSimulator(self.config, self.header.fps)
        self.jitter = JitterBuffer(self.config.capacity)
        self.decoder = DirectMotionDecoder(self.header.channels, CodecConfig(concealment=concealment))
        self.max_pending = 0
        self.packet_bytes = self.payload_bytes = self.frames = self.concealed = 0
        self.first_timestamp = self.last_timestamp = None
        self.recovery_times: deque[float] = deque(maxlen=4096)

    def __iter__(self) -> Iterator[PortraitPacket]:
        pending = deque()
        def play(packet: Packet, send_ms: float) -> PortraitPacket:
            start = perf_counter()
            deadline = packet.timestamp_us+round(self.config.playout_ms*1000)
            for delivery in self.network.poll(deadline):
                self.jitter.push(delivery)
            buffered = self.jitter.pop(packet.sequence)
            network_ms = send_ms+(perf_counter()-start)*1000
            start = perf_counter()
            decoded = self.decoder.step(packet.sequence, packet.timestamp_us, buffered.packet if buffered else None)
            decode_ms = (perf_counter()-start)*1000
            self.concealed += int(decoded.concealed)
            if decoded.recovered:
                self.recovery_times.append(decoded.recovery_ms)
            delay = (buffered.arrival_us-buffered.sent_us)/1000 if buffered else None
            return PortraitPacket(packet, decoded, decode_ms, network_ms, delay)
        for packet in self.reader:
            if packet.kind == PacketType.END:
                break
            if self.first_timestamp is None:
                self.first_timestamp = packet.timestamp_us
            self.last_timestamp = packet.timestamp_us
            data = packet.to_bytes()
            start = perf_counter()
            self.network.send(data, packet.timestamp_us)
            send_ms = (perf_counter()-start)*1000
            if len(pending) >= self.config.capacity-1:
                raise CodecError("Portrait playout exceeded bounded capacity. Reduce --playout-ms.")
            pending.append((packet, send_ms))
            self.max_pending = max(self.max_pending, len(pending))
            self.packet_bytes += len(data)
            self.payload_bytes += len(packet.payload)
            self.frames += 1
            while pending and pending[0][0].timestamp_us+round(self.config.playout_ms*1000) <= packet.timestamp_us:
                yield play(*pending.popleft())
        while pending:
            yield play(*pending.popleft())
        for delivery in self.network.poll(2**63):
            self.jitter.push(delivery)
        if not self.frames:
            raise CodecError("The .scl file contains no facial motion frames.")

    def summary(self) -> dict:
        duration = ((self.last_timestamp-self.first_timestamp)/1e6+1/self.header.fps) if self.frames else 0
        return {"frames_decoded": self.frames, "source_duration_s": duration,
                "source_semantic_bytes": self.payload_bytes, "source_packet_bytes": self.packet_bytes,
                "source_semantic_kbps": self.payload_bytes*8/duration/1000 if duration else 0,
                "packet_kbps": self.packet_bytes*8/duration/1000 if duration else 0,
                "concealed_frames": self.concealed, "recovered_frames": self.decoder.recoveries,
                "recovery_ms_recent_4096": list(self.recovery_times), "synchronized_at_end": self.decoder.synchronized,
                "dropped_packets": self.network.lost, "corrupt_packets": self.jitter.corrupt,
                "late_packets": self.jitter.late, "reordered_arrivals": self.jitter.reordered,
                "max_pending_frames": self.max_pending}

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "PortraitPlayout":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
