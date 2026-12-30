from dataclasses import dataclass

from facerelay_cpu.errors import CodecError
from facerelay_cpu.streaming.channel import Delivery
from facerelay_cpu.streaming.packet import Packet


@dataclass(frozen=True)
class BufferedPacket:
    packet: Packet
    arrival_us: int
    sent_us: int


class JitterBuffer:
    def __init__(self, capacity: int = 256) -> None:
        self.capacity = capacity
        self.packets: dict[int, BufferedPacket] = {}
        self.next_sequence = 0
        self.highest_sequence = -1
        self.corrupt = self.late = self.reordered = self.duplicate = self.overflow = 0

    def push(self, delivery: Delivery) -> bool:
        try:
            packet = Packet.from_bytes(delivery.data)
        except CodecError:
            self.corrupt += 1
            return False
        sequence = packet.sequence
        if sequence < self.next_sequence:
            self.late += 1
            return False
        if sequence in self.packets:
            self.duplicate += 1
            return False
        if len(self.packets) >= self.capacity or sequence >= self.next_sequence + self.capacity:
            self.overflow += 1
            return False
        if sequence < self.highest_sequence:
            self.reordered += 1
        self.highest_sequence = max(sequence, self.highest_sequence)
        self.packets[sequence] = BufferedPacket(packet, delivery.arrival_us, delivery.sent_us)
        return True

    def pop(self, sequence: int) -> BufferedPacket | None:
        if sequence != self.next_sequence:
            raise CodecError("Jitter buffer playout must be sequential.")
        self.next_sequence += 1
        return self.packets.pop(sequence, None)
