from dataclasses import dataclass
import heapq
import random

from facerelay_cpu.config import NetworkConfig
from facerelay_cpu.errors import CodecError


@dataclass(frozen=True)
class Delivery:
    arrival_us: int
    sent_us: int
    data: bytes


class NetworkSimulator:
    def __init__(self, config: NetworkConfig, fps: float = 30.0) -> None:
        self.config, self.fps = config, fps
        self.rng = random.Random(config.seed)
        self.queue = []
        self.sent = self.lost = self.corrupted = self.overflow = 0
        self.burst_remaining = 0
        self.last_sent = -1

    def send(self, data: bytes, sent_us: int) -> bool:
        if sent_us < self.last_sent:
            raise CodecError("Simulated send clock cannot move backwards.")
        self.last_sent = sent_us
        self.sent += 1
        if self.burst_remaining or self.rng.random() < self.config.packet_loss:
            if self.burst_remaining:
                self.burst_remaining -= 1
            else:
                self.burst_remaining = self.config.burst_loss - 1
            self.lost += 1
            return False
        if len(self.queue) >= self.config.capacity:
            self.overflow += 1
            self.lost += 1
            return False
        delay = max(0, self.config.delay_ms + self.rng.uniform(-self.config.jitter_ms, self.config.jitter_ms))
        if self.rng.random() < self.config.reorder_probability:
            delay += self.rng.uniform(1.0, 3.0) * 1000 / self.fps
        if data and self.rng.random() < self.config.corruption:
            damaged = bytearray(data)
            index = self.rng.randrange(len(damaged))
            damaged[index] ^= 1 << self.rng.randrange(8)
            data = bytes(damaged)
            self.corrupted += 1
        arrival = sent_us + round(delay * 1000)
        heapq.heappush(self.queue, (arrival, self.sent, Delivery(arrival, sent_us, data)))
        return True

    def poll(self, now_us: int) -> list[Delivery]:
        result = []
        while self.queue and self.queue[0][0] <= now_us:
            result.append(heapq.heappop(self.queue)[2])
        return result
