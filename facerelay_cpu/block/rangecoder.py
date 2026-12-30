"""Integer arithmetic coder (Witten, Neal and Cleary, 1987) with zero-tail trimming.

A datagram's length is known from its framing, so trailing zero bytes are dropped by the encoder and
supplied as zeros by the decoder. All arithmetic is integer, hence identical on every platform.
"""
import numpy as np

from facerelay_cpu.errors import CodecError

PRECISION = 32
FULL, HALF, QUARTER = 1 << PRECISION, 1 << (PRECISION - 1), 1 << (PRECISION - 2)
TOTAL_BITS = 15
TOTAL = 1 << TOTAL_BITS
LIMIT = 14                      # symbols -14..14, index 29 is the escape
SYMBOLS = 2 * LIMIT + 2


class Encoder:
    def __init__(self) -> None:
        self.low, self.high, self.pending, self.bits = 0, FULL - 1, 0, []

    def _emit(self, bit: int) -> None:
        self.bits.append(bit)
        if self.pending:
            self.bits.extend([1 - bit] * self.pending)
            self.pending = 0

    def encode(self, start: int, end: int, total_bits: int = TOTAL_BITS) -> None:
        span = self.high - self.low + 1
        self.high = self.low + ((span * end) >> total_bits) - 1
        self.low += (span * start) >> total_bits
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low *= 2
            self.high = self.high * 2 + 1

    def symbol(self, value: int, cumulative: list[int]) -> None:
        index = value + LIMIT if -LIMIT <= value <= LIMIT else SYMBOLS - 1
        self.encode(cumulative[index], cumulative[index + 1])
        if index == SYMBOLS - 1:
            excess = 2 * (abs(value) - LIMIT - 1) + (value < 0) + 1
            size = excess.bit_length()
            for shift in range(size - 1):
                self.encode(1, 2, 1)
            for shift in range(size - 1, -1, -1):
                bit = excess >> shift & 1
                self.encode(1 - bit, 2 - bit, 1)

    def finish(self) -> bytes:
        if self.low > 0 or self.pending:
            # shortest suffix: 1 followed by implied zeros lies in [low, high] whenever low <= HALF <= high
            self._emit(1)
        bits = self.bits + [0] * (-len(self.bits) % 8)
        return np.packbits(np.array(bits, dtype=np.uint8)).tobytes().rstrip(b"\0") if bits else b""


class Decoder:
    def __init__(self, data: bytes) -> None:
        self.bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).tolist()
        self.position, self.low, self.high, self.code = 0, 0, FULL - 1, 0
        for _ in range(PRECISION):
            self.code = self.code * 2 + self._bit()

    def _bit(self) -> int:
        bit = self.bits[self.position] if self.position < len(self.bits) else 0
        self.position += 1
        return bit

    def decode(self, cumulative: list[int], total_bits: int = TOTAL_BITS) -> int:
        span = self.high - self.low + 1
        target = (((self.code - self.low + 1) << total_bits) - 1) // span
        low, high = 0, len(cumulative) - 1
        while high - low > 1:
            middle = (low + high) // 2
            if cumulative[middle] <= target:
                low = middle
            else:
                high = middle
        start, end = cumulative[low], cumulative[low + 1]
        self.high = self.low + ((span * end) >> total_bits) - 1
        self.low += (span * start) >> total_bits
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                break
            self.low *= 2
            self.high = self.high * 2 + 1
            self.code = self.code * 2 + self._bit()
        return low

    def symbol(self, cumulative: list[int]) -> int:
        index = self.decode(cumulative)
        if index < SYMBOLS - 1:
            return index - LIMIT
        zeros = 0
        while self.decode([0, 1, 2], 1) == 1:
            zeros += 1
            if zeros > 24:
                raise CodecError("Escape code exceeds its bound.")
        excess = 1
        for _ in range(zeros):
            excess = excess * 2 + (1 - self.decode([0, 1, 2], 1))
        excess -= 1
        magnitude = excess // 2 + LIMIT + 1
        return -magnitude if excess % 2 else magnitude
