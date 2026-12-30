import heapq
import struct

from facerelay_cpu.coding.bits import pack_bits
from facerelay_cpu.errors import CodecError


def canonical_codebook() -> dict[int, tuple[int, int]]:
    heap = []
    for symbol in range(256):
        weight = 4096 if symbol == 0 else 1024 if symbol < 4 else 256 if symbol < 16 else 32 if symbol < 64 else 1
        heapq.heappush(heap, (weight, symbol, (symbol,)))
    lengths = [0] * 256
    serial = 256
    while len(heap) > 1:
        wa, _, a = heapq.heappop(heap)
        wb, _, b = heapq.heappop(heap)
        for symbol in a + b:
            lengths[symbol] += 1
        heapq.heappush(heap, (wa + wb, serial, a + b))
        serial += 1
    code = 0
    previous_length = 0
    result = {}
    for length, symbol in sorted((n, s) for s, n in enumerate(lengths)):
        code <<= length - previous_length
        result[symbol] = (code, length)
        code += 1
        previous_length = length
    return result


CODEBOOK = canonical_codebook()
DECODEBOOK = {(length, code): symbol for symbol, (code, length) in CODEBOOK.items()}
MAX_BITS = max(length for _, length in CODEBOOK.values())
MAX_DECODED_BYTES = 4096


def huffman_encode(payload: bytes) -> bytes:
    if len(payload) > MAX_DECODED_BYTES:
        raise CodecError("Entropy block exceeds 4096 bytes.")
    codes = [CODEBOOK[b] for b in payload]
    return struct.pack("!H", len(payload)) + pack_bits([c for c, _ in codes], [n for _, n in codes])


def huffman_decode(payload: bytes) -> bytes:
    if len(payload) < 2:
        raise CodecError("Truncated Huffman block.")
    count = struct.unpack("!H", payload[:2])[0]
    if count > MAX_DECODED_BYTES:
        raise CodecError("Huffman decoded length exceeds limit.")
    data = payload[2:]
    result = bytearray()
    code = 0
    length = 0
    used = 0
    for byte in data:
        for shift in range(7, -1, -1):
            if len(result) == count:
                break
            code = (code << 1) | ((byte >> shift) & 1)
            length += 1
            used += 1
            symbol = DECODEBOOK.get((length, code))
            if symbol is not None:
                result.append(symbol)
                code = 0
                length = 0
            elif length > MAX_BITS:
                raise CodecError("Invalid Huffman code.")
    if len(result) != count or (used + 7) // 8 != len(data):
        raise CodecError("Truncated or trailing Huffman data.")
    if used % 8 and data[-1] & (2**(8 - used % 8) - 1):
        raise CodecError("Nonzero Huffman padding.")
    return bytes(result)


def compress(payload: bytes, mode: str) -> tuple[bytes, bool]:
    if mode == "none" or not payload:
        return payload, False
    if mode != "huffman":
        raise CodecError("Unknown entropy mode.")
    encoded = huffman_encode(payload)
    return (encoded, True) if len(encoded) < len(payload) else (payload, False)


def decompress(payload: bytes, compressed: bool) -> bytes:
    return huffman_decode(payload) if compressed else payload
