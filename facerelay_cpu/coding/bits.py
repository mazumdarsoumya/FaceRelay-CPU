from facerelay_cpu.errors import CodecError


def pack_bits(values: list[int], widths: list[int]) -> bytes:
    if len(values) != len(widths):
        raise CodecError("Bit values and widths differ.")
    accumulator = 0
    total = 0
    for value, width in zip(values, widths):
        if not 1 <= width <= 32 or not 0 <= value < 2**width:
            raise CodecError("Value exceeds bit width.")
        accumulator = (accumulator << width) | int(value)
        total += width
    padding = (-total) % 8
    return (accumulator << padding).to_bytes((total + 7) // 8, "big")


def unpack_bits(data: bytes, widths: list[int]) -> list[int]:
    total = sum(widths)
    if len(data) != (total + 7) // 8:
        raise CodecError("Incorrect bit-packed payload length.")
    accumulator = int.from_bytes(data, "big")
    remaining = len(data) * 8
    result = []
    for width in widths:
        remaining -= width
        result.append((accumulator >> remaining) & (2**width - 1))
    if remaining and accumulator & (2**remaining - 1):
        raise CodecError("Nonzero bit padding.")
    return result
