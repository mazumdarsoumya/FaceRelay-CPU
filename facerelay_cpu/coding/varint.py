from facerelay_cpu.errors import CodecError


def encode_uvarint(value: int) -> bytes:
    if not isinstance(value, int) or not 0 <= value < 2**32:
        raise CodecError("Varint requires an unsigned 32-bit integer.")
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def decode_uvarint(data: bytes, offset: int = 0) -> tuple[int, int]:
    start = offset
    value = 0
    for shift in range(0, 35, 7):
        if offset >= len(data) or offset < 0:
            raise CodecError("Truncated varint.")
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            if value >= 2**32 or data[start:offset] != encode_uvarint(value):
                raise CodecError("Noncanonical or overflowing varint.")
            return value, offset
    raise CodecError("Varint exceeds 32 bits.")


def encode_signed(value: int) -> bytes:
    if not -(2**31) <= value < 2**31:
        raise CodecError("Signed varint outside int32.")
    return encode_uvarint(2 * value if value >= 0 else -2 * value - 1)


def decode_signed(data: bytes, offset: int = 0) -> tuple[int, int]:
    value, offset = decode_uvarint(data, offset)
    return (value >> 1) ^ -(value & 1), offset
