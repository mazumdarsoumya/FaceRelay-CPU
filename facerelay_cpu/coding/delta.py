import numpy as np

from facerelay_cpu.coding.varint import decode_signed, encode_signed
from facerelay_cpu.errors import CodecError


def encode_delta(previous: np.ndarray, current: np.ndarray,
                 thresholds: np.ndarray) -> tuple[bytes, np.ndarray, int]:
    if previous.shape != current.shape or thresholds.shape != current.shape:
        raise CodecError("Delta state and threshold shapes differ.")
    difference = current.astype(np.int64) - previous
    changed = (difference != 0) & (np.abs(difference) >= thresholds)
    mask = bytearray((len(current) + 7) // 8)
    payload = bytearray()
    reconstructed = previous.copy()
    for index in np.flatnonzero(changed):
        mask[index // 8] |= 1 << (index % 8)
        payload.extend(encode_signed(int(difference[index])))
        reconstructed[index] = current[index]
    return bytes(mask + payload), reconstructed, int(changed.sum())


def decode_delta(previous: np.ndarray, payload: bytes) -> np.ndarray:
    size = (len(previous) + 7) // 8
    if len(payload) < size:
        raise CodecError("Truncated change mask.")
    if len(previous) % 8 and payload[size - 1] >> (len(previous) % 8):
        raise CodecError("Nonzero unused channel-mask bits.")
    result = previous.astype(np.int64).copy()
    offset = size
    for index in range(len(previous)):
        if payload[index // 8] & (1 << (index % 8)):
            delta, offset = decode_signed(payload, offset)
            if delta == 0:
                raise CodecError("Sparse delta contains a zero update.")
            result[index] += delta
    if offset != len(payload):
        raise CodecError("Trailing bytes after sparse delta.")
    return result
