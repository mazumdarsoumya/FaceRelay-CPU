# SCL1 binary format, version 1

> Written for the SCL1 codec and the first portrait renderer, which FaceRelay-CPU 0.4.0 still contains. Test counts and version numbers below are those of that earlier version. For the 0.4.0 codec see `CODEC_SPECIFICATION.md` and `ARCHITECTURE.md`.

Author: Soumya Mazumdar · [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar)

This document specifies the implemented format, independent of software version 0.1.0. All multibyte fields use network byte order (big endian), except the explicitly described little-bit-order channel mask. File order is one header, consecutive frame packets, then one END packet. The initial sequence is zero. Sequence numbers and timestamps increase without wrapping.

## File header

The fixed prefix uses Python struct `!4sBBIdIHH`, exactly 26 bytes.

| Offset | Bytes | Field | Required value or meaning |
| --- | --- | --- | --- |
| 0 | 4 | magic | ASCII `SCL1` |
| 4 | 1 | format version | 1 |
| 5 | 1 | flags | 0; other bits rejected |
| 6 | 4 | total header length | Prefix + descriptors + metadata + CRC, at most 65536 |
| 10 | 8 | nominal FPS | IEEE-754 float64, finite, in (0,240] |
| 18 | 4 | timebase | 1000000 ticks per second |
| 22 | 2 | channel count | 1..128 |
| 24 | 2 | metadata length | Bytes in the metadata area |

Each channel descriptor is: uint8 name length (1..63), ASCII name bytes, uint8 kind (0 expression, 1 pose), uint8 bit depth (4..8), float32 lower bound, float32 upper bound. Descriptor fixed numeric fields use `!BBff`, 10 bytes after the name. Channels must have unique names. Expressions require [0,1]. Pose requires symmetric finite bounds within ±180 degrees; the default schema uses yaw ±90, pitch ±60, roll ±90.

Metadata contains zero or more sorted key/value fields: uint8 key byte length, uint16 value byte length, key UTF-8 bytes, value UTF-8 bytes. Empty keys, values longer than 4096 bytes, duplicate keys, invalid UTF-8, and descriptor/metadata overlap are rejected. Common fields are codec version, source kind, audio exclusion, coding, entropy, smoothing, and intra interval. Metadata is not JSON. The header ends with uint32 CRC32 of every preceding header byte, using the standard zlib CRC32/ISO-HDLC result.

The local streaming demonstration supplies this schema once to the receiver as reliable session setup. Schema packet loss is outside its experiment scope. A future socket transport must deliver this header reliably or explicitly negotiate an equivalent authenticated schema.

## Packet

The packet header uses `!2sBBIIQI`, 24 bytes. A packet is header + payload + 4-byte CRC32.

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 2 | ASCII `SP` |
| 2 | 1 | packet type |
| 3 | 1 | flags: bit 0 Huffman, bit 1 detection valid; other bits rejected |
| 4 | 4 | frame/sequence number, 0..0xFFFFFFFE |
| 8 | 4 | dependency sequence or 0xFFFFFFFF for independent frames |
| 12 | 8 | timestamp in microseconds, uint64 |
| 20 | 4 | payload length, at most 8192 bytes |
| 24 | variable | actual transmitted payload |
| 24+length | 4 | CRC32 of packet header and payload |

| Type | Value | Decoded payload | Dependency |
| --- | --- | --- | --- |
| INTRA | 1 | Full bit-packed scalar tokens | Independent sentinel |
| DELTA | 2 | Changed-channel mask and signed residuals | Previous sequence |
| NO_CHANGE | 3 | Empty, entropy flag false | Previous sequence |
| RAW_FLOAT | 4 | N float32 semantic values | Independent sentinel |
| END | 255 | Empty, entropy flag false | Independent sentinel in writer |

INTRA/RAW_FLOAT restore synchronization. A receiver applies DELTA/NO_CHANGE only when it has accepted the referenced preceding frame and remains synchronized. Every application is validated before the reference is changed. A wrong sequence, timestamp, dependency, token bound, entropy block, or payload is rejected. Lost NO_CHANGE packets also break the chain conservatively, even though their payload would have been empty.

Recorded files are strict: sequence numbers start at zero and are contiguous; timestamps strictly increase. Missing END and trailing bytes after END are errors. Network impairment occurs after serialization and does not damage the clean recorded sender file. Network reception uses CRC errors as loss and discards packets that miss playout; recorded-file parsing reports errors instead of guessing a recovery offset.

## Scalar payloads

Expression token: floor(x × (2^b−1) + 0.5) after clipping x to [0,1]. Pose token: signed round-away-from-zero of x/B × M, with M=2^(b−1)−1 and B the positive bound. Full packing stores pose token + M. The maximum b-bit code is invalid for pose. Each full-state field is appended most-significant-bit first, in channel order. The final byte is padded with zero least-significant bits. Nonzero padding and wrong lengths are invalid.

RAW_FLOAT serializes one big-endian IEEE-754 float32 per schema channel, in semantic units (coefficients and degrees). Nonfinite and out-of-bounds values are rejected. This packet type provides a real float baseline; it is not the default codec.

## Temporal payloads

For N channels, DELTA begins with ceil(N/8) mask bytes. Channel i uses bit `(i % 8)` of byte `i // 8`, so channel zero is the least-significant bit of the first mask byte. Unused high bits in the final mask byte must be zero.

For every set bit, append a signed residual in increasing channel index order. Residuals use ZigZag (`2*d` for nonnegative d, `−2*d−1` otherwise), then unsigned LEB128 with 7 data bits per byte and continuation bit 0x80. Encodings must be minimal; overlong, truncated, zero residual, overflowing int32, out-of-range reconstructed tokens, and trailing data are errors. A DELTA with a zero update is noncanonical; the encoder emits NO_CHANGE for unchanged states.

A changed channel has nonzero residual whose absolute magnitude meets its threshold. Thresholds are integer token steps. The sender retains its transmitted reconstructed state, not the unsent source target. Consequently multiple below-threshold changes accumulate correctly. An intra does not apply the dead band.

## Canonical Huffman payload

Huffman is independent for every packet and uses a fixed deterministic codebook. Symbol weights are:

| Byte symbols | Weight per symbol |
| --- | --- |
| 0 | 4096 |
| 1..3 | 1024 |
| 4..15 | 256 |
| 16..63 | 32 |
| 64..255 | 1 |

Build a min-heap of `(weight, tie_id, tuple_of_symbols)` with leaf tie_id equal to its byte value. Pop two entries, increase every descendant's length by one, and reinsert their merged entry using monotonically increasing tie_id starting at 256. When one entry remains, sort `(length, symbol)`. Starting with code=0 and previous_length=0, left shift code by the length difference, assign it, then increment code. This fully specifies tie-breaking and the version-1 canonical prefix code; no training data is involved.

A compressed block is uint16 decoded byte count, then MSB-first canonical code bits, padded with zero low bits. The decoded count is limited to 4096 bytes. Unexpected trailing bytes, nonzero padding, and incomplete codes are rejected. The transmitter compares the entire compressed block size, including the length field, with the raw payload and uses Huffman only when strictly smaller. The packet flag identifies the chosen representation, so raw fallback is unambiguous. `--entropy none` skips compression attempts. Empty packet types never use entropy coding.

## Accounting

A frame packet always incurs 28 bytes before its semantic payload. The stream's actual frame packet count equals its source frame count, including NO_CHANGE. Packetized rate includes those headers/CRCs but excludes schema setup and END. Container rate includes the actual header, all frame packets, and END. Container overhead is the difference between file size and summed frame-packet sizes.

Raw bytes come from an actually constructed big-endian float32 state. Quantized bytes come from an actually packed full state. Temporal bytes are the actual pre-entropy payload. Payload bytes are the actual selected transmitted payload. Stages are cumulative alternative representations, not independent additive chunks. Do not sum raw+quantized+temporal+payload to calculate a file size.

No audio bytes, UDP/IP headers, FEC, encryption, retransmission, avatar enrollment, or original source pixels are included. These omissions must remain explicit in research tables.
