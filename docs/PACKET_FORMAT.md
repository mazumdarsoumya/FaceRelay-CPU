# Packet format with a worked example

This page explains the SCL2 datagram. The normative text is `FORMAT_SCL2.md`. SCL1, the earlier format, is in `FORMAT.md`. Neither format changed for this release.

## Bytes on the network

| Part | Bytes | Sent |
|---|---:|---|
| IPv4 header | 20 | every datagram |
| UDP header | 8 | every datagram |
| flags | 1 | every datagram |
| block index, modulo 65536 | 2 | every datagram |
| detection mask | 0 or 1 | only when a frame of the block had no detected face |
| arithmetic codeword | variable | every datagram |
| CRC-CCITT, initial value 0xFFFF | 2 | every datagram |
| session header with redundancy byte | 98 | once, reliably |

Three terms are used in the results. Payload is the codeword. The framed rate adds the 5 bytes of framing. The network rate adds the 28 bytes of IPv4 and UDP headers. Link-layer headers are not counted.

## Flags

| Bit | Meaning |
|---|---|
| 7 | always 1 |
| 6 | always 0 |
| 5 | a coarser copy of the previous block follows in the same codeword |
| 4 | a detection mask byte is present |
| 3 | always 0 |
| 2 to 0 | step index |

A decoder rejects a datagram when bits 7, 6 or 3 differ, the CRC fails, or the mask names a frame outside the block.

## Example

37 controls, G = 3, step index 2, first block. The reference has jawOpen 0.02. The three frames have jawOpen 0.10, 0.18, 0.26 and yaw 1.0, 1.5, 2.0 degrees. The encoder returns 22 bytes:

```text
82 0000 125d294858778e5a73749422360b617203 1e15
|  |    |                                  +-- CRC-CCITT
|  |    +------------------------------------- codeword, 17 bytes
|  +------------------------------------------ block 0
+--------------------------------------------- 1000 0010: no copy, no mask, step index 2
```

Decoded values: jawOpen 0.0994, 0.1746, 0.2498 and yaw 0.9595, 1.4498, 1.9401.

`tests/test_block_codec.py` covers the format, and `examples/scl2_roundtrip.py` runs a session with a lost datagram.

## Limits

The CRC detects damage. It gives no protection against deliberate changes, and nothing is encrypted. An application on an open network has to add authentication and encryption, for example with DTLS or SRTP.
