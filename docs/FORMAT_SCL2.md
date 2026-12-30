# SCL2 binary format, versions 1 and 2

SCL2 is a new format. SCL1 (docs/FORMAT.md) is unchanged and still read and written by the package. All integers are big endian.

## Session header (sent once and reliably)

| Field | Bytes | Meaning |
|---|---:|---|
| magic | 4 | `SCL2` |
| version | 1 | 1 for 34 controls, 2 for 37 |
| G | 1 | frames per block: 1, 2, 3 or 5 |
| frame rate | 4 | thousandths of a frame per second |
| model | 8 | first 8 bytes of the SHA-256 of the transform, entropy tables and temporal mode |
| channels | 1 | 34 or 37 |
| reference state | 2 per control | uint16, linear over the control's range |
| CRC-32 | 4 | of all preceding bytes |

That is 91 bytes for 34 controls and 97 for 37. One redundancy byte follows in files and must be agreed in a live session, which makes 92 and 98. (The 0.3.0 text called 92 the header alone.) A receiver with another model must refuse the session.

## Order and range of the controls

Controls 1 to 34 are those of 0.3.0. Version 2 appends `shiftX` and `shiftY`, in eye distances of the reference, range -4 to 4, and `logScale`, the natural logarithm of head size over reference size, range -2 to 2.

## Datagram (5 bytes plus the entropy-coded body)

| Field | Bytes | Meaning |
|---|---:|---|
| flags | 1 | bit 7 = 1, bit 6 = 0, bit 5 = redundant copy present, bit 4 = detection mask present, bit 3 = 0, bits 2 to 0 = step index |
| block | 2 | block index modulo 65536, unwrapped to the value nearest the expected block |
| mask | 0 or 1 | bit i set: a face was detected in frame i. Omitted when all were |
| body | variable | arithmetic codeword, trailing zero bytes removed |
| check | 2 | CRC-CCITT (initial value 0xFFFF) of all preceding bytes |

The datagram length comes from UDP or from the container. Frame time is `(block * G + i) / frame rate`, so variable-rate sources must be resampled first.

## Body

G x N symbols, N the number of controls, in order of temporal frequency, then component. For G of 3 the order is DCT frequency 0, 1, 2. In the comparator model that uses frame differences the first row is frame 1 and each later row the difference of quantized values from the previous frame. Each is coded with the static table that the model assigns to (G, step, frequency, component). Symbols -14 to 14 are direct; symbol 29 escapes to an Exp-Golomb code. The coder is the 32-bit integer coder of Witten, Neal and Cleary with 15-bit totals. If the redundancy bit is set, the G x N symbols of the previous block follow in the same codeword, quantized `r` step indices coarser.

Step sizes: 0.004, 0.006, 0.009, 0.0135, 0.02, 0.03, 0.045, 0.0675.

## File

Session header, redundancy byte, then `uint16 length + datagram` per block, a zero length, a uint32 frame count, and a CRC-32 of the whole file. The last block is padded by repeating the final state, and the frame count tells the reader how many frames are real.
