# Codec specification, SCL2 as implemented in 0.4.0

The code is authoritative: `facerelay_cpu/block/`. Byte layout: `PACKET_FORMAT.md` and `FORMAT_SCL2.md`.

## 1. State

The 37 controls, in stream order:

| Index | Control | Range |
|---|---|---|
| 1 to 4 | jawOpen, jawLeft, jawRight, mouthClose | 0 to 1 |
| 5 to 20 | mouthFunnel, mouthPucker, mouthSmile L R, mouthFrown L R, mouthLowerDown L R, mouthUpperUp L R, mouthStretch L R, mouthPress L R, mouthRollLower, mouthRollUpper | 0 to 1 |
| 21 to 26 | eyeBlink L R, eyeSquint L R, eyeWide L R | 0 to 1 |
| 27 to 31 | browDown L R, browInnerUp, browOuterUp L R | 0 to 1 |
| 32 to 34 | yaw, pitch, roll, in degrees | ±90, ±60, ±90 |
| 35, 36 | shiftX, shiftY, in eye distances of the reference | ±4 |
| 37 | logScale, natural logarithm of head size over reference size | ±2 |

Shift and scale come from a least-squares similarity between landmarks 33, 133, 362, 263, 168, 6 and 197 of the current and the reference frame.

## 2. Reference

The reference state x_ref is quantized to 16 bits per control in the session header. Encoder and decoder both use the dequantized value. The residual of frame t is r_t = x_t - x_ref.

## 3. Weight

W = 0.5 M / tr(M S) + 0.5 D / tr(D S)

- M = J'J, averaged over mesh vertices. J maps the controls to landmark displacement. It is taken from the fitted face basis with the squared terms linearized at the mean state. The rows for roll, shift and scale follow from geometry.
- D is diagonal: 1/31 per expression coefficient, and 1/3 divided by the square of 15 degrees for each angle, of 0.25 eye distances for each shift axis and of 0.15 for log scale.
- S is the second moment of r on the 24 fitting people.

Each term is divided by the weighted motion energy it carries, so both contribute equally for typical motion.

## 4. Transform

Let U hold the eigenvectors of the second moment of W^(1/2) r, in order of falling eigenvalue. The forward matrix is T = W^(1/2) U, applied to row vectors, and the inverse is U' W^(-1/2). Both are 37 x 37 and stored in the model file.

Over a block of G frames an orthonormal DCT-II follows. For G = 3 the coefficient matrix is c = C_3 R T, with R the 3 x 37 residual block and C_3 the DCT matrix.

## 5. Quantization

q = sign(c) floor(|c| / Δ + 0.4), reconstruction at q Δ. Step index s selects Δ from 0.004, 0.006, 0.009, 0.0135, 0.02, 0.03, 0.045, 0.0675. The frozen setting is s = 2, Δ = 0.009, G = 3. Block lengths 1, 2, 3 and 5 are defined.

Because of the weighting, one step size for all coefficients spreads the error approximately evenly in the metric W.

## 6. Entropy coding

Symbols are coded in order of temporal frequency, then component. Values -14 to 14 map to indices 0 to 28. Index 29 is an escape, followed by an Exp-Golomb code of 2(|q| - 15) + [q < 0] + 1 with equiprobable bits.

The model file assigns one of 40 classes to each (G, s, frequency, component). A class is a Laplacian with a scale between 0.05 and 60 steps, spaced geometrically, turned into integer counts that sum to 2^15. No count is zero. The coder is the 32-bit integer arithmetic coder of Witten, Neal and Cleary (1987). Trailing zero bytes are dropped, and the decoder reads zeros past the end. All entropy-coding arithmetic is integer.

## 7. Decoding

Entropy decoding, multiplication by Δ, inverse DCT, inverse transform, addition of x_ref, and clipping to each control's range.

## 8. Model identifier

The first 8 bytes of a SHA-256 over control names, forward and inverse matrices (big-endian float64), class map and tables (big-endian int32), followed by the temporal mode when it is not "dct". For 0.4.0 it is `fd3b3cc4c2226f6c`, for the 34-control model of 0.3.0 `0a5ef4db6c85c11e`. A refit reproduces the tables to rounding but not necessarily the last bit, so the identifier of a refit can differ. Streams need the shipped file.

## 9. Loss

A block missing at its playout time is replaced by the last decoded state, held for G frames. With redundancy r, each datagram also carries the previous block's coefficients at step index min(s + r, 7). A receiver that waits one more block can then use that copy.

## 10. Comparators that share these parts

`BlockModel(temporal=...)` and `fit_model(spatial=False)` give the coders of the primary evaluation. Scalar coding uses the identity transform with frame differences inside a block and a diagonal metric. "Temporal transform" is the DCT without the spatial transform. "Unweighted transform" is the full transform with the diagonal metric (M left out). The predictive and half-rate coders are in `research/baselines/`.

## 11. Fitted data

One 37 x 37 matrix with its inverse, a class map and a 36-row basis with two gains. No neural network was trained. Fit log: `results/fit4_log.txt`.
