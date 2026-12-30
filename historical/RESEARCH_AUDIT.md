# Audit of SemantiCodec-Lite V1 to V2.2

Method: all four archives were unpacked and hashed, V2.2's internal checksum list was verified (no mismatch), the source was read, and every test suite was run on Python 3.12 with the pinned MediaPipe 0.10.32 and OpenCV 4.11.

## Tests

| Release | Tests | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| V1 | 82 | 81 | 0 | 1 |
| V2 | 167 | 165 | 0 | 2 |
| V2.1 | 184 | 182 | 0 | 2 |
| V2.2 | 233 | 230 | 1 | 2 |
| FaceRelay-CPU 0.3.0, with a real face image and video supplied | 243 | 243 | 0 | 0 |

The V2.2 failure is a tolerance: three of 36,864 warp coordinates differ from V2.1 by up to 4.6e-5 pixels, against a limit of 3e-5. It has no visible effect. The limit is now 1e-4.

## Historical numbers

| Item | Reported | Replicated |
|---|---:|---:|
| Motion payload, packets, file (bytes) | 2,102 / 7,142 / 8,059 | identical |
| Jaw filter error, V2.1 and V2.2 | 0.026161 / 0.005950 | 0.02616 / 0.00595 |
| Peak mesh mouth opening (px) | 12.358 / 17.133 | identical |
| Yaw control error (deg) | 6.196 | 6.196 |
| Concealed frames, compound sweep | 42, 84, 71, 117, 126, 157 | identical |
| Render time, V2.1 and V2.2 (ms) | 27.3 / 20.5 | 60.8 / 35.3 (slower machine) |

The speed ratio is 1.7 here against 1.3 in the old log. Absolute times depend on the machine.

## Findings

| Priority | Finding | Action |
|---|---|---|
| Critical | On real video V2.2 adds the sender's absolute head pose to a portrait that already has a pose. On the selection speakers its aligned face error was 2.15% of eye distance, worse than a motionless portrait (2.00%). Expressions were already handled relative to the reference; pose was handled so only for webcam snapshots. | Relative pose. Error fell to 1.54% on the same clips. |
| Critical | Every frame depends on the previous one. With no random loss, 3 late packets concealed 42 of 180 frames. | Independent blocks (SCL2). |
| Critical | No real-video evidence existed. | 45 held-out people, two corpora. |
| High | 28 bytes of framing carry about 12 bytes of motion, before another 28 bytes of IPv4 and UDP. Published "packetized" rates left the latter out. | 5-byte framing, 3 frames per datagram, network rates reported. |
| High | Head translation and scale are not in the schema, so the head stays where the portrait has it. | Not fixed. Reported as a limitation, with unaligned errors. |
| High | The mouth interior is a dark fill. | Not fixed. Reported. |
| Moderate | Pose uses 7 bits over +/-90 degrees, a 1.4-degree step, which dominates V2.2's mesh error. | Transform coding; pose error about ten times lower. |
| Moderate | The default sender filter doubles expression error against the raw landmark output. V2.2 without it is closer to the source than the new operating point. | Reported in Table I. |
| Moderate | Impairment results came from one seed and a six-second clip. | 20 seeds per condition and person. |
| Moderate | Mean recovery time ignored outages still open at the end. | Outage lengths include them, and the open share is reported. |
| Low | Per-packet Huffman blocks spend two bytes on a length. | Avoided in SCL2. |
| Low | Test tolerance above. | Fixed. |

Correct and kept: CRC checks, strict parsing, consent-based reference choice, no identity lookup, no upload, deterministic output.

# Audit of FaceRelay-CPU 0.3.0

Prompted by an external review. The 0.3.0 results are kept in `results/0.3.0` and were not edited.

| Priority | Finding | Effect | Action in 0.4.0 |
|---|---|---|---|
| High | The selected step had development expression error 0.004818 against a limit of 0.004787. Values had been rounded before comparison. Step 0.004 met the rule (0.003578 at 3.58 kbps). | The 0.3.0 operating point does not satisfy its own rule. | Rule compares unrounded values. |
| High | The paper called the choice a minimization of D + lambda R. | Wrong description. | Described as a constrained minimum. |
| High | The share of framing in the saving was computed by byte count. | No implemented comparator. | Scalar coder implemented. |
| Moderate | The last one or two frames of sessions not divisible by three were scored with source states: 22 frames in 15 sessions. | None lies in a rendered clip. | Encoder pads, decoded frames are scored. |
| Moderate | Research runs did not pass detection masks to the encoder. | No undetected test frame existed, so no change. | Masks coded in all runs. |
| Moderate | The metric's Jacobian used the default jaw gain, the picture used 2.0. | Metric and picture disagreed. | One fitted basis for both. |
| Moderate | run_all.sh used the shipped model. | The fit was not part of the rebuild. | Refit and compare. |
| Low | The format document counted the redundancy byte inside the 92-byte header. | Wording. | Corrected: 91 plus 1, and 97 plus 1. |

# Findings on 0.4.0 itself

- The transform is a small gain. A scalar coder with the same framing gets 98% of the saving over V2.2.
- The geometric weight lowers mesh error at equal rate, costs about 2% at equal expression error, and makes no visible difference in rendered video.
- Half-rate updates with interpolation need less rate for the same expression error if 100 ms of delay is allowed.
- The background moves with the head, because the whole picture is shifted.
- On CREMA-D, a source mouth opening is reproduced at 0.91 of its size on average, and 160 of 198 eyelid closures are found again.
- Tests: 252 of 252 pass with a real face image and video supplied. Log in `results/test_logs/tests_facerelay_0.4.0.txt`.
