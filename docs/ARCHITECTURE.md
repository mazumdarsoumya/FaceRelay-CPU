# Architecture

## Processes

| Side | Stage | Code |
|---|---|---|
| Sender | decode video, constant frame rate | `facerelay_cpu/media/video.py` |
| | 478 landmarks, 52 blendshape scores, head rotation | `facerelay_cpu/perception/face_landmarker.py` |
| | select 31 expression controls and three angles | `facerelay_cpu/perception/channels.py` |
| | head shift and log scale from seven stable landmarks | `facerelay_cpu/perception/rigid.py` |
| | subtract reference, transform, quantize, entropy-code | `facerelay_cpu/block/codec.py`, `rangecoder.py` |
| Channel | UDP in the paced run, simulated traces elsewhere | `research/live4.py`, `research/net.py` |
| Receiver | check, decode, hold on loss | `BlockReceiver` in `facerelay_cpu/block/codec.py` |
| | controls to mesh displacement, warp, rigid motion | `facerelay_cpu/renderer/portrait/learned.py` |
| Both | fitted model with its identifier | `facerelay_cpu/block/model.py`, `block/data/rigid_v4.npz` |

## Session set-up

The receiver holds a portrait. `prepare_reference` finds its landmarks, crops it, triangulates the mesh and records the reference state. The sender transmits one 97-byte session header plus one redundancy byte, reliably: magic, version, block length, frame rate, model identifier, reference state (two bytes per control) and CRC-32. A receiver with another model refuses the session. If the portrait is not already at the receiver, it has to be sent too. In the test it was a 9.7 kB JPEG on average, equal to 1.30 kbps spread over 60 s, and it is not included in the reported rates.

## One block

1. The sender collects G = 3 states. The first of them waits two frame intervals, 67 ms at 30 frames/s.
2. `BlockEncoder.encode` returns one datagram that depends only on the session header.
3. `BlockReceiver.push` verifies the CRC, unwraps the block index and decodes at once. Late, damaged and duplicate-late datagrams are counted.
4. `BlockReceiver.play` is called at the playout time of each block. It returns the decoded states. If they are missing it returns the redundant copy when there is one, otherwise the last state repeated (concealment).
5. `LearnedRenderer.render` draws each state.

Decoding a block never needs an earlier block, so a loss of one datagram conceals exactly G frames.

## Renderer

36 features enter a linear basis: 33 control differences (roll is excluded and applied as rotation) and the changes in the squares of both blinks and the jaw. The basis gives displacements of the face mesh in eye distances. Eyelid and mouth openings are multiplied by 1.4 and 1.3. `constrain_mesh` prevents flipped triangles. Each triangle is mapped by an affine transform, sampled bilinearly from the portrait. The mouth interior is filled by `PortraitCompositor`. Finally a similarity transform with the sent roll, shift and size moves the whole frame, background included. The output is a deterministic function of portrait, model and states on a given OpenCV build.

## Two codecs in one package

SCL1 is the earlier sequential codec with 34 controls, Huffman coding and frame differences. It serves as the sequential baseline of the study and stays readable (`docs/FORMAT.md`). SCL2 is the block codec described here (`docs/FORMAT_SCL2.md`). The CLI entry point is `facerelay`. The alias `semanticodec` and the variable `SEMANTICODEC_MODEL` remain for compatibility with files and scripts of earlier versions.
