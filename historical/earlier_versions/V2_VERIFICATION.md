This is the original 0.2.0 V2 verification record. See [USER_REFERENCE.md](USER_REFERENCE.md) for the 0.2.1 correction and its additional executed tests.

# SemantiCodec-Lite V2 verification

Author: Soumya Mazumdar · [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar)

Executed release checks: 2026-09-11. Software version 0.2.0; SCL1 binary format remains version 1. These results describe the actual available Linux CPU environment and explicitly synthetic fixtures. They are not human-subject, perceptual-quality, Apple M4, or real-camera benchmarks.

## Baseline before modification

The uploaded `SemantiCodec-Lite-Soumya-Mazumdar.zip` was inspected for unsafe archive paths, extracted into a preserved baseline directory, and copied to a separate V2 working directory. Its SHA-256 was and remains:

```text
dd7030d375dd8db6e5af14f331ad7b573d6990fef368cc6e7013bfe23e1edf90
```

Before V2 source changes, the original package was installed locally in editable mode using available dependencies. `python -m unittest discover -s tests -v` ran **82 tests: 80 passed, 0 failed, 2 skipped**, in 5.441 seconds. The two skips required the unavailable pinned MediaPipe package and task asset. Original help, doctor, synthetic demo, inspection, MP4 decoding, and headless synthetic streaming were executed successfully. A baseline 40-frame SCL1 stream is retained as the small, explicitly synthetic compatibility fixture `tests/fixtures/v1_motion.scl`.

## Final package and test results

The V2 editable package was installed, a 0.2.0 wheel was built, and that wheel was installed into a separate environment with `--no-index --no-deps`. The imported package location was checked to be the wheel environment's installed package. Both fictional JPEG assets were present in the wheel. `pip check` reported no broken requirements. This verifies local packaging against the available dependencies; it does not claim a fresh Internet dependency resolution succeeded.

| Executed check | Result |
| --- | --- |
| All original and new tests, from the working tree | 167 total: **163 passed, 0 failed, 4 skipped** |
| Same full suite against the separately installed wheel | 167 total: **163 passed, 0 failed, 4 skipped**, 17.979 seconds |
| Original tests after extension | 82 total: **80 passed, 0 failed, 2 skipped** |
| New portrait tests | 85 total: **83 passed, 0 failed, 2 skipped** |
| `python -m pytest -q` | Attempted; pytest unavailable in this environment |
| Installed `semanticodec doctor` | Codec, Huffman, packet CRC, forced-loss recovery, portrait rendering, jaw response, and neutral restoration self-tests passed |
| Portrait help and command parsing | All implemented portrait subcommands exercised |
| Portrait prepare | Explicit fictional reference preparation/profile output passed; real-photo preparation is an unexecuted integration path |
| Portrait render and benchmark | Real `.scl` readback, CPU frames, MP4 output, CSV/JSON, and measured profiling passed |
| Portrait retarget | Explicit `synthetic` source traversed actual packet encoding and receiver decoding; saved `.scl` and output video verified |
| Portrait stream | Headless synthetic stream with actual serialization, impairment, receiver, and bounded portrait worker passed |
| Portrait demo without a video writer | Installed wheel's `--no-video` command produced profiles, images, `.scl`, and reports successfully |
| Shell scripts | `bash -n` checks passed |
| Notebooks | Both JSON documents and 38 Python code cells parsed/compiled successfully; hosted execution not performed |

The suite uses real `unittest.TestCase` assertions that pytest also discovers. No replacement pytest executable or simulated test output was used. The four explicit skips are the original blank-image and consented-face MediaPipe checks, V2 no-face reference integration, and opt-in actual-video retargeting. The last requires both MediaPipe/model availability and explicitly supplied consented reference/video assets.

## Source-pixel independence and backward compatibility

Automated tests serialize a synthetic semantic source, destroy the source object/file, reopen only the `.scl`, load a reference profile, and render. They prohibit opening `VideoSource` in the receiver-only path. A separate test renders the frozen V1 binary fixture. Another renders the same decoded state sequence with two distinct reference profiles: decoded semantic hashes match while output image hashes differ.

The actual 180-frame demo was also closed and reopened from `.scl` to generate `from_scl.mp4`. The same file generated a second appearance and an impaired portrait video. No original source video exists for these synthetic tests. **The independent two-stage proof using a real source video was not executed**, because MediaPipe/OpenCV integration was unavailable. The real-video commands and opt-in integration tests are implemented, but are not reported as passed.

An audit confirmed that 31 protected source files remained byte-for-byte equal to the supplied baseline: the coding, quantization, perception, decoder, streaming, and media modules, plus the original base/semantic renderer, schematic avatar, dashboard, and codec configuration. All original tests remain unchanged. CLI integration adds a namespace, and the existing session adds an optional generic decoded-frame callback; old callers retain their prior behavior. No SCL1 field, packet representation, entropy coding rule, or codec channel schema changed.

## Actual portrait videos and measurements

Environment: Linux x86-64, Python 3.12.14, NumPy 2.3.5, Pillow 12.3.0, and available FFmpeg. The NumPy bilinear CPU warper and FFmpeg MPEG-4 writer were used. OpenCV, MediaPipe, pytest, and the MediaPipe task asset were unavailable. No GPU or neural rendering framework was used.

Inputs: 180 synthetic frames at nominal 30 FPS, seed 42, `EXPRESSION_POSE`, expression quantization 6 bits, pose 7 bits, intra interval 10, change threshold 1, canonical Huffman, delta coding, sender EMA alpha 0.65. Renderer: 384×384, EMA alpha 0.72, expression gain 0.85, velocity limit 12, yaw/pitch/roll limits 15°/12°/15°, reference background. Reference images are bundled fictional test inputs with manually specified landmark geometry; they are not measured MediaPipe detections.

| Measured output | Fixture A, from disk | Fixture B, same `.scl` | Fixture A, packet loss |
| --- | ---: | ---: | ---: |
| Frames rendered/written | 180 | 180 | 180 |
| Output duration, seconds | 6.000 | 6.000 | 6.000 |
| Processing duration, seconds | 8.032 | 8.957 | 8.343 |
| Effective processing FPS, including video IO | 22.410 | 20.095 | 21.575 |
| Mean portrait render time, ms | 43.628 | 48.238 | 45.294 |
| Geometry-limited frames | 0 | 0 | 0 |
| Output MP4 bytes | 256909 | 290655 | 256572 |

FFprobe independently confirmed MPEG-4, 384×384, 30/1 FPS, 180 frames, and 6.000 seconds for all three videos. Fixture A's initial deterministic preparation measured 89.869 ms; fixture B's measured 91.348 ms. These are **manual-fixture profile preparation** times, not MediaPipe reference-analysis timings. Subsequent disk readback reused the prepared profile, so its report records zero additional preparation time. Timing varies between executions and CPU loads.

Fixture A's disk-render mean stage times were: controls 0.172 ms; geometry 1.311 ms; warp 41.358 ms; mouth synthesis 0.784 ms; compositing 0.002 ms; semantic decode 0.227 ms; video submission 0.391 ms. The renderer samples a complete output image from its reference mesh, so the reference-background compositing stage is intentionally inexpensive. These stage values exclude initial preparation; simulated network delay is distinct from measured network-simulator CPU work. Video finalization and nominal playout budget are reported separately from per-frame CPU latency.

| Serialized semantic stage | Actual bytes in the 180-frame run |
| --- | ---: |
| Raw float32 semantic states | 24480 |
| Full quantized states | 4680 |
| Temporal payload before selected entropy coding | 2683 |
| Selected entropy/raw semantic payload | 2224 |
| Data packets including headers and CRC | 7264 |
| Complete SCL1 container | 8247 |

The measured source duration was 6.000000333 seconds including the final nominal frame interval. Semantic payload was 2.965333 kbps and data-packet rate 9.685333 kbps. Container bytes, reference appearance, output MP4, and audio are separate quantities. The static reference is supplied separately, and audio was absent. These are synthetic test measurements, not a claimed rate for natural conversation.

## Loss recovery and bounded streaming

The actual impaired reconstruction used loss probability 0.05, jitter 20 ms, reorder probability 0.10, playout 150 ms, velocity concealment, and seed 42 on the same intra-10 stream. It dropped **9 packets**, concealed **46 frames**, recorded **8 recovery events**, and ended synchronized. Video output remained 180 valid frames. The renderer received the same concealed/recovered semantic states as the existing receiver.

A targeted test forced loss of delta frame 12, verified concealment through frame 19, and verified exact token resynchronization at intra frame 20. With renderer reset on that recovery, the recovered portrait matched the clean receiver render. Bounded worker tests verified a one-slot pending queue, overwritten-request counts, propagation of the recovery-reset flag, final-state rendering, and shutdown. Camera capture and GUI behavior were not exercised.

## Geometry and visual review

Engineering tests cover neutral appearance, monotonically increasing jaw aperture, mouth-close restoration, monotonically decreasing independent eye apertures, asymmetric smile/frown, brow displacement, pose direction and clamping, missing channels, finite bounds, invalid profile data, cache invalidation, fixed topology, and non-recursive texture restoration. Combined pose grids across both fixtures and 60 seeded semantic states test valid triangle orientation and bounded deformation. Constant-input tests verify stable frames and reset behavior. These are numerical sanity checks, not perceptual naturalness scores.

Actual output frames were inspected for mouth opening, blink, smile, head pose, seams, holes, tearing, and gross distortion. Initial overly broad feature influence limited jaw response; region interpolation and jaw falloff were corrected and mouth frames re-rendered. Shared fixture landmarks were regularized consistently, and frame-duration rounding was corrected. The final inspected videos showed coherent moderate movement without visible triangle seams or large holes in the sampled frames. Oral interior remains visibly heuristic on large openings, and sparse sample inspection is not a human quality study or a guarantee for arbitrary portraits.

## Audit and external limits

The source audit inspected 73 Python files before packaging: no unfinished markers, empty `pass` statements, tutorial comments, hardcoded private paths, prohibited author attribution, or hardcoded GPU invocation were present. Credential-related text matches were legitimate privacy/setup documentation, not secrets. Runtime dependencies remain NumPy and Pillow; the existing optional perception/plots/dev extras are preserved. No PyTorch, TensorFlow, JAX, generative model dependency, or portrait model download was added. The original uploaded ZIP was unchanged.

Package-index access was blocked, so required missing integration dependencies could not be installed here. Real MediaPipe reference preparation, actual input-video perception, OpenCV resampling, webcam GUI operation, Apple M4 execution, and hosted Colab/Kaggle were not executed. Exact pinned fresh-install dependency versions also differ from the already available core versions above. The Mac script, CPU notebooks, actionable errors, and opt-in tests are supplied so these integrations are reviewable and runnable in supported environments; their availability is not substituted for executed evidence.

Single-image geometry cannot reveal unseen facial surfaces, reconstruct changing hair, clothing, shoulders, lighting, occlusion, detailed teeth/tongue, or the sender's dynamic background. The output remains a reference-conditioned animation, not original-pixel recovery. Generated videos, experiment directories, caches, environments, and model files are excluded from the source archive; only the two small non-personal reference inputs and V1 compatibility stream are committed fixtures.

## Reproduce the available checks

```bash
python -m unittest discover -s tests -v
semanticodec doctor
semanticodec portrait demo --frames 180 --intra-interval 10 --output outputs/portrait_verification
semanticodec portrait render outputs/portrait_verification/motion.scl outputs/portrait_B.mp4 --fixture 1 --profile
semanticodec portrait render outputs/portrait_verification/motion.scl outputs/portrait_loss.mp4 \
  --fixture 0 --packet-loss 0.05 --jitter-ms 20 --reorder-probability 0.10 \
  --playout-ms 150 --concealment velocity --seed 42 --profile
semanticodec portrait benchmark outputs/portrait_verification/motion.scl \
  --fixture 0 --profile --output results/portrait_verification
```

With the dev extra installed, the same suite is available through `python -m pytest -q`. With the perception extra, official task asset, and consented files installed, use the real-reference commands in [RUNNING.md](../RUNNING.md).
