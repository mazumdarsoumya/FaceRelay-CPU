# V2.2 executed verification

Author: **Soumya Mazumdar**. [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar).

Source measurements: 2026-09-11. Final packaging verification: 2026-09-18. Software/renderer version: **0.2.2**. SCL magic/version: **SCL1 / 1**, unchanged.

## Status and external limits

The supplied V2.1 repository was extended, not rebuilt. The baseline test suite ran before modification. Final CPU codec, renderer, evaluation-unit, synthetic video, impairment, and compatibility tests executed successfully. **This environment could not install MediaPipe, OpenCV, or pytest.** Each package installation was actually attempted; pip returned “No matching distribution found” with no available versions. `python -m pytest -q` failed because pytest was unavailable. The same unittest-compatible suite was executed with Python's standard-library runner.

Execution used Linux x86_64, kernel 6.18.35, Python 3.12.14, NumPy 2.3.5, Pillow 12.3.0, and the NumPy CPU sampler. FFmpeg/ffprobe and Matplotlib were available. These differ from `constraints.txt`; this is not an execution of the pinned macOS environment. No webcam, Apple M4, Colab, Kaggle, real MediaPipe reference preprocessing, real video-to-semantics, or source/output MediaPipe metrics were verified here. Their implemented paths and dependency errors remain separately identified. No GPU was used for rendering.

## Tests before and after edits

| Suite | Executed | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| Uploaded V2.1 before modification | 184 | 180 | 0 | 4 |
| Final V2.2 source | 233 | 229 | 0 | 4 |
| New V2.2 renderer/evaluator tests within final suite | 49 | 49 | 0 | 0 |

Command in each extracted source tree: `python -m unittest discover -s tests -v`. The four skips are the original blank-image/real-face MediaPipe tests, no-face reference integration, and consented real-video retarget integration. No failing old test was removed or reclassified. Raw runner output is retained in [verification_data](verification_data/README.md). The extracted ZIP source also ran all 233 tests: **229 passed, 0 failed, 4 skipped**, in 21.812 seconds. A fresh non-editable installation reported 0.2.2, passed doctor self-tests, and rendered/reopened a 12-frame synthetic portrait video. This final packaging run used Linux kernel 6.18.44 with the same Python/NumPy/Pillow versions. Its log is `verification_data/packaged_source_tests.txt`. Only release documentation/records were added after this test; all tested Python source hashes were checked unchanged in the final repack.

The original uploaded V2.1 ZIP SHA256 is `989b9abc79139738bd62b188c960647bd2f94a12375f691829112522df530e38`. Thirty core/legacy renderer files were verified byte-identical, including SCL serialization, packet handling, quantization, entropy, perception, and the direct decoder. The original V1 SCL fixture still decodes. An actual 45-frame 128×128 comparison of the original V2.1 renderer and the frozen import-isolated renderer produced the same pixel-sequence SHA256: `2ef5cc3ae04b8140ca94642b80c4233b1c5cc910dadfad2cf89a84fe7eabd63e`.

## Screen-recording review

All **341 decoded frames** of the supplied 34.616667-second VFR recording were sampled/processed. A 12-frame uniform overview and important mouth/blink/pose intervals were inspected visually; blink frames 228–243 were inspected consecutively. The recording is not a 60-FPS stream of unique display updates even though its nominal rate is 60.

- The receiver panel had a median **42.25% near-flat rows** before 32 seconds, consistent with unnecessary reference padding. The threshold/region are recorded in the aggregate findings JSON.
- At frame 70, timestamp 9.383333 s, manually read inner-mouth aperture/width was approximately **0.727 source / 0.425 receiver**, with about ±2 half-resolution raster pixels uncertainty. This is one event proxy, not aligned facial NME or a population estimate. It supports investigating jaw under-response.
- During the blink interval, the source eyes visibly closed while the receiver retained open eye texture over several display updates. Frame 234 displayed rounded sender blink coefficients 0.61 / 0.49; these are checked screen text, not the original SCL.
- A displayed source yaw of 30.12° exceeded the repository's default ±15° renderer bound. Exact original launch settings/profile/SCL were not supplied. Pose conservatism is acknowledged; a larger bound was not assumed safe or more accurate.

Later OS selection/dimming overlays are not treated as face-reconstruction measurements. Private recording frames, full OCR traces, and personal media are excluded from the archive.

## Controlled synthetic renderer comparison

Both renderers used the same 180-frame, 30-FPS, 256×256 fixture sequence and reference profile. Decoded-state hashes matched. The exact SCL SHA256 is `c51a47b584b212c54f869d71352921801f6b0ca37090099e1b343edc96b1b7ab`. The fictional fixture has manual test geometry; it does not demonstrate automatic MediaPipe extraction or a human naturalness score.

| Measurement | V2.1 | V2.2 | Scope |
|---|---:|---:|---|
| Jaw control-filter MAE | 0.026161 | 0.005950 | Decoded coefficient vs renderer-filtered coefficient |
| Jaw control correlation | 0.995736 | 0.999780 | Internal control trajectory, not output-extracted jaw |
| Peak mesh mouth aperture, px | 12.358 | 17.133 | Internal geometry at identical reference resolution |
| Yaw control error, degrees | 6.196 | 6.196 | Includes retained clamp; no claimed pose improvement |
| Geometry-limited frame fraction | 0.000 | 0.000 | This synthetic sequence only |

A deterministic geometry sweep on two fictional references checked gains 1, 1.25, 1.5, 1.75 and blink exponents 1, 1.3, 1.6, 2. At blink coefficient 0.6, remaining aperture fraction changed from **0.418 to 0.254** for the selected exponent 1.6; full closure retained 0.03 in both. Mouth opening and blinking stayed monotonic. Combined moderate-pose sweeps retained positive triangle areas (minimum reference area ratios approximately 0.152 / 0.157). This supports engineering bounds, not universal human-face validity.

Ablations were actually rendered. Uniform filtering restored the larger old jaw-filter error. Jaw gain 1 reduced opening range. The reference-relative ablation was inactive on a fixture without an extracted expression baseline and cannot support an empirical contribution claim. Cavity shading changed texture but no human perceptual improvement was scored. Pose/mesh transforms were not replaced. Representative rendered neutral, jaw, partial blink, asymmetric smile, brow, yaw/pitch, roll, and pucker frames were inspected; no obvious black holes or catastrophic tearing appeared in those moderate fixture cases. Mouth interior remains visibly heuristic, and this review is not a user study.

## CPU profile

The primary timing experiment alternated V2.1/V2.2 order per frame and repetition, used three repetitions, and gave each renderer one untimed first-frame warm-up per repetition. There were **540 measured frames per renderer**. `OMP_THREAD_LIMIT=1` and `OPENBLAS_NUM_THREADS=1` were set. It excludes perception, video encoding, and comparison bookkeeping from the timed render call.

| CPU renderer measurement | V2.1 | V2.2 |
|---|---:|---:|
| Mean render latency, ms | 27.297 | 20.512 |
| Median render latency, ms | 26.994 | 20.323 |
| p95 render latency, ms | 29.156 | 21.770 |
| Reciprocal render throughput, FPS | 36.634 | 48.751 |
| Mean warp latency, ms | 25.461 | 18.558 |

Process peak RSS was **49.48 MiB**, cumulative across the paired process, not per-renderer incremental allocation. Process CPU/wall ratio was **99.98% of one core**. This is a Linux CPU renderer measurement, **not a measured M4 or full live pipeline FPS claim**. Sequential comparison timings are also retained and vary with machine conditions; they must not be silently mixed with this profile.

The separate five-process `--help` startup measurement averaged **163.11 ms** (p95 **184.78 ms**), with normal OS file caches. Selected installed distributions occupied 69,120,734 logical bytes for NumPy and 21,060,926 for Pillow. This is not the complete environment/download size. Actual new-user MediaPipe preparation and extraction timings are unavailable.

## Actual byte accounting

| Item | Actual value |
|---|---:|
| Semantic payload | 2,102 bytes |
| Motion packets including headers/CRC | 7,142 bytes |
| Container header | 889 bytes |
| END packet | 28 bytes |
| Whole SCL file | 8,059 bytes |
| Facial payload rate | 2.802667 kbps |
| Packetized facial rate | 9.522666 kbps |
| Payload / packet bits per frame | 93.422 / 317.422 |
| Average packet | 39.678 bytes |
| One-time fictional reference input | 49,970 bytes, separate |

The recurring bitrate is identical for V2.1 and V2.2. Amortizing the actual reference-image size over 10/30/60/300 seconds gives 39.976 / 13.325 / 6.663 / 1.333 kbps of setup overhead; this is analytical amortization, not measured network transfer. No reference pixels or audio were added to ordinary SCL packets.

## Loss, jitter, reordering, and burst behavior

The 0/1/2/5/10/20% sweep used seed 42, 20-ms jitter, and 1% reordering. Both renderers received identical impaired decoded-state hashes.

| Configured random loss | Concealed frames / 180 | Resynchronizations | Mean recovery ms | Synchronized at end |
|---|---:|---:|---:|---|
| 0% | 42 | 2 | 533.3 | False |
| 1% | 84 | 3 | 855.6 | False |
| 2% | 71 | 4 | 591.7 | True |
| 5% | 117 | 3 | 722.2 | False |
| 10% | 126 | 5 | 706.7 | False |
| 20% | 157 | 5 | 860.0 | False |

This is a **compound impairment sweep**, not a pure-loss baseline: even 0% random loss can conceal states because reordering delays exceed the 60-ms playout deadline. A short seeded realization need not produce monotonic errors. Do not infer a population trend from six seconds.

A separately rendered **5% loss + 20-ms jitter, no reordering** run dropped 7 packets, concealed 118 frames, and resynchronized 4 times. Mean recovery was 741.667 ms; the short clip ended unsynchronized. A burst-length-3 run at a 5% configured burst-start probability and 20-ms jitter dropped 21 packets, concealed 90 frames, and resynchronized 4 times (mean 591.667 ms); it also ended before a final recovery. Configured burst-start probability is not the resulting total drop fraction. Explicit lost-delta/next-intra unit tests passed. The receiver never applies a delta to an invalid dependency and resumes at a successfully received intra.

## Pixel / conventional-codec smoke measurements

The public `compare-video --pixel-only` path measured the two fictional V2.1/V2.2 rendered videos: mean full-frame PSNR **36.289 dB**, SSIM **0.978602**. These values describe difference between the two outputs; they are not a quality improvement or source-face reconstruction score.

FFmpeg compression of the six-second **fictional V2.2 rendered clip** at target 32 kbps produced:

| Encoder | Container bytes | Actual kbps | Encode wall s | Full-frame PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|
| H264 | 22,185 | 29.580 | 0.158 | 33.470 | 0.94490 |
| HEVC | 28,092 | 37.456 | 0.474 | 36.685 | 0.97138 |
| AV1 | 26,568 | 35.424 | 1.998 | 39.972 | 0.98256 |

These are successful conventional-codec/evaluator smoke measurements with recorded presets. They are not a fair SCL-vs-video source-quality experiment and must not be compared to the semantic rate as if the payloads represented the same appearance. No heavy learned method was run. Aligned MediaPipe NME, output jaw/pose correlations, real blink F1, LPIPS, identity embeddings, FID/FVD and audio sync were not measured here.

## Source independence, reference policy, and live path

An automated test generated semantic states, serialized SCL, deleted the semantic source array/file, blocked source-video opening, and rendered from the reopened stream/profile. Another deleted a temporary video before SCL rendering. The latter did not encode that video with MediaPipe; it is a source-unavailable renderer test, not the blocked real-video extraction proof. The `.scl + prepared reference` path wrote valid videos with two distinct fictional regression profiles using identical motion; appearance changed with the selected reference. Renderer signatures and call boundaries accept no source image array.

Invalid reference commands returned actionable errors. Missing required reference options failed. Live fixture use was rejected before camera opening; no runtime stock fallback was selected. Webcam reference-capture selection and bounded latest-state rendering paths passed non-camera unit tests using explicit test utilities. The actual camera command returned the expected missing-OpenCV error; camera operation is **not tested**. The supplied/captured user reference remains the sole runtime photographic appearance. This does not perform identity recognition or verify legal ownership of a selected photograph.

## Commands actually exercised

Environment-specific executable prefixes/output directories are normalized below; option combinations are the executed ones. Outputs were created outside the source tree and are excluded from the ZIP except explicitly labeled measurement records.

```bash
python --version
python -m pip install -e . --no-deps --no-build-isolation
python -m unittest discover -s tests -v
python -m pytest -q
semanticodec --help
semanticodec doctor
semanticodec demo --frames 45 --output outputs/core_demo
semanticodec encode synthetic outputs/core_motion.scl --frames 45 --no-render
semanticodec inspect outputs/core_motion.scl --limit 2
semanticodec decode outputs/core_motion.scl outputs/decoded.mp4
semanticodec benchmark synthetic --frames 30 --no-render --profile --output results/core_benchmark
semanticodec experiment synthetic --frames 30 --quant-bits 4 6 --packet-loss 0 .05 --intra-interval 15 --no-render --output results/core_experiment
semanticodec compare synthetic --frames 30 --no-render --output results/core_compare
semanticodec stream synthetic --frames 12 --headless --no-render --output results/core_stream
semanticodec portrait retarget synthetic outputs/retarget.mp4 --fixture 0 --frames 24 --width 128 --height 128 --save-scl outputs/retarget.scl
semanticodec portrait stream synthetic --fixture 0 --frames 24 --width 128 --height 128 --headless --packet-loss .05 --jitter-ms 20 --report results/portrait_stream
semanticodec portrait compare synthetic --fixture 0 --frames 180 --width 256 --height 256 --ablations --plots --output results/v2_2_comparison
semanticodec portrait compare results/v2_2_comparison/motion.scl --fixture 0 --width 256 --height 256 --loss 0 .01 .02 .05 .1 .2 --jitter-ms 20 --reorder-probability .01 --no-video --plots --output results/loss
semanticodec portrait compare results/v2_2_comparison/motion.scl --fixture 0 --width 256 --height 256 --loss .05 --jitter-ms 20 --output results/loss_video
semanticodec portrait compare results/v2_2_comparison/motion.scl --fixture 0 --width 256 --height 256 --loss .05 --burst-loss 3 --jitter-ms 20 --seed 42 --no-video --output results/burst
semanticodec portrait compare results/v2_2_comparison/motion.scl --fixture 0 --width 128 --height 128 --max-frames 8 --profile-repeats 1 --plots --output results/prefix
semanticodec portrait render results/v2_2_comparison/motion.scl outputs/second_reference.mp4 --fixture 1 --width 256 --height 256
semanticodec compare-video --source results/v2_2_comparison/videos/V2.1.mp4 --candidate results/v2_2_comparison/videos/V2.2.mp4 --name V2.2 --fps 30 --width 256 --height 256 --pixel-only --plots --comparison-video --output results/video_difference
semanticodec video-baselines results/v2_2_comparison/videos/V2.2.mp4 --bitrates 32 --fps 30 --width 256 --height 256 --output results/conventional
python scripts/measure_environment.py --output results/environment.json
semanticodec portrait live --capture-reference --camera 0 --width 256 --height 320
semanticodec portrait prepare missing_actual_user.jpg
semanticodec portrait live --fixture 0
```

The full three-repetition timing experiment called `evaluation.profiling.profile_cpu` on the same SCL and 256×256 fixture with `repeats=3`; the one-repetition CLI prefix check additionally verified the public option. The last three commands intentionally exercised missing-dependency/reference/forbidden-fixture errors. `pytest` did not run; the standard-library suite did. Paired-video generation, plot generation, profile export, and prefix SCL serialization completed. Notebook code cells were syntax-compiled; hosted execution remains unverified.

## Audit and remaining limits

Runtime dependencies remain NumPy/Pillow plus the existing optional perception stack. No learned renderer, training loop, neural-weight optimizer, cloud inference, source-pixel side channel, or new GPU requirement exists. The inherited doctor may report an already installed PyTorch package but never requires it. Final static audit searches and packaged-source checks are recorded with the release data. The ZIP excludes environments, caches, private captures, personal images, temporary videos, and generated benchmark directories. The small synthetic records above are intentionally retained under `docs/verification_data` for review.

Single-image unseen texture, extreme pose, mouth interior/teeth/tongue, hair, shoulders, clothing, dynamic background, lighting, and occlusion remain limited. Pose safety bounds and the global mesh guard can attenuate motion. Natural-looking output on moderate fixture controls is a design/engineering result, not proof of photorealism, pixel reconstruction, or parity with a learned method. Full source/output motion-fidelity and actual-user camera measurements still require an environment with the perception dependencies and authorized test media.
