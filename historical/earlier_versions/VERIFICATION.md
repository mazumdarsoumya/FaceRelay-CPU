This is the preserved V1 verification record. See [V2_VERIFICATION.md](V2_VERIFICATION.md) for the current extension and its executed checks.

# Verification record

Author: Soumya Mazumdar · [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar)

Release verification date: 2026-09-10. Software 0.1.0, SCL1 format 1.

## What was actually executed

A clean staging copy of the deliverable files was installed into a separate Python environment, and its package import location was checked. The core editable installation succeeded with `pip install --no-index --no-build-isolation -e .` using locally available dependencies. `pip check` reported no broken requirements. This was an offline local build check, not a claim that a fresh Internet dependency resolution or Apple installation was tested.

Environment: Linux x86-64; Python 3.12.14; NumPy 2.3.5; Pillow 12.3.0; FFmpeg available. No GPU or PyTorch was used.

| Check | Executed result |
| --- | --- |
| Installable package and console entry point | Passed in a separate verification environment |
| `semanticodec --help` and each subcommand help | Passed |
| `semanticodec doctor` | Passed core, entropy, packet serialization, and forced-loss self-tests |
| Full suite through `python -m unittest discover -s tests -v` | **80 passed, 2 explicitly skipped; 82 tests total** |
| `python -m pytest -q` | Attempted; unavailable because pytest was not installed and dependency downloads were blocked |
| Quantizer/property tests | Exhaustive supported expression/pose levels and thousands of deterministic randomized cases passed |
| Corruption tests | Every byte position in a representative packet was flipped; CRC rejection passed |
| Synthetic .scl disk round trip | Passed for 180 frames, including entropy, packet serialization, file readback, and reconstructed tokens |
| Receiver-only MP4 decoding | Passed; FFprobe confirmed 180 frames, 640×480, 30 FPS, MPEG-4 visualization output |
| Synthetic packet-loss run | Passed; received/rejected/concealed states and refresh recovery measured |
| Incremental synthetic stream command | Passed with headless simulated loss/jitter |
| Benchmark/profile command | Passed; JSON and frame CSV written |
| Parameter sweep | 24 real synthetic runs completed; CSV/JSON/manifests and measured plots generated |
| Baseline comparison | Four real synthetic baseline streams created and measured |
| Renderer inspection | Both controls and schematic avatar changed with decoded state; generated dashboard inspected; overlapping heading fixed |
| Shell scripts | Syntax checked; Mac-specific execution requires macOS |
| Notebook validation | JSON structure and all Python code cells parsed/compiled; not executed on hosted Colab/Kaggle |
| Source audit | 54 Python files inspected; no pass statements, unfinished markers, tutorial comments, private hardcoded paths, or prohibited authorship found |

The tests are unittest-compatible pytest tests. Running them under unittest exercised their real assertions and parameter loops; no replacement pytest command or simulated test-runner output was created. The two skips are the actual MediaPipe blank-image integration test and opt-in consented-face image integration test. They require the pinned dependency and local model asset.

## Synthetic verification measurements only

The following bytes were read from the actual 180-frame verification run. This is a deterministic synthetic codec fixture, not a real-face benchmark or a claim about M4 speed or perceptual quality. Audio is excluded.

| Serialized stage | Actual bytes |
| --- | ---: |
| Raw float32 semantics | 24480 |
| Full quantized states | 4680 |
| Temporal payload before entropy | 2523 |
| Selected transmitted entropy/raw payload | 2102 |
| Data-frame packets including CRC and framing | 7142 |
| Complete .scl file | 8125 |

The file size matched the sum of serialized writer bytes. The default synthetic fixture reconstructed the exact transmitted token states from disk. Dequantized coefficients still have quantization error, and default EMA intentionally changes the source trajectory; a bit-exact token round trip does not imply lossless original floating-point motion.

For the impaired fixture: 180 frames; seed 42; configured loss 0.05; intra interval 10; jitter 20 ms; reorder probability 0.10; playout budget 150 ms; velocity concealment. The actual run dropped 9 packets, observed 12 reordered arrivals, concealed 46 frames, and recorded 8 recovery events. It ended synchronized. Tests separately forced a known delta loss at frame 12 and verified rejection through frame 19 and exact recovery at intra frame 20. Lost-intra and disabled-refresh cases were also exercised.

Generated experiment directories, temporary movies, input caches, validation environments, and model files are excluded from the repository ZIP. These tables are explicitly synthetic verification evidence; the repository contains no substituted human-video results.

## External verification limits

The execution platform blocked package-index access; pip/uv dependency fetches returned no matching distributions or HTTP 403, and the upstream model downloader reported unavailable Internet access. Consequently **real MediaPipe inference, OpenCV capture/video reading, webcam GUI behavior, Apple M4 execution, hosted Colab, and hosted Kaggle were not executed here**. The implementations, setup paths, notebook cells, and opt-in integration tests are included, but their presence is not represented as a passed platform test.

The code targets the verified Tasks API and a pinned release with published ARM64 Mac and Linux x86-64 wheels. The package itself was installed and tested using locally present core dependencies; the conservative constraints file uses different fixed NumPy/Pillow versions for new installations and that exact dependency combination was not installed in this environment. Pytest and nbformat were also unavailable; notebook checks used direct JSON validation and Python compilation, not an unrun nbformat validator.

The default renderer is schematic and does not reproduce original pixels or identity. Audio, a physical network transport, photorealistic avatar integration, FEC, and pixel-codec comparative experiments are outside this release. The README, format specification, and experiment protocol explain the applicable measurement scope.
