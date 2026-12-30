# FaceRelay-CPU

CPU-only coding of facial and head motion for low-bitrate avatar communication.

![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![CPU only](https://img.shields.io/badge/compute-CPU%20only-444444)
![Version 0.4.0](https://img.shields.io/badge/version-0.4.0-0B5394)
![Facial motion coding](https://img.shields.io/badge/topic-facial%20motion%20coding-2E8B74)
![Multimedia communication](https://img.shields.io/badge/topic-multimedia%20communication-2E8B74)
![Reproducible from archived data](https://img.shields.io/badge/statistics-reproducible%20from%20archived%20data-7A4FA3)
![Target venue ICMOCE 2027, not yet reviewed](https://img.shields.io/badge/target%20venue-ICMOCE%202027%20%28not%20yet%20reviewed%29-B45309)

Accompanying manuscript: "FaceRelay-CPU: Geometry-Weighted Block Coding for Low-Bitrate Facial Motion Transmission", by Soumya Mazumdar, Vineet Kumar Rakesh and Tapas Samanta.

Research status: manuscript in preparation for ICMOCE 2027 (IIT Bhubaneswar). It has not been peer reviewed, accepted or published. The manuscript is not part of this repository.

## Contents

[Motivation](#motivation) | [Contributions](#contributions) | [Architecture](#architecture) | [Method](#method) | [Experiments](#experiments) | [Results](#results) | [Installation](#installation) | [Quick start](#quick-start) | [Reproduction](#reproduction) | [Structure](#repository-structure) | [Limitations](#limitations) | [Ethics](#ethical-use) | [Licences](#data-models-and-licences) | [Citation](#citation) | [Authors](#authors-and-maintainer) | [Acknowledgments](#acknowledgments-and-disclosures)

## Motivation

A receiver that already holds a portrait can animate it from a few kilobits per second of facial motion. At that scale the packet headers outweigh the motion. A frame with 12 bytes of motion also carries 28 bytes of IPv4 and UDP headers and the codec's own framing. The sequential baseline studied here turns 2.90 kbps of motion into 16.33 kbps on the network. It also codes each frame as a difference from the previous one, so one lost packet stops decoding until the next refresh.

This project measures what a CPU alone can achieve on that problem when headers, loss, delay and the rendered picture are all counted.

## Contributions

1. A block code for 37 facial and head controls. Its distortion weight comes from measured face geometry, and its predictor is the state of the receiver's portrait.
2. An implemented scalar coder with identical datagrams. It separates the gain of grouping frames from the gain of the transform.
3. Two tests on people unseen during development. The second has a protocol committed before its videos were downloaded and compares the code with predictive, principal-component and half-rate motion coders, AV1 and LivePortrait.

Sending facial parameters, transform-coding them and repeating data against loss are established techniques. The related work is described in [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md).

## Architecture

```mermaid
flowchart LR
  subgraph S[Sender, CPU]
    A[Video frame] --> B[MediaPipe Face Landmarker]
    B --> C[37 controls minus reference state]
    C --> D[Weighted transform and 3-point DCT]
    D --> E[Quantizer and arithmetic coder]
  end
  E --> F[Self-contained datagram, 3 frames]
  F --> G[Channel: loss, delay, reordering]
  subgraph R[Receiver, CPU]
    G --> H[Decode, or hold the last state]
    H --> I[Linear face basis]
    P[Reference portrait] --> J[Piecewise-affine warp]
    I --> J
  end
```

A session header is sent once and reliably. It holds the reference state, block length, frame rate and model identifier. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Method

### Facial motion representation

Each frame becomes 37 controls: 31 expression coefficients (jaw, mouth, eyelids, brows), yaw, pitch and roll, horizontal and vertical head shift in eye distances, and the logarithm of head size. Shift and size come from a similarity fit to seven stable landmarks. The codec works on the residual against the portrait's state, `r = x - x_ref`.

### Geometry-weighted block coding

The weight combines the displacement that each control causes on the face mesh with a diagonal term that keeps every control decodable:

```math
W = \alpha \frac{J^\top J}{\mathrm{tr}(J^\top J \Sigma)} + (1-\alpha)\frac{D}{\mathrm{tr}(D\Sigma)}, \qquad \alpha = 0.5
```

`J` maps controls to landmark displacement and `Σ` is the second moment of `r` on the fitting people. The residual is weighted by the square root of `W`, rotated to its principal axes, transformed by a three-point DCT over the block and quantized with step 0.009 and a dead zone. Integer arithmetic coding uses static Laplacian tables. Full specification: [docs/CODEC_SPECIFICATION.md](docs/CODEC_SPECIFICATION.md).

### Self-contained datagrams

A datagram carries three frames behind 5 bytes of framing: one flag byte, a 16-bit block index and a 16-bit CRC. It refers to no other datagram, so a loss costs three frames and nothing after them. An optional mode repeats the previous block at a coarser step. The byte layout is in [docs/PACKET_FORMAT.md](docs/PACKET_FORMAT.md) and [docs/FORMAT_SCL2.md](docs/FORMAT_SCL2.md).

### Reference-conditioned reconstruction

A ridge-regression basis with 36 features maps the decoded controls to mesh displacement. A deterministic piecewise-affine warp draws the portrait, and head shift, size and roll then move the whole picture. No neural renderer is used. Teeth and tongue are not visible in one portrait, so an open mouth shows a dark cavity.

### CPU-only implementation

Landmarks, fitting, coding, rendering, baselines, statistics and tests ran on CPUs. The MediaPipe and LivePortrait networks were pretrained by their authors, and no claim is made about the hardware used for that. See [CPU_ONLY_POLICY.md](CPU_ONLY_POLICY.md).

## Experiments

| | Primary evaluation | External evaluation |
|---|---|---|
| People | 48 CREMA-D actors, 471 clips | 43 other CREMA-D actors, 430 clips |
| Fixed beforehand | codec, renderer and outcomes, before any CREMA-D frame was processed | protocol and all settings, before the 43 actors' videos were downloaded |
| Comparators | sequential baseline, scalar coder, transform ablations, half-rate updates, AV1 | FAP-inspired, PCA, Trioux-inspired, AV1, LivePortrait |
| Protocol | [PROTOCOL_0.4.0.md](research/protocols/PROTOCOL_0.4.0.md) | [PROTOCOL_EXTERNAL_BASELINES.md](research/protocols/PROTOCOL_EXTERNAL_BASELINES.md) |

Fitting used 24 people and selection 33 people from GRID and RAVDESS. Together the two evaluations cover 91 test actors, all that CREMA-D has. The two groups followed different protocols, so their numbers are kept in separate tables. Statistics are paired by person; see [docs/STATISTICAL_VALIDATION.md](docs/STATISTICAL_VALIDATION.md).

## Results

Rates include IPv4 and UDP headers unless marked as payload. Audio, the session header and the portrait are excluded. Every value below is checked against the stored results by `python scripts/check_reported_numbers.py`.

### Primary evaluation, 48 actors

| Coder, same three-frame datagrams | Network rate, kbps | Expression MAE, 10⁻³ | Pose MAE, degrees |
|---|---:|---:|---:|
| Scalar coding | 5.51 | 5.4 | 0.036 |
| Temporal transform | 5.42 | 4.5 | 0.033 |
| Unweighted transform | 5.33 | 4.9 | 0.033 |
| FaceRelay-CPU | 5.09 | 6.1 | 0.041 |

FaceRelay-CPU has the lowest rate in this table and also the largest errors, so rates have to be compared at equal error:

- The sequential baseline needs 16.33 kbps. FaceRelay-CPU needs 68.9% less.
- Grouping frames accounts for about 98% of that saving. The scalar coder reaches 5.35 kbps at the same expression error, and the transform removes a further 4.7% (95% interval 3.5 to 5.9).
- At equal mesh error the weighted transform needs 6.2% less rate than the unweighted one. At equal expression error it needs about 2% more than the simpler transforms.
- The weighting made no visible difference in rendered video.

Rendered video, 144 clips, scored on landmarks detected again in the output:

| Method | Unaligned face error, % of eye distance | Aligned, % | Mouth-opening correlation | Blink F1 | SSIM |
|---|---:|---:|---:|---:|---:|
| Motionless portrait | 15.9 | 3.19 | -0.14 | 0.00 | 0.49 |
| Sequential baseline | 15.9 | 3.04 | 0.78 | 0.55 | 0.50 |
| FaceRelay-CPU | 2.3 | 2.06 | 0.90 | 0.86 | 0.77 |
| Uncoded motion, same renderer | 2.3 | 2.06 | 0.90 | 0.84 | 0.77 |

### External evaluation, 43 other actors

Settings were fixed on development data. The first three competitors are motion coders written here after published ideas. They are not reproductions of the original systems.

| Method | Network rate, kbps | Expression MAE, 10⁻³ | Mesh error, 10⁻³ | Coding wait, ms | Concealed at 5% loss, % | Recovery, ms | Frames/s, one core |
|---|---:|---:|---:|---:|---:|---:|---:|
| FaceRelay-CPU | 5.12 | 6.2 | 1.5 | 67 | 5.1 | 105 | 36 |
| FAP-inspired, predictive | 4.94 | 5.6 | 1.7 | 67 | 9.9 | 216 | 37 |
| PCA, predictive | 4.85 | 6.8 | 1.8 | 67 | 9.9 | 216 | 36 |
| Trioux-inspired, half rate | 4.22 | 5.2 | 3.0 | 100 | 6.2 | 174 | 53 |

FaceRelay-CPU does not have the lowest bitrate. At equal expression error it needs 6.2% more than the FAP-inspired coder, 4.0% more than PCA and 27.2% more than the half-rate coder (all adjusted p < 10⁻⁷). The predictive coders save rate by letting three datagrams depend on each other. When every datagram must be independent, FaceRelay-CPU needs 5.9% less than FAP-inspired and 6.7% less than PCA. At equal mesh error the chained predictive coders are within about 1% of it, slightly cheaper. The half-rate coder never reaches its mesh error.

Its advantages are therefore limited to independent datagrams, faster recovery after loss and, against half-rate updates, a shorter wait and a lower mesh error.

![Rate against expression and mesh error for six coder variants, mean of 43 people](figures/external_rate_distortion.png)

### AV1 and LivePortrait, restricted subsets

These two are different kinds of system, and neither covers the full test group.

| Method | What was run | People | Network rate, kbps | Unaligned face error, % | Mouth correlation | Blink F1 | SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| AV1, similar rate | SVT-AV1 through FFmpeg, 192 pixels, quarter frame rate, CRF 63 | 22 | 5.49 | 2.56 | 0.75 | 0.49 | 0.80 |
| AV1, higher rate | SVT-AV1, 256 pixels, full frame rate, CRF 63 | 22 | 14.51 | 1.27 | 0.94 | 0.86 | 0.89 |
| LivePortrait | official network and weights, renderer only | 6 (300 frames) | not applicable | 0.78 | 0.97 | 1.00 | 0.90 |

On the same 22 people FaceRelay-CPU has 2.2% unaligned error, 0.94 mouth correlation and 0.78 SSIM. AV1 keeps the real mouth and background. It was not tested under packet loss, and these settings do not represent AV1 in general.

LivePortrait is a neural renderer driven here by the source frames. It is not a communication codec, so no bitrate is assigned. On the same 300 frames FaceRelay-CPU has 2.2% unaligned error, 0.93 mouth correlation and 0.79 SSIM. LivePortrait is clearly more accurate and needs about 17 s per frame and 520 MB of weights on one CPU core. Its blink score rests on 4 closures.

All tables: [EXTERNAL_BASELINE_RESULTS.md](EXTERNAL_BASELINE_RESULTS.md).

### Packet loss and delay

At 5% independent loss and 140 ms of total delay on the 48 actors, the sequential baseline conceals 49.3% of frames in outages averaging 664 ms. FaceRelay-CPU conceals 4.9% in outages of 105 ms. With redundancy, at 6.30 kbps and a 200 ms budget, 0.3% are concealed.

Blocks have a cost. When delay varies by 0 to 100 ms and the budget is 140 ms, the three-frame code misses 26.7% of frames, while the baseline misses none. The channel is simulated.

### CPU throughput and latency

One core of an "Intel(R) Xeon(R) Processor @ 2.60GHz" virtual machine (family 6, model 106), video file in, video file out:

| Quantity | Value |
|---|---:|
| Throughput at 256 x 256 output | 38.5 frames/s (28.6 to 42.8 over nine runs) |
| Throughput at 512 x 512 output | 25.0 frames/s |
| Landmarks | 17.2 ms per frame |
| Coding and decoding | 0.32 ms per frame |
| Rendering, 256 x 256 | 6.5 ms per frame |
| Peak memory | 198 MiB |
| Two processes over local UDP, frame arrival to rendered frame | 133 ms median, 138 ms at the 99th percentile |

The UDP figure includes the 67 ms wait for a three-frame block and a 60 ms playout margin. It excludes camera capture, display and any Internet path. With a 40 ms margin 2.26% of frames were concealed. Live conferencing over the Internet has not been demonstrated. Method: [docs/CPU_BENCHMARKS.md](docs/CPU_BENCHMARKS.md).

![Frames per second and peak memory of six methods on one core](figures/external_cpu_complexity.png)

## Installation

Python 3.11 or 3.12 on a CPU. Tested on Linux x86-64.

```bash
git clone https://github.com/mazumdarsoumya/FaceRelay-CPU.git
cd FaceRelay-CPU
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[perception,plots,research,dev]" -c constraints.txt
facerelay doctor
```

The codec alone needs only NumPy and Pillow (`pip install -e .`). OpenCV and MediaPipe come with the `perception` extra; the tests need it too.

The Face Landmarker is not bundled. `facerelay model` downloads it from Google's model host.

## Quick start

Without any video or model:

```bash
python examples/scl2_roundtrip.py                          # SCL2: encode, lose a datagram, decode
facerelay demo --frames 60 --no-video --no-render          # synthetic SCL1 stream
facerelay portrait demo --frames 24 --no-video --output outputs/portrait_demo
```

With your own video and a portrait you may use:

```bash
facerelay model
facerelay scl2 encode talk.mp4 talk.scl2
facerelay scl2 inspect talk.scl2
facerelay scl2 render talk.scl2 out.mp4 --reference portrait.jpg
```

## Reproduction

| Level | What it shows | Command |
|---|---|---|
| 1 | the installation works on a CPU | `make smoke` |
| 2 | every reported number, test and data figure follows from the archived measurements | `make stats` |
| 3 | the full study from the original videos; many hours, about 2 GB of downloads | `bash research/run_all.sh` |
| 4 | history of protocols, settings and earlier versions | [historical/README.md](historical/README.md) |

Commands, seeds, checksums and known deviations are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). All these people have now been examined, so repeating the evaluation checks the computation and gives no new independent confirmation.

## Repository structure

```text
facerelay_cpu/   package: block codec (SCL2), first codec (SCL1), perception, renderer, CLI
research/        study scripts, external baselines, frozen protocols
results/         archived measurements and expected values (see results/README.md)
figures/         data figures without corpus images
notebooks/       CPU notebooks that call the research scripts
tests/           test suite
docs/            architecture, format, statistics, benchmarks, limitations
examples/        small runnable examples
scripts/         environment, checksum and number checks
historical/      provenance of earlier versions
```

## Limitations

- No person rated the output. Accuracy is measured by a landmark detector that also supplies the input.
- No live Internet call, camera or display was tested. Loss and delay are simulated, or measured on one machine.
- All data are frontal studio recordings of scripted English.
- The background moves with the head. Teeth and tongue are not drawn.
- The geometry weighting has no visible benefit in rendered video.
- Constant frame rate only, one portrait, no audio.

More in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Ethical use

Animate only portraits of people who agreed to it, and tell viewers that the picture is synthetic. The software uploads nothing, performs no identity lookup and never substitutes another face when preparation fails. Emotion labels and audio in the corpora were not used. Recorded motion, prepared profiles and session headers describe a person's face, so treat them as personal data.

## Data, models and licences

No recording, portrait, landmark file or pretrained network is redistributed. Sources, terms and checksums are in [DATASET_CARD.md](DATASET_CARD.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The original source code is under the MIT licence in [LICENSE](LICENSE). Five files of fitted numeric tables were estimated partly from RAVDESS (CC BY-NC-SA 4.0). They are outside the MIT statement until their status is settled; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

Cite the software through [CITATION.cff](CITATION.cff). The manuscript has no DOI, page numbers or publication date. Until that changes, refer to it as:

> S. Mazumdar, V. K. Rakesh, and T. Samanta, "FaceRelay-CPU: Geometry-Weighted Block Coding for Low-Bitrate Facial Motion Transmission," manuscript in preparation.

## Authors and maintainer

Repository owner and maintainer: Soumya Mazumdar, reachme@soumyamazumdar.com, ORCID [0009-0006-3521-9557](https://orcid.org/0009-0006-3521-9557).

Manuscript authors, in order: Soumya Mazumdar, Vineet Kumar Rakesh, Tapas Samanta. See [AUTHORS.md](AUTHORS.md).

## Acknowledgments and disclosures

The authors thank the creators of the GRID, RAVDESS and CREMA-D corpora. An AI system (Claude, Anthropic) was used to write software, run the experiments and draft text, this documentation included. The authors are responsible for the content.
