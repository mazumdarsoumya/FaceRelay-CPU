# V2.2 controlled evaluation

Author: Soumya Mazumdar. [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar).

## A. Direct controlled evaluation

Use one authorized source video and the sender's own reference. Record source/reference hashes, frame range, nominal FPS, output dimensions, software/dependency versions, model hash, and hardware class. Do not publish personal media without permission. No registration, cloud inference, or face-recognition service is used.

```bash
semanticodec encode input.mp4 outputs/motion.scl
semanticodec portrait prepare my_photo.jpg --width 384 --height 384 --output outputs/my_reference.npz
semanticodec portrait compare outputs/motion.scl \
  --reference-profile outputs/my_reference.npz --source input.mp4 \
  --width 384 --height 384 --evaluate --plots \
  --output results/v2_2_comparison
```

This encodes the motion once. The renderer comparison consumes the same SCL bytes and the same prepared profile. Decoded-state hashes must match. The original source is opened only by qualitative/evaluation code after rendering. Omitting `--source` and `--evaluate` permits source-independent reconstruction and engineering metrics; it does not fabricate output-face tracking measurements.

`--max-frames N` limits an existing SCL comparison by copying the first N unchanged motion packets to a separate SCL with a new END packet. The original stream remains untouched. Qualitative/evaluation videos use the corresponding initial timestamp duration on the shared CFR grid. Choose an output directory separate from all inputs.

Add `--profile-repeats 3` for a separate alternating-order CPU profile with one untimed initial-frame warm-up per renderer/repetition. Its `cpu_profile.json` and `cpu_profile_frames.csv` exclude perception, video writing, and comparison bookkeeping from render timings. Use this paired profile for latency comparisons; sequential end-to-end runs can be affected by machine load.

The frozen baseline contains the supplied V2.1 rendering implementation, with isolated import paths. It uses the shared profile so layout/preprocessing differences do not confound the main renderer comparison. To study new reference preprocessing separately, compare profiles prepared with `--framing contain` and `--framing face`, and clearly identify that experiment as a framing ablation.

Primary outputs are `metrics.json`, `metrics.csv`, `frame_metrics.csv`, `latency.csv`, `bitrate.csv`, `robustness.csv`, `summary.md`, `plots/`, `frames/`, and `videos/`. Source/output MediaPipe evaluations appear under `evaluation/V2.1` and `evaluation/V2.2`. All metrics use the definitions in [V2_2_METRICS.md](V2_2_METRICS.md).

## B. Literature context — not a direct score comparison

These are descriptions from official sources, checked on 2026-09-11. No published quality, FPS or bitrate numbers are mixed into the local measured results.

| Method | Source/year | Learned components | Reference/driving input | Hardware/personalization context | Direct scores here |
|---|---|---|---|---|---|
| LivePortrait | [Official paper](https://arxiv.org/abs/2407.03168), 2024; [official repository](https://github.com/KlingAIResearch/LivePortrait) | Pretrained learned portrait animation | Reference portrait and driving motion | Repository supplies inference checkpoints and accelerator setup, including Apple Silicon support. No subject-training stage is part of its ordinary supplied animation example. Hardware performance must be measured under the chosen configuration; a universal GPU requirement is not asserted here. | Not run |
| First Order Motion Model | [Official repository and linked NeurIPS paper](https://github.com/AliaksandrSiarohin/first-order-model), 2019; [arXiv version](https://arxiv.org/abs/2003.00196), 2020 | Task-trained motion/appearance networks | Source image plus cropped driving video and pretrained checkpoint | Official examples include NVIDIA Docker and dataset training/evaluation instructions. Those are not a measurement on this CPU environment. Ordinary checkpoint-based animation does not itself establish per-user training. | Not run |
| SemantiCodec-Lite V2.2 | This repository, 0.2.2 | Off-the-shelf pretrained face perception; deterministic codec and portrait renderer | Receiver's actual-user reference + decoded SCL motion | Required runtime CPU, no user-specific training; renderer measurements documented separately | Only locally executed measurements |

A learned method may have general model training without requiring subject-specific training. Do not collapse these distinctions. Baseline licensing and model terms must be checked before obtaining/running external methods; none of their models or code are bundled here.

## External learned-method outputs

Generate external videos in a separate environment, using the same authorized source/reference/range. Store a manifest with method commit, checkpoint hash/license, training/personalization protocol, inference hardware, resolution, FPS, and any transmitted/setup bytes. Then evaluate the videos with the same code:

```bash
semanticodec compare-video --source input.mp4 \
  --candidate reconstructed_v22.mp4 --name "SemantiCodec-Lite V2.2" \
  --candidate external_method.mp4 --name "External method" \
  --fps 30 --width 384 --height 384 --comparison-video \
  --output results/controlled_external
```

This installs no learned renderer. It compares external output frames, not literature scores. Candidate MP4 sizes describe stored outputs; they are not automatically the network rates of an external method or of SCL. Report rate information from each actual transmission protocol separately. Do not claim state of the art or equality with a learned system before a matched direct experiment.

## Codec baselines

```bash
semanticodec video-baselines input.mp4 --bitrates 32 64 128 \
  --fps 30 --width 384 --height 384 --output results/conventional
```

Optional FFmpeg must provide the selected encoders. Available H.264, HEVC and AV1 encoders are used; unavailable encoders are explicitly listed. The same resampled source and canvas are used, audio excluded, target bitrates and encoder options recorded, actual MP4 bytes measured. Single-pass target bitrate and named presets are transparent starting points, not a claim to exhaustively optimized codec operating points. Full-frame PSNR/SSIM are secondary. Feed these files to `compare-video` with perception enabled for the same aligned-face protocol. FFmpeg's [official codec documentation](https://ffmpeg.org/ffmpeg-codecs.html) defines the encoder interfaces.

## Robustness and ablations

```bash
semanticodec portrait compare outputs/motion.scl \
  --reference-profile outputs/my_reference.npz --width 384 --height 384 \
  --loss 0 0.01 0.02 0.05 0.10 0.20 --jitter-ms 20 \
  --reorder-probability 0.01 --seed 42 --plots \
  --output results/v2_2_loss
semanticodec portrait compare outputs/motion.scl \
  --reference-profile outputs/my_reference.npz --width 384 --height 384 \
  --loss 0.05 --burst-loss 3 --jitter-ms 20 --seed 42 \
  --output results/v2_2_burst
semanticodec portrait compare outputs/motion.scl \
  --reference-profile outputs/my_reference.npz --width 384 --height 384 \
  --ablations --plots --output results/v2_2_ablations
```

Ablations disable one refinement at a time: reference-relative deformation, the increased jaw gain, group filtering, cavity shading, and nonlinear blink response. An absent reference baseline makes that ablation inactive; do not claim a contribution in that case. The same packet impairment seed gives both renderers identical decoded states. Retain mean errors together with concealed/recovered counts and recovery times; end-of-stream synchronization may remain false if the recording ends before a successful intra refresh. This is not permanent decoder corruption.

Use the existing `experiment` command for quantization, threshold, channel and intra-interval codec sweeps. To examine rate/quality/compute, run `portrait compare` on each resulting SCL with the same prepared reference. Only measured face fidelity may be labeled NME in a rate-quality plot; engineering filter error is labeled separately. At identical SCL bitrate, renderer changes can alter appearance/motion without any new transmission bytes.

## Qualitative and human evaluation

`portrait compare` produces matched V2.1/V2.2 videos and, when supplied, an evaluation-only source panel. Uniform frame indices are selected before viewing candidate quality. Additional high-motion events should be selected from source/decoded control trajectories, not from which output looks best. Document blink, jaw and pose events together with uniform samples, and retain failures. Do not beautify one method or independently alter its crop/color.

```bash
semanticodec blind-study --a results/v2_2_comparison/videos/V2.1.mp4 \
  --b results/v2_2_comparison/videos/V2.2.mp4 \
  --seed 42 --trials 12 --output results/blind_study
```

The tool randomizes A/B allocation and writes unfilled rating sheets. Keep `private_allocation.csv` hidden from participants. No participants, responses, MOS, preference percentages, or confidence intervals are generated. Repeated copies of one clip are not independent samples; use several authorized clips and account for participant/clip dependence in a real study.

## Commercial engineering interpretation

Measured render speed, p95, memory high-water mark, startup, selected dependency footprint, reference setup bytes, and recovery complement quality metrics. They do not establish product readiness, network interoperability, or guaranteed real-time M4 performance. The local webcam demonstration uses simulated transport and one in-memory initialization reference; no Internet telepresence signaling/reference-transfer protocol is added. Offline runtime requires installed dependencies and the reference perception asset first.
