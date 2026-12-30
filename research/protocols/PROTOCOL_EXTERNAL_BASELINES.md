# Protocol: prospective comparison with external methods

Written and committed before any video of the test people was downloaded.

## Test people

CREMA-D has 91 actors. The 0.4.0 study used 48. The other 43 were checked with `research/baselines/people.py audit`: no video, landmark file, portrait or result row of theirs exists here. Only the public list of file names had been read, to draw the first 48. The 43 form the test set of this comparison (corpus name `crema2`). After it they are used, and may not serve as an unseen set again.

Clips: the rule of the 0.4.0 study. Of each actor's sorted file names, 11 at an even stride; the first gives the portrait, ten give motion. Clips under 50 frames or without any detected face are dropped and counted.

The historical 48-person results stay as they are.

## Methods

| Method | Status |
|---|---|
| FaceRelay-CPU | frozen 0.4.0 setting, model fd3b3cc4c2226f6c |
| FAP-inspired | literature-inspired. Prediction from the decoded past, one step per parameter times a global factor, arithmetic coding, after the low-delay mode described by Tekalp and Ostermann (2000). It carries the study's 37 controls, not the 68 FAPs, and uses static tables. Not a conforming MPEG-4 stream. |
| PCA | literature-inspired. Principal components with temporal prediction, after Tao et al. (1999) and US patent 6,069,631. Fitted on the 24 fitting people. The 16-frame DCT mode is excluded by the delay limit. |
| Trioux-inspired | literature-inspired, from the abstract of the ICME 2025 paper only. The full text could not be opened here (bot check on HAL, paid copy at IEEE). Number of blendshapes, bit depth, update rate with linear interpolation. |
| AV1 | real codec, SVT-AV1 through FFmpeg, preset 6, low-delay prediction. |
| LivePortrait | official network code (Hugging Face space KwaiVGI/LivePortrait, revision a5317308) and official weights (model repository revision 82a4fa67), PyTorch on the CPU. The face detector is replaced by the study's crop; motion is absolute. Neural renderer, not a codec: no bitrate is assigned. |

All motion coders share the controls, detection masks, arithmetic coder, 5-byte framing and renderer. AV1 and LivePortrait see the same 256 x 256 source crop.

## Tuning (finished)

On the 33 selection people only. Each method had 24 to 56 candidates. Rule for motion coders: lowest rate with IPv4 and UDP headers such that mean expression error is at most 0.0060048 and pose error at most 0.33455 degrees (the limits of the 0.4.0 rule), the wait is at most 3 frame intervals, and at most 10% of frames are concealed at 5% independent loss.

Chosen, see `results/external_settings.json`: FaceRelay G 3, step 0.009. FAP G 3, step 0.009, intra every 3 datagrams. PCA 30 components, G 3, step 0.009, intra every 3 datagrams. Trioux-inspired 31 blendshapes, 6 bits, every second frame, two samples per datagram.

On these people FaceRelay needed 4.30 kbps, FAP 4.08, PCA 4.11 and Trioux-inspired 3.52. So the expectation is that FaceRelay does not have the lowest rate.

FAP and PCA are also run with every datagram independent ("FAP independent", "PCA independent"), because a chain of three datagrams buys rate with loss spread. That comparison is secondary.

AV1: 18 settings (128, 192, 256 pixels; full, half, quarter frame rate; CRF 58, 63). Two are fixed from the earlier 48 people: the one closest to the avatar's rate (192, quarter rate, CRF 63) and the cheapest that matched its unaligned error and mouth correlation (256, full rate, CRF 63).

## Primary outcomes, two-sided Wilcoxon signed-rank by person, Holm over five

1 to 3. Rate with headers at FaceRelay's expression error, FaceRelay against FAP, PCA and Trioux-inspired. Interpolated by person in log rate and log error over the method's own quantizer sweep. No extrapolation: people outside the sweep are dropped and counted.
4. Unaligned face error, avatar against rate-matched AV1.
5. Mouth-opening correlation, avatar against rate-matched AV1.

## Secondary

Rate at equal mesh error; expression error at equal rate; the independent variants; rendered metrics; network trials; timing; LivePortrait on 6 people at an even stride, the first 50 frames of the first clip, because one frame takes more than ten seconds on this machine. Those 300 frames are descriptive, without tests.

## Metrics

Payload, framed and network rate; expression and pose error; aligned and unaligned landmark error; blink precision, recall and F1 (closures of both eyes pooled, threshold 0.4, window 150 ms); mouth correlation; SSIM on the source face box; concealed fraction; recovery time (length of a concealed run); frames per second, mean and P95 stage time, peak memory on one core; stored model size. Session header and portrait are reported apart. Not applicable is written N/A.

Rendering: three clips per person. AV1: two clips for every second person.

## Channel

One trace per trial, a function of time on a 1 ms grid, read by each coder at its own send times: 5% independent loss; 5% loss in 100 ms bursts; delay varying from 0 to 100 ms; reordering (5% of datagrams held 34 to 100 ms); and a mixture of bursts, 0 to 60 ms and reordering. Total delay from capture to display: 110, 140 and 200 ms. Nominal budgets, without processing time. 20 trials. AV1 is not put through loss: that would need a concealing decoder, which FFmpeg does not provide in a comparable form. LivePortrait has no channel.

Intervals: 95% bootstrap over people, 10,000 resamples, seed 20270131.

## Reporting

No setting changes after this commit. All outcomes are reported, whoever wins.
