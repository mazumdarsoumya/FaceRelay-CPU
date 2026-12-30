# V2.2 metric definitions

Author: Soumya Mazumdar. Protocol identifiers: `same-scl-same-profile-v1` and `v2.2-similarity-iod-v1`.

## Timing and alignment

External source and candidate videos are normalized independently to a shared constant-FPS grid starting at zero with FFmpeg `fps:round=near`. Both use Lanczos aspect-fit resizing and centered black padding to the identical evaluation canvas. No optical-flow motion or original source texture is sent to the receiver. Evaluation-only alignment uses a 2D least-squares similarity transform (scale, rotation, translation; reflection forbidden) fitting candidate landmarks 33, 133, 362, 263, 168, 6, 197 to source landmarks. This removes global image placement/scale/roll for shape metrics. Pose is compared separately in unaligned MediaPipe angles. No independently optimized temporal shift is applied.

Requested durations must agree within one evaluation frame; `--max-frames` selects the same initial range. Every selected frame is evaluated, including difficult motion. Missing detections are counted. Facial metrics use only paired detections; no carried-forward detector estimate is counted as a successful detection. Correlation is null for fewer than three samples or a constant trajectory. Adjacent-sample derivatives use actual timestamps; acceleration requires consecutive successfully observed frame triples. Detection gaps are not filled with invented landmarks.

## Rate and setup cost

| Field | Definition | Interpretation |
|---|---|---|
| semantic payload bytes | Sum of serialized motion packet payload lengths | Actual bytes after entropy selection |
| packet bytes | Sum of complete serialized motion packets | Headers and CRC included |
| container/end bytes | Header bytes and explicit END packet measured separately | Not silently omitted from file size |
| semantic/packet kbps | Respective bytes × 8 / measured stream duration / 1000 | Facial motion only; lower is smaller |
| bits/frame | Corresponding actual bits / number of motion frames | Includes repeated/no-change packets where present |
| reference initialization bytes | Selected reference file/snapshot bytes if known | Separate, once per initialization; no transfer is simulated |
| amortized reference kbps | Reference bytes × 8 / (10, 30, 60, or 300 s) / 1000 | Analytical amortization of actual setup bytes, not additional measured traffic |

Stream duration is final timestamp minus first timestamp plus one nominal frame interval. Integer microsecond rounding may differ slightly from frame-count/FPS. Profile serialization/transport negotiation and audio are not included in reference-image bytes. Candidate MP4 bitrate measures an output video container, **not** the SCL recurring bitrate.

## CPU metrics

`perf_counter` measures controls, geometry, inverse warp/sampling, mouth synthesis, compositing, decoder, simulator processing, and video submission. Mean, median, p95 and reciprocal render FPS are reported. Render FPS is frames divided by accumulated render time; processing FPS includes surrounding comparison bookkeeping and submissions. Final video process flushing is not included in renderer-stage timings. No FPS claim is extrapolated to M4 hardware.

`resource.getrusage` gives process peak resident set size (RSS). This is a **cumulative process high-water mark**, not isolated per-renderer memory. Process CPU percentage is process CPU seconds / wall seconds × 100; a value above 100 may reflect multiple threads. FFmpeg child CPU time is excluded. Missing perception/model execution means real reference-preparation and extraction latencies are unmeasured, not zero. Fixture preparation is labeled manual fixture preprocessing.

## Facial and semantic motion

Let `s_i` be a source landmark, `T(c_i)` the aligned candidate, and `d = ||s_33 - s_263||` the source outer-eye distance. Regional NME is `mean_i ||T(c_i)-s_i|| / d`; lower is better. Region index sets come from the documented MediaPipe groups in `renderer/portrait/topology.py`: face is the union of selected contour/features/anchors, mouth is both inner and outer lip contours, eyes are both eyelid contours, brows include upper/lower eyebrow contours. Mouth-corner NME uses indices 61 and 291.

Mouth/eye aperture is the average upper-to-lower separation projected perpendicular to the endpoint axis, excluding endpoints. Normalized aperture divides by outer-eye distance. Mouth width is distance 61–291, also normalized. Pose yaw/pitch/roll uses signed angular differences wrapped to [-180,180); MAE/RMSE are in degrees. Derivatives use unwrapped trajectories in degrees/s.

For source and candidate blendshape trajectories `a_t,b_t`, MAE=`mean |b-a|`, RMSE=`sqrt(mean (b-a)^2)`, and correlation is Pearson correlation. Mouth aggregates available `mouth*`/`jaw*`, eyes `eye*`, brows `brow*`. Only observed available names enter aggregates. Temporal derivative MAE is `mean |Δb/Δt - Δa/Δt|`; lower is better. These are **mouth-motion** metrics, not audio lip-sync scores.

## Blinks

An event is one contiguous run of blendshape coefficient ≥0.5; its timestamp is the first maximum within the run. Source/candidate events are paired one-to-one by ascending absolute time difference within 150 ms. Precision=matched/candidate events, recall=matched/source events, F1=2×matched/(source+candidate). Undefined denominators yield null, not perfect scores. Timing MAE is mean matched absolute delay. The thresholds, event counts, and timing tolerance are reported; the shared evaluation FPS is recorded in the surrounding report. Blink-event scores require complete paired detections over the selected interval. If detection gaps occur, event scores are null with `not_scored_detection_gaps`, avoiding an apparent continuous blink spanning an unobserved interval. Very low frame rates cannot resolve brief blinks reliably.

## Temporal quality

Aligned residual per landmark is `r_t=(T(c_t)-s_t)/d_t`. Landmark velocity error is `mean ||Δr/Δt||`; acceleration error is `mean ||Δ(Δr/Δt)/Δt||` on consecutive triples. They measure change in reconstruction error, not an independent human flicker score. In the renderer engineering comparison, constant-decoded-state pixel difference reports mean absolute RGB change over repeated identical states; a causal filter may still be settling. Separate exact-repeat/reset tests test deterministic steady-state output and immutable-texture restoration.

## Pixel and appearance measures

PSNR uses RGB MSE and range 255. Identical images have mathematically infinite PSNR; JSON stores null with an explicit identical flag rather than substituting an arbitrary finite cap. SSIM uses Rec.601 grayscale, an 11×11 Gaussian window (sigma 1.5), population local moments, constants `(0.01×255)^2` and `(0.03×255)^2`, and excludes the 5-pixel border. It is a documented local implementation, not an unspecified library variant.

Aligned face, mouth and eye-region crops use the source landmark bounding rectangle enlarged by 12% per dimension (minimum 3 pixels). Candidate pixels are bilinearly sampled by the inverse similarity transform. Crops whose inverse-mapped corners leave the candidate are excluded. Full-frame PSNR/SSIM are secondary because appearance, view and background may differ.

RGB histogram distance averages total-variation distance between three 32-bin channel histograms. Reference-to-render histogram consistency is a coarse **appearance/color** check. It does not establish biometric identity, recognition accuracy, perceptual realism, or equivalence of people. No identity embeddings or identity lookup are used.

## Engineering-only comparison fields

`filter_jawOpen_mae`, other `filter_*` values, and `geometry_*_aperture_px` use decoded controls/internal renderer geometry. They are useful for filtering latency, monotonicity, and deformation ablations. They **must not** be presented as MediaPipe source-versus-output facial fidelity. `semantic_loss_mae` compares impaired decoded states with a clean decoder on the same serialized packets. Because expression coefficients and pose degrees have different units, use the additional grouped errors for interpretation; an aggregate mixed-unit value is only diagnostic.

LPIPS, FID, FVD, face-embedding cosine similarity and learned A/V-sync scores are not implemented or reported by this release. Their model/licensing/sample-size requirements have not been validated here. Audio is not recovered from SCL1 and no A/V-sync claim is made.

References: [MediaPipe task outputs and timestamps](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python), [original SSIM resources](https://www.cns.nyu.edu/~lcv/ssim/), [OpenCV inverse mapping/remap documentation](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).
