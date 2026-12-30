Current identity and webcam capture behavior: [USER_REFERENCE.md](USER_REFERENCE.md). Software 0.2.1 keeps SCL1 format 1.

> Written for the SCL1 codec and the first portrait renderer, which FaceRelay-CPU 0.4.0 still contains. Test counts and version numbers below are those of that earlier version. For the 0.4.0 codec see `CODEC_SPECIFICATION.md` and `ARCHITECTURE.md`.

# Reference-Conditioned Semantic Video Reconstruction

## SemantiCodec-Lite V2: Training-Free CPU-Only Reference-Conditioned Semantic Video Reconstruction

Author: **Soumya Mazumdar**  
[LinkedIn](https://www.linkedin.com/in/soumyamazumdar) · [GitHub](https://github.com/mazumdarsoumya)

V2 adds an independent reference-conditioned renderer to software version 0.2.0. SCL1 format version 1 and the existing semantic codec remain intact. The original schematic avatar and semantic control panel remain available through their original commands.

## Motion and appearance

The `.scl` stream supplies motion. A separately supplied image supplies appearance. The runtime renderer does not read the original source video or optical flow. In camera self-capture mode, one explicitly selected webcam frame is initialized as separate reference appearance before streaming; subsequent camera frames are not renderer inputs. Its public rendering method accepts `SemanticState` and an optional microsecond timestamp. The live application may display camera pixels in a panel explicitly labeled **SOURCE / LOCAL SENDER ONLY**; ongoing camera frames never enter `ReferenceRenderer.render`. The one-time prepared reference texture is a separate input.

```mermaid
flowchart TD
    A["Camera or source video"] --> B["Existing semantic encoder"]
    B --> C["SCL1 packets"]
    C --> D["Existing network simulator and receiver"]
    D --> E["DirectMotionDecoder"]
    E --> F["Decoded SemanticState"]
    R["Receiver reference image"] --> P["Deterministic reference preparation"]
    P --> G["CPU portrait renderer"]
    F --> G
    F --> H["Existing schematic and semantic views"]
    G --> V["Animated reference portrait"]
```

This is semantic-driven portrait animation, not lossless or pixel-matched video decompression. The reference must already be available at the receiver. Reference initialization bytes, semantic motion bytes, and audio are separate quantities. No reference texture is added to normal semantic packets.

## Training and hardware

SemantiCodec-Lite V2 requires no custom model training, no fine-tuning, no identity-specific training, and no renderer training. The codec and portrait renderer are deterministic. The project continues to use an off-the-shelf pretrained MediaPipe face perception component; it does not claim that the complete system contains no machine learning.

The required renderer uses CPU NumPy and Pillow. When OpenCV is installed, `--warp-backend auto` selects its CPU `remap` implementation; otherwise NumPy performs bilinear sampling. `--warp-backend numpy` explicitly selects the portable reference implementation. No PyTorch, TensorFlow, CUDA, MPS, GPU kernels, neural portrait checkpoint, personalization recording, optimization session, or cloud inference is required. MediaPipe continues to use the CPU delegate from V1.

## Reference preparation

```bash
facerelay portrait prepare reference.jpg
facerelay portrait prepare reference.jpg --output outputs/reference.npz
```

Preparation reads JPG/JPEG/PNG, applies EXIF orientation, fits the full image inside the output canvas, runs the existing Face Landmarker, and validates the face geometry. There is no artificial delay or training stage. It reports measured preparation milliseconds, image dimensions, face bounds, reference pose, vertex/triangle counts, CPU status, and cache hit/miss.

Use one clear, near-frontal face with open eyes and an unobstructed mouth. A relaxed, closed-mouth image works best. References must have at least 128 pixels on each side and at most 24 megapixels. Faces occupying less than approximately one quarter of the output canvas, cut-off face contours, nearly closed eyes, and strongly oblique reference poses are rejected. Preparation rejects reference yaw over 25°, pitch over 20°, or roll over 25°; these are conservative input-validation bounds, not quality guarantees. Automatic face detection does not verify that only one person is present; supply a single-face image.

Output defaults to 384×384. Even dimensions from 96 to 1536 are supported. Image fitting preserves aspect ratio and pads using a stable border color. The prepared reference appearance, rather than a canonical frontal image invented by the renderer, is the neutral output. No face recognition, identity comparison, or embedding lookup is performed.

MediaPipe landmarks supply image coordinates and relative depth. The implementation selects stable face-oval, lip, eyelid, eyebrow, nose, cheek, and chin indices from the published face topology. It constructs fixed Delaunay connectivity once, adds surrounding anchors, and prepares a coarse feathered head mask. Geometry uses the same landmark indexing convention as the existing Tasks model; new perception models should be validated with real-photo integration tests before changing the pin. [MediaPipe Face Landmarker Python guide](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python); [published landmark connections](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py).

## ReferenceProfile and cache

A profile stores the prepared RGB texture, 2.5D vertices, fixed triangle indices, semantic region membership, a feathered head mask, and small preparation metadata. It stores no face-recognition embedding. Geometry and texture arrays are read-only in memory. The `.npz` profile format has its own version 1, separate from software and SCL1 versions. Loading disables pickles, checks archive/array sizes and CRCs, and validates geometry, indices, bounds, masks, and metadata. Profile writes are atomic and use private temporary-file permissions.

The cache key includes reference content SHA-256, output dimensions, renderer version, preparation version, profile version, and any explicitly supplied model's content hash. For the normal pinned model it includes the stable upstream model identifier. Changing the pinned upstream bundle requires incrementing preparation version. Color and rendering controls do not change prepared geometry; those runtime settings are recorded in benchmark configuration instead.

The CLI disables persistent caching by default. The following are legacy default locations used only if an API caller explicitly opts into caching without choosing a directory:

| Platform | Default |
| --- | --- |
| macOS | `~/Library/Caches/FaceRelay-CPU/portraits/` |
| Linux | `$XDG_CACHE_HOME/facerelay-cpu/portraits/`, or `~/.cache/facerelay-cpu/portraits/` |

`--cache-dir outputs/portrait_cache` explicitly opts into a private authorized cache. Each cache read validates the selected image hash, prepared pixels, size, and key; a mismatch raises an error instead of reusing another appearance. `--refresh-cache` repeats preprocessing. `--no-cache` avoids persistent caching. A prepared `--reference-profile outputs/reference.npz` works without MediaPipe or its model at rendering time; specify the profile's original `--width` and `--height`. Both image-based and profile-based rendering stay local. Do not share a real person's cached profile without the same permission you would need to share their portrait.

## Semantic-to-geometry mapping

The actual stream schema drives a name-to-value map. Missing controls are neutral zero; unknown controls have no portrait influence. Expression inputs are bounded to [0,1]. Pose controls use documented renderer limits independently of codec quantization bounds. NaN and infinity are rejected before geometry or sampling.

| Region | Implemented controls and response |
| --- | --- |
| Jaw/chin | `jawOpen`, `jawLeft`, `jawRight`, `jawForward`; lower-face displacement with smooth spatial falloff |
| Mouth aperture | `mouthClose`, `mouthFunnel`, upper/lower lip raise/lower controls, left/right lip press |
| Mouth outline | Left/right smile, frown, stretch, global lateral mouth movement, pucker and funnel width contraction |
| Lip detail | Upper/lower roll and shrug; outer lip contours move relative to inner contours |
| Eyes | Independent left/right blink, squint, and widening; upper/lower eyelid deformation |
| Brows | Independent downward and outer-up movement; shared inner-up control |
| Nose | Local left/right sneer approximation |
| Pose | Bounded yaw, pitch, and roll applied to 2.5D reference geometry |

Not every FULL channel is visibly rendered. Eye gaze direction, cheek puff, dimples, and unlisted fine controls remain available in the semantic stream/control panel but do not have dedicated portrait deformations in V2. This reduced rendering vocabulary is explicit, rather than treating arbitrary motion as successful reconstruction.

All left/right names refer to the subject's anatomical side: subject-left appears on the image's right in an unmirrored frontal view. The default expression gain is 0.85. Reference pose is retained as metadata; transmitted pose values act as bounded motion relative to that supplied reference. They do not establish calibrated absolute head orientation between different identities.

Feature movements define desired contour offsets. Gaussian influence fields spread their residuals into nearby skin while exact contour targets control the lips, eyelids, and brows. The lower jaw has a separate spatial falloff, keeping the upper face comparatively stable. Triangle connectivity is fixed across all frames. If combined controls would invert triangles, a deterministic amplitude clamp keeps signed area above 1.8% of the corresponding reference area. This is a numerical safety constraint, not a fitted subject model or an occlusion hallucination.

## Mouth, eyes, and texture

The renderer separately deforms upper/lower lip contours, mouth corners, width, and aperture. Asymmetric controls remain asymmetric. Increasing isolated jaw opening increases aperture; pressing/closing suppresses it. Pucker narrows the mouth, and funnel produces a restrained rounding/opening approximation. There is no rectangular moving mouth patch.

A closed-mouth photograph does not contain unseen teeth, tongue, or mouth cavity. When extra aperture opens, V2 constructs an anti-aliased interior polygon with stable locally derived dark color and a restrained lower-cavity tint. This is a classical rendering heuristic, not recovered oral texture. V2 does not draw bright synthetic teeth and makes no claim of accurate tongue or teeth appearance. If the reference already exposes an interior, existing texture is retained until the aperture grows beyond its reference size.

Blink controls progressively contract the actual upper and lower eye contours, with greater motion in the upper lid. Piecewise warping compresses the reference eye texture into the closing aperture. No horizontal line is drawn over the iris. Squint uses a different upper/lower ratio and widening expands the aperture within the geometry guard. Blink channels bypass the slower portrait expression smoother; the codec's own configurable sender smoothing remains authoritative.

Every frame is resampled from the original prepared texture. Previously rendered pixels never become the next frame's texture. The inverse piecewise-affine map is rasterized using shared triangle vertices, then sampled bilinearly. The pure NumPy and optional OpenCV samplers may differ by interpolation rounding; deterministic comparisons use the same backend and platform. [OpenCV inverse geometric transformations and remap](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).

## Pose, masks, and background

The 2.5D bridge combines relative landmark depth with `Rz(roll) Ry(yaw) Rx(pitch)` and a restrained perspective projection. Neutral pose preserves the reference exactly. In the portrait projection convention, positive yaw moves the nose toward image-right, positive pitch tilts it downward, and positive roll rotates counterclockwise in the displayed image. Head/face motion falls off through surrounding anchors; image-border anchors stay fixed. This moves the overall face region while avoiding global background rotation.

Default output motion limits are yaw ±15°, pitch ±12°, and roll ±15°. These limits were exercised by the bundled two-reference geometry tests, including combined pose/expression cases. They are engineering bounds validated on test fixtures, **not a claim of natural appearance for every photograph**. Override with `--yaw-limit`, `--pitch-limit`, or `--roll-limit` in (0,30]; increased limits are exploratory, and the triangle guard may attenuate motion. Invisible side-of-head surfaces are never reconstructed. There is no full 3D visibility or ear/hair model.

`--background reference` retains the prepared background with local deformation in the transition band. `--background solid` and `--background blur` use a coarse feathered head ellipse, not semantic segmentation. Hair, ears, shoulders, and high-contrast details near the transition can expose stretching or imperfect masking. There is no claim that the sender's background or lighting is transmitted.

## Temporal stabilization and streaming

`--portrait-smoothing none|ema|one-euro` selects a causal semantic filter. EMA defaults to alpha 0.72; `--portrait-alpha` changes it. One Euro uses the existing implementation with a 4 Hz cutoff and beta 0.3. No future frame is used. A configurable `--velocity-limit` bounds expression jumps in coefficient units per second; 0 disables limiting. Pose steps are bounded at 180 degrees/second, and blink limits allow rapid closure. At a receiver intra recovery the renderer filter resets to the authoritative decoded state.

Live and stream modes process every codec packet but render through a worker with one pending semantic-state slot. Newer states replace stale pending visualization requests, and replacements are counted as `renderer_frames_skipped`. There is at most one pending request, one active render, and one latest result. The worker receives semantic state and timestamps, not camera pixels. The main thread displays the source-only panel. Slow rendering reduces display updates without building a backlog or altering decoder dependencies. Offline retarget and `.scl` rendering process all decoded states synchronously.

Recorded portrait video uses the stream's nominal FPS and source timestamps relative to the first rendered state. Irregular input intervals use causal hold on that FPS grid, respecting microsecond timestamp rounding. Frames decoded and video frames written are counted separately. Offline duration includes the final nominal frame interval. Gaps exceeding 60 seconds are rejected to avoid unexpectedly enormous duplicated-video output. Asynchronous live recording begins at its first rendered state; it may omit an initial skipped interval, which is reported separately.

## Workflows

```bash
facerelay encode input.mp4 motion.scl
facerelay portrait render motion.scl reconstructed.mp4 --reference reference.jpg
facerelay portrait render motion.scl another_person.mp4 --reference person_B.jpg
facerelay portrait retarget input.mp4 retargeted.mp4 --reference reference.jpg --save-scl outputs/motion.scl
facerelay portrait live --reference reference.jpg
facerelay portrait stream input.mp4 --reference reference.jpg --packet-loss 0.05 --jitter-ms 20 --intra-interval 30
```

The first two commands are independent processes. The second only reads `motion.scl`, the reference or its profile/cache, and the renderer configuration. `retarget` runs the existing sender, entropy coding, binary packet representation, network simulator, receiver, and DirectMotionDecoder before invoking the portrait renderer. `--save-scl` saves the sender stream before simulated loss; report files record impairment settings so received motion can be reproduced.

Audio is absent by default. `.scl` does not contain speech. V2's required path outputs silent video; optional external audio muxing must use separately supplied audio and must not be counted as semantic facial bitrate.

## Measurements and reproducibility

```bash
facerelay portrait demo --output outputs/portrait_demo
facerelay portrait demo --fixture 1 --output outputs/portrait_demo_b
facerelay portrait benchmark motion.scl --reference reference.jpg --profile --output outputs/portrait
facerelay portrait benchmark motion.scl --reference reference.jpg --packet-loss 0.05 --jitter-ms 20 --concealment velocity --seed 42 --output outputs/portrait_loss
```

The benchmark writes `benchmark.json`, `frames.csv`, and first/last frames; `--no-video` measures rendering without video writing. Measurements include preparation latency, decoding mean/p50/p95, control mapping, geometry, warp, mouth/compositing, rendering mean/p50/p95, actual video bytes, nominal output duration, decoded/rendered/written counts, semantic and packet bytes/rates, geometry clamp counts, and network recovery information. Profile output sorts measured stage means. Live/retarget reports additionally retain the existing semantic pipeline metrics including extraction, encoding, entropy, packetization, reconstruction, and loss statistics.

Semantic bitrate is computed from serialized semantic payload bytes, packet bitrate from serialized frame packets, and video bytes from the actual output file. Their purposes differ: output-video size is a local visualization encoding size, not the `.scl` transmission rate. The reference/profile cost and audio are excluded and explicitly separate. No naturalness score or perceptual lip-sync score is reported. CPU frame rate is measured on the executing machine; no M4, Colab, or Kaggle speed is inferred from another platform.

See [V2_VERIFICATION.md](../historical/earlier_versions/V2_VERIFICATION.md) for executed checks and external limitations, and [FIXTURES.md](FIXTURES.md) for reference provenance. Latency percentiles use the existing bounded accumulator. Recent recovery-event lists are capped at 4096; recovery counts still include the complete stream.

## Remaining limitations

A single still reference cannot supply hidden side-of-face skin, ears, moving hair, clothing, shoulder/body motion, tongue/teeth detail, changing illumination, or a dynamic background. Large yaw/pitch and occlusion remain difficult. Sparse deterministic deformations approximate facial articulation and lack physical tissue or muscle modeling. The mouth interior is heuristic, coarse background masks are imperfect, and extreme combined controls can be attenuated. Renderer appearance depends strongly on the reference, feature geometry, and settings. No guaranteed photorealism, human perceptual score, identity-recognition accuracy, source-pixel recovery, or universal real-time performance is claimed. Future neural renderers belong to separate optional research work; no incomplete neural adapter is shipped.
