# Your own receiver portrait — V2 correction

> Written for the SCL1 codec and the first portrait renderer, which FaceRelay-CPU 0.4.0 still contains. Test counts and version numbers below are those of that earlier version. For the 0.4.0 codec see `CODEC_SPECIFICATION.md` and `ARCHITECTURE.md`.

Author: Soumya Mazumdar · [GitHub](https://github.com/mazumdarsoumya) · [LinkedIn](https://www.linkedin.com/in/soumyamazumdar)

Software 0.2.1 corrects the live-reference workflow in the supplied V2 repository. The screen recording showed the explicitly selected fictional fixture being animated. A fixture is a test input, not the sender's appearance. The normal live flow now uses a photo explicitly supplied by this user or a snapshot explicitly selected from the current webcam session. It never falls back to a bundled face.

## One-command webcam demonstration with your own face

```bash
source .venv/bin/activate
facerelay portrait live --camera 0 --width 256 --height 256
```

The camera preview opens first. Face the camera with open eyes, relaxed closed lips, an unobstructed face, and reasonably even light. Press **Space** to select your reference frame. The system validates and preprocesses that frame, then starts the existing semantic sender/network/receiver pipeline and animates your captured appearance. If the face or geometry is unusable, the preview explains the problem and lets you retry with Space. Q/Esc cancels or exits.

The reference is initialized once in memory. Ongoing webcam frames are only perception inputs and the clearly labeled local sender panel. They are not fed into `ReferenceRenderer.render`. The receiver worker receives decoded semantic states. Captured yaw/pitch/roll form a fixed pose origin for this session, so the same initial head pose does not apply its rotation twice. This is a single preprocessing observation, not optimization or training.

The explicit equivalent is:

```bash
facerelay portrait live --camera 0 --capture-reference --width 256 --height 256
```

A GUI is required for interactive capture. Headless execution must use an explicitly supplied image or prepared profile. No camera photograph, profile, video, or semantic recording is saved unless requested through the relevant output flag.

## Use the actual photo you provide

```bash
facerelay portrait prepare "$HOME/Downloads/my_photo.jpg"
facerelay portrait live --camera 0 --reference "$HOME/Downloads/my_photo.jpg" --width 256 --height 256
facerelay portrait render motion.scl my_portrait.mp4 --reference "$HOME/Downloads/my_photo.jpg"
```

Replace `my_photo.jpg` with your real filename. Dragging the photo from Finder after `--reference ` inserts its actual path. Supply one clear portrait of the intended sender. A missing/unreadable image, unusable face, or mismatched cached appearance is rejected with an actionable error. There is no random-image selection or fallback photograph.

The renderer preserves the supplied texture and deforms its facial geometry. It does not perform identity recognition, compare faces against databases, create an identity embedding, or verify ownership of the selected photograph. The operator explicitly associates this image with the current sender. Naturalness and recognizability remain dependent on the reference, geometry quality, and moderate motion; the program does not promise biometric equivalence or exact original pixels.

## Save your appearance only when you request it

```bash
facerelay portrait live --camera 0 --width 256 --height 256 \
  --save-reference outputs/my_reference.png --save-scl outputs/my_motion.scl
facerelay portrait render outputs/my_motion.scl outputs/my_portrait.mp4 \
  --reference-profile outputs/my_reference.npz --width 256 --height 256
```

`--save-reference` writes the selected PNG/JPEG and a companion NPZ with the prepared texture, geometry, and captured pose origin. This makes later `.scl` replay independent of the webcam. Use the companion profile for faithful replay of the captured pose origin. These files are private appearance data and are not added to the repository automatically.

The local demo hands the prepared appearance to its local receiver once. It does not implement a new physical network or authenticated reference-transfer service. The `.scl` format and normal facial-motion packets remain unchanged. `reference_initialization_bytes` records the actual encoded reference-image byte count when known, separately from semantic-motion kbps; it is not a total network-session byte count. Legacy profiles with no original image-size record report an unknown value rather than inventing a size. Audio remains separate.

## Session isolation and caching

Each command creates a new reference profile, renderer, temporal filter, and receiver worker for the selected input. No process-global identity or rendered-frame cache is shared between users. Webcam capture does not use a persistent cache. File preparation also defaults to memory-only processing.

Persistent reuse is explicit:

```bash
facerelay portrait prepare "$HOME/Downloads/my_photo.jpg" --cache-dir outputs/my_private_reference_cache
facerelay portrait live --reference "$HOME/Downloads/my_photo.jpg" --cache-dir outputs/my_private_reference_cache
```

Use that directory only for the authorized user's images. A cache hit must match the selected image's SHA-256, its prepared RGB pixels, dimensions, renderer/preprocessing versions, and cache key. A different texture is rejected even when someone has copied the expected key and image hash into its metadata. `--refresh-cache` replaces stale preparation from the currently selected image. No cached appearance is chosen merely because it is the last one available.

A supplied `--reference-profile` is an explicit appearance selection just like an image. The standalone application has no account server or authentication subsystem. An application embedding this package must associate supplied files and private cache directories with its own authorized session; this repository does not claim to implement that external authorization layer.

## Test fixtures are separate

`portrait live --fixture 0` now fails before opening the camera, with instructions to use your own image or webcam capture. `portrait stream` and `portrait retarget` likewise reject fixture selection for actual video input. Explicit synthetic demos and lower-level regression tests retain their fictional input assets, preserving reproducibility. They never serve as automatic fallbacks when user preparation fails. The Colab/Kaggle personal workflow disables optional fixture demos by default. Kaggle requires one unambiguous supplied portrait and no longer selects the first image from multiple candidates.

## CPU, training, and limits

The code uses the existing pretrained CPU Face Landmarker for facial analysis and NumPy/Pillow/OpenCV for deterministic rendering. No custom model training, fine-tuning, identity training, or renderer training occurs. CUDA, MPS, a dedicated GPU, and neural portrait generation are not required. See the [official Face Landmarker Tasks guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python) for the perception interface.

One image cannot provide unseen surfaces, changing hair, clothing, background, lighting, or true oral interior. These remain the V2 limitations. The correction fixes appearance selection and isolation; it does not claim source-pixel reconstruction or guaranteed photorealism.

## Verification of this correction

The original uploaded V2 archive was checked against the previously delivered archive and matched exactly. Before identity-isolation changes, the existing 167-test suite passed with 163 passed and 4 unavailable-perception integration skips. The added capture/isolation tests exercise command defaults, rejection of fixtures for user streams, selected-frame capture, in-memory appearance, explicit saving, reference-pose origin, no missing-image substitution, session separation, and wrong-texture cache rejection. The shared image-preprocessing contract is exercised using explicit test doubles, not described as actual MediaPipe inference.

The corrected suite was executed: **184 tests total, 180 passed, 0 failed, 4 skipped**. All **17 new capture/isolation tests passed**. The skipped tests require unavailable real MediaPipe/model integration. Python source and notebook syntax, package installation, and archive checks are part of the release checks.

A 40-frame synthetic regression was serialized to `.scl`, reopened, and rendered by version 0.2.1. Token reconstruction was exact. FFprobe confirmed a valid 192×192, 40-frame, 1.333333-second MP4 (24958 bytes). This explicit test used non-personal fixtures; it is not a claim of testing the user’s camera. The editable installation and `pip check` succeeded.

The real camera preview and MediaPipe inference still require the dependencies, model, and local camera/display that are unavailable in the build environment. Tests using controlled camera/perception interfaces verify application logic, not physical webcam access. The attached recording was inspected but no frame from it, personal image, or reference profile is redistributed in this archive.
