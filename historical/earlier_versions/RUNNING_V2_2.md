# Running SemantiCodec-Lite

## Apple Silicon Mac — Fastest Start

```bash
unzip SemantiCodec-Lite-Soumya-MazumdarV2.2.zip
cd SemantiCodec-Lite
bash scripts/setup_mac.sh
source .venv/bin/activate
semanticodec doctor
semanticodec demo
semanticodec live
```

Author: **Soumya Mazumdar**  
LinkedIn: [https://www.linkedin.com/in/soumyamazumdar](https://www.linkedin.com/in/soumyamazumdar)  
GitHub: [https://github.com/mazumdarsoumya](https://github.com/mazumdarsoumya)

The setup script selects an installed native Python 3.11, then 3.12. If neither exists, install the universal2 macOS package from [python.org](https://www.python.org/downloads/macos/), open a new Terminal, and rerun the script. Homebrew and CUDA are not required. Do not use a Rosetta x86-64 interpreter on the M4. The script creates .venv, installs extras, tries the model download, runs doctor and a short synthetic test, and prints the next commands.

Use Q or Escape to close the live window. If macOS requests Camera permission, allow the terminal application that runs the command. If access was denied, enable it in System Settings → Privacy & Security → Camera, then reopen Terminal.

## V2.2: show your own face

Install this corrected archive in a new folder so your existing environment and personal files remain untouched:

```bash
unzip SemantiCodec-Lite-Soumya-MazumdarV2.2.zip -d SemantiCodec-Lite-V2.2-Update
cd SemantiCodec-Lite-V2.2-Update/SemantiCodec-Lite
bash scripts/setup_mac.sh
source .venv/bin/activate
semanticodec --version
semanticodec portrait live --camera 0 --width 256 --height 256
```

The version must be **0.2.2**. In the reference preview, look straight at the camera with eyes open and lips relaxed. Press **Space** to use that frame as your own receiver portrait. Q/Esc cancels or exits. No image is saved by default. No other person's picture is used, and no training takes place.

To select your own existing photograph, use its actual filename:

```bash
semanticodec portrait live --camera 0 --reference "$HOME/Downloads/my_photo.jpg" --width 256 --height 256
```

Replace `my_photo.jpg` with your file's name, or drag the image from Finder after `--reference `. Do not literally use `reference.jpg` unless you created that file. A missing image is rejected without a substitute. `--fixture` is blocked in live mode.

To save your captured appearance and semantic motion explicitly:

```bash
semanticodec portrait live --camera 0 --width 256 --height 256 \
  --save-reference outputs/my_reference.png --save-scl outputs/my_motion.scl
semanticodec portrait render outputs/my_motion.scl outputs/my_portrait.mp4 \
  --reference-profile outputs/my_reference.npz --width 256 --height 256
```

The PNG and companion NPZ contain your private reference appearance. The NPZ preserves the captured neutral pose origin for replay. The `.scl` still contains facial-motion packets only. This local demo hands the reference to its receiver once in memory; it is not a new Internet transport. Reference initialization bytes are reported separately from semantic-motion bitrate. Default caches are disabled; only choose an explicit private `--cache-dir` when you authorize persistent reuse for the same person.

## V2 CPU portrait workflow

The old `demo`, `live`, `encode`, `decode`, and research commands retain their meanings. The additional portrait commands animate reference appearance from decoded facial motion. They require no training, fine-tuning, identity optimization, CUDA, MPS, or GPU. MediaPipe remains the existing pretrained CPU perception component.

### Run the supplied fictional portrait demo

```bash
semanticodec portrait demo
semanticodec inspect outputs/portrait_demo/motion.scl --limit 2
semanticodec portrait render outputs/portrait_demo/motion.scl outputs/replayed_portrait.mp4 \
  --reference-profile outputs/portrait_demo/reference.npz
```

This runs without MediaPipe: the two bundled fictional reference images have explicitly manual fixture geometry. Their provenance is documented in `docs/FIXTURES.md`. These are renderer regression inputs, not successful automatic face detections. `portrait_demo/portrait.mp4` comes from the complete sender/network/receiver path. `portrait_demo/from_scl.mp4` comes from reopening the recorded stream. Both are actual CPU-generated animations.

If video writing is unavailable, retain `.scl`, profile, PNG, CSV, and JSON output:

```bash
semanticodec portrait demo --no-video --frames 90 --output outputs/portrait_images
```

### Prepare your own reference photograph

Put `reference.jpg` in the repository working directory. Use one clear frontal or near-frontal face, open eyes, unobstructed brows, and relaxed lips. The reference should contain the entire forehead, cheeks, and chin. Run:

```bash
semanticodec model
semanticodec portrait prepare reference.jpg
semanticodec portrait prepare reference.jpg --output outputs/reference.npz
```

The first command downloads or validates the existing small MediaPipe task bundle. Preparation performs inference and deterministic preprocessing only. It prints actual preparation time, cache status, face bounds, and pose. No persistent cache is used unless you supply --cache-dir. A prepared profile is local appearance data, so treat it with the same care as the original reference photo.

For a locally supplied model and explicit cache:

```bash
semanticodec portrait prepare reference.jpg --model face_landmarker.task --cache-dir outputs/portrait_cache
semanticodec portrait prepare reference.jpg --model face_landmarker.task --refresh-cache
```

### Two-stage source-independent reconstruction

```bash
semanticodec encode input.mp4 motion.scl
semanticodec inspect motion.scl --limit 2
semanticodec portrait render motion.scl reconstructed.mp4 --reference reference.jpg
```

`portrait render` does not open `input.mp4`. To demonstrate this with a reversible rename:

```bash
mv input.mp4 input_saved.mp4
semanticodec portrait render motion.scl reconstructed_without_source.mp4 --reference reference.jpg
mv input_saved.mp4 input.mp4
```

Rendering uses nominal stream FPS and timestamp-aware causal hold; it does not synthesize original audio. The default output is 384×384. Larger CPU output and a prepared profile can be requested explicitly:

```bash
semanticodec portrait prepare reference.jpg --width 512 --height 512 --output outputs/reference_512.npz
semanticodec portrait render motion.scl reconstructed_512.mp4 \
  --reference-profile outputs/reference_512.npz --width 512 --height 512
```

### Animate a different appearance with the same motion

```bash
semanticodec portrait render motion.scl person_A.mp4 --reference reference.jpg
semanticodec portrait render motion.scl person_B.mp4 --reference person_B.jpg
```

An immediately runnable two-reference test, using the supplied fictional fixtures:

```bash
semanticodec portrait render outputs/portrait_demo/motion.scl outputs/fixture_A.mp4 --fixture 0
semanticodec portrait render outputs/portrait_demo/motion.scl outputs/fixture_B.mp4 --fixture 1
```

### Retarget video through the codec

```bash
semanticodec portrait retarget input.mp4 retargeted.mp4 \
  --reference reference.jpg --save-scl outputs/retarget_motion.scl
semanticodec portrait retarget input.mp4 retargeted_limited.mp4 \
  --reference reference.jpg --max-frames 300 --quant-bits 6 --intra-interval 15 \
  --portrait-smoothing ema --expression-gain 0.75 --yaw-limit 12 --pitch-limit 10
```

Both commands genuinely serialize semantic packets and run the receiver before rendering. They never forward source textures into the portrait renderer. Saved `.scl` is the sender's pre-loss stream. Silent video is the required V2 path. To add separately supplied local audio with optional FFmpeg after retargeting:

```bash
ffmpeg -i retargeted.mp4 -i input.mp4 -map 0:v:0 -map 1:a:0? \
  -c:v copy -c:a aac -shortest retargeted_with_audio.mp4
```

This copies/conventionally encodes separate audio; it does not recover speech from `.scl`. Its bytes are outside semantic bitrate measurements.

### Live portrait and packet-loss simulation

```bash
semanticodec portrait live --reference reference.jpg
semanticodec portrait live --reference reference.jpg --camera 1 --width 256 --height 256
semanticodec portrait stream input.mp4 --reference reference.jpg \
  --packet-loss 0.05 --jitter-ms 20 --intra-interval 30 --seed 42
```

Q or Esc exits. Grant Terminal camera permission on macOS. The source panel is labeled **LOCAL SENDER ONLY**. Other panels show sender controls, the existing receiver schematic avatar, the new reference portrait, and measured statistics. The live portrait worker retains only the latest pending semantic state. Dropped renderer requests are reported separately from dropped network packets. Camera video is not recorded by default.

Headless operation and explicit output recording:

```bash
semanticodec portrait stream input.mp4 --reference reference.jpg --headless \
  --packet-loss 0.05 --jitter-ms 20 --playout-ms 80 --seed 42 \
  --output outputs/portrait_stream.mp4 --save-scl outputs/stream_motion.scl \
  --report results/portrait_stream
```

A deterministic impaired reconstruction from the same recorded packets, without the source video:

```bash
semanticodec portrait render motion.scl reconstructed_loss.mp4 --reference reference.jpg \
  --packet-loss 0.05 --jitter-ms 20 --reorder-probability 0.01 \
  --playout-ms 100 --concealment velocity --seed 42
```

The intra interval is encoded by the original sender. To compare intervals, encode new streams with the desired `--intra-interval`; a portrait renderer cannot invent missing intra refresh packets.

### Benchmark CPU rendering

```bash
semanticodec portrait benchmark motion.scl --reference reference.jpg \
  --profile --output results/portrait
semanticodec portrait benchmark motion.scl --reference reference.jpg \
  --no-video --width 256 --height 256 --warp-backend numpy --output results/portrait_256
semanticodec portrait benchmark outputs/portrait_demo/motion.scl --fixture 0 \
  --packet-loss 0.05 --jitter-ms 20 --concealment decay --profile --output results/portrait_loss
```

Read `benchmark.json` and `frames.csv` in those output directories. They report actual stage times, byte counts, FPS, video duration, geometry limiting, and recovery. `portrait_render_fps` is the reciprocal of measured renderer time; `effective_portrait_fps` additionally reflects processing/video IO. Both are measurements of the executing CPU. No guaranteed M4 frame rate is asserted.

### Tests and hosted notebooks

```bash
python -m pytest -q
python -m unittest discover -s tests -p 'test_portrait*.py' -v
bash scripts/run_tests.sh
```

For optional actual MediaPipe integration, provide explicit consented assets:

```bash
SEMANTICODEC_FACE_IMAGE=reference.jpg SEMANTICODEC_SOURCE_VIDEO=input.mp4 python -m pytest -q
```

Colab: upload `notebooks/SemantiCodec_Lite_Colab.ipynb`, select a CPU runtime using Python 3.11/3.12, and run the repository-upload cell with `SemantiCodec-Lite-Soumya-MazumdarV2.2.zip`. Run installation/doctor/model cells, then the V2 sections to upload a reference, prepare it, encode a source video, render `.scl`, display results, retarget, simulate loss, benchmark, and download. The V2 fixture-demo cell can run before uploading personal media.

Kaggle: attach this ZIP, one consented reference image, and a source video as datasets. Import `notebooks/SemantiCodec_Lite_Kaggle.ipynb`. Keep CPU selected. For offline use attach the official task asset and matching Linux dependency wheels. The notebook reads `/kaggle/input`, writes only `/kaggle/working`, and includes V2 fixture and real-reference sections. It can render prepared profiles without MediaPipe inference; new photographs still require the perception dependency and model.

### Portrait troubleshooting

| Diagnostic or symptom | Exact action |
| --- | --- |
| MediaPipe/model missing | Run `python -m pip install -e '.[perception]' -c constraints.txt`, then `semanticodec model` |
| No usable reference face | Use one frontal face with open eyes, even lighting, visible chin, and no obstruction; rerun `semanticodec portrait prepare reference.jpg` |
| Face too small or cut off | Make a closer crop that still includes the full face outline, save it as `reference.jpg`, then rerun preparation |
| Profile size mismatch | Use the profile's preparation dimensions, or rerun `portrait prepare` with the target `--width` and `--height` |
| Corrupt/stale cache | Run `semanticodec portrait prepare reference.jpg --refresh-cache` |
| No video writer | Install the perception extra, or use `semanticodec portrait demo --no-video` for image/semantic outputs |
| High CPU latency | Start with `--width 256 --height 256`; measure with `portrait benchmark --profile` |
| Exaggerated motion | Use `--expression-gain 0.65 --yaw-limit 10 --pitch-limit 8 --roll-limit 10` |
| Eye/mouth reference mismatch | Supply a sharper, less expressive portrait; the single-image geometry is a limiting input |
| No camera/display in notebook | Use file rendering or `portrait stream ... --headless`; test the interactive camera locally |
| Browser cannot play MP4V | Convert the generated video with `ffmpeg -i reconstructed.mp4 -c:v libx264 -pix_fmt yuv420p -an reconstructed_browser.mp4` |

## 1. Verify installation

```bash
source .venv/bin/activate
python --version
semanticodec --version
semanticodec --help
semanticodec doctor
python -m pip check
```

Doctor reports software versions, CPU backend, optional hardware capability checks, model presence, and executed codec/entropy/loss-recovery self-tests. It does not open a camera by default. A missing model does not prevent the synthetic codec from running.

To explicitly test camera availability:

```bash
semanticodec doctor --camera
```

## 2. Run the complete synthetic demonstration

```bash
semanticodec demo
semanticodec inspect outputs/demo.scl --limit 2
semanticodec decode outputs/demo.scl outputs/demo_decoded.mp4
semanticodec decode outputs/demo.scl outputs/demo_controls.csv
```

The default demonstration has 180 synthetic frames at 30 FPS. It generates jaw/mouth motion, asymmetric blinks, brows, yaw, pitch, and roll. `outputs/demo.mp4` is the local source/semantic/receiver statistics dashboard. `demo_decoded.mp4` is the receiver-only schematic avatar reconstructed solely from the .scl file. `outputs/verification.json` records a second read-from-disk comparison against regenerated deterministic sender bytes and tokens. `benchmark.json` and `frames.csv` contain actual byte counts, timings, and reconstruction errors.

Run the Mac wrapper for the same experience:

```bash
bash scripts/run_demo_mac.sh
```

If neither OpenCV nor FFmpeg is installed, the demo automatically produces PNG/CSV/JSON/.scl outputs without MP4. To explicitly skip visualization video:

```bash
semanticodec demo --no-video --output outputs/no_video
```

## 3. Install or provide the face model

```bash
semanticodec model
```

This is the only package command that downloads a model. After installation and asset setup, disconnecting the Internet does not prevent codec execution. MediaPipe inference commands never auto-download.

For a model placed in the current directory:

```bash
semanticodec model --model face_landmarker.task
semanticodec live --model face_landmarker.task
```

For an already supplied model at another path, use `--model` with that file. The model must be the official Face Landmarker version-1 task bundle. The model cache is `~/Library/Caches/semanticodec-lite/` on macOS and `~/.cache/semanticodec-lite/` on Linux by default. Do not put the downloaded model inside the package source.

## 4. Use the webcam

```bash
semanticodec live
semanticodec live --camera 1
semanticodec live --quant-bits 5 --pose-bits 7 --intra-interval 15
semanticodec live --packet-loss 0.05 --jitter-ms 20 --reorder-probability 0.01 --seed 42
```

The receiver panel contains only reconstructed semantic motion. The SOURCE panel is a local sender debug preview. The UI shows processing FPS, perception/encode/entropy/packetization/decode/render times, modeled latency, facial payload and packet rates, packet size/type, quantization, refresh interval, and impairment counters. The transport is a real byte-processing in-process simulation, not a physical network connection.

Default live mode does not save video, facial state logs, bitstreams, or screenshots. To explicitly record packets or diagnostics:

```bash
semanticodec live --record outputs/live.scl
semanticodec live --max-frames 300 --output results/live_trial
```

The diagnostic output can contain source-panel images. Keep it private when working with personal faces.

## 5. Encode a video

Place a consented test video named `input.mp4` in the repository root, then run:

```bash
semanticodec encode input.mp4 outputs/input.scl
semanticodec encode input.mp4 outputs/input_5bit.scl --quant-bits 5 --pose-bits 7 --intra-interval 30
semanticodec encode input.mp4 outputs/short.scl --max-frames 300 --no-render
```

For a MOV or MKV file, replace only the input filename:

```bash
semanticodec encode input.mov outputs/input_mov.scl
semanticodec encode input.mkv outputs/input_mkv.scl
```

Container decoding depends on OpenCV's installed backend. File timestamps are a constant-rate timeline from the source's nominal FPS. For VFR recordings, use a constant-frame-rate export from the recording application before temporal benchmarking. Optional FFmpeg normalization:

```bash
ffmpeg -i input.mov -vf fps=30 -an -c:v libx264 -crf 18 inputs_cfr.mp4
semanticodec encode inputs_cfr.mp4 outputs/cfr.scl
```

This conversion is input preparation, not semantic codec output. FFmpeg is not needed for synthetic codec operation.

## 6. Decode and inspect without the source video

```bash
semanticodec decode outputs/input.scl outputs/decoded.mp4
semanticodec decode outputs/input.scl outputs/decoded_semantics.mp4 --renderer semantic
semanticodec decode outputs/input.scl outputs/decoded.csv
semanticodec inspect outputs/input.scl --limit 3
semanticodec inspect outputs/input.scl --limit 10 --output outputs/token_inspection.json
```

The decoder needs only `.scl` and a local renderer. It does not load MediaPipe or the source video. `.csv` decoding requires neither OpenCV nor FFmpeg. Unknown versions, CRC failure, damaged dependencies, missing END, and truncated files produce errors rather than silently reporting valid output.

## 7. Run an incremental video stream simulation

```bash
semanticodec stream input.mp4 --packet-loss 0.05 --jitter-ms 20 --intra-interval 30
semanticodec stream input.mp4 --packet-loss 0.05 --reorder-probability 0.10 --playout-ms 150 --seed 42
semanticodec stream input.mp4 --headless --max-frames 300 --output results/stream_headless
```

Processing starts before the entire video has been read; no complete intermediate .scl is required. To explicitly save sender packets during the stream:

```bash
semanticodec stream input.mp4 --record outputs/stream.scl --packet-loss 0.05
```

A recorded stream contains the clean sender packets. Loss is applied to the receiver experiment and appears in its CSV/JSON and visualization. `.scl` decoding is consequently deterministic and independent of the chosen network seed.

## 8. Loss, jitter, bursts, corruption, and concealment

```bash
semanticodec demo --packet-loss 0.05 --intra-interval 10 --concealment hold --output outputs/loss_hold
semanticodec demo --packet-loss 0.10 --burst-loss 3 --intra-interval 15 --concealment decay --output outputs/loss_decay
semanticodec demo --packet-loss 0.05 --jitter-ms 20 --reorder-probability 0.10 --playout-ms 150 --concealment velocity --output outputs/loss_velocity
semanticodec demo --corruption 0.02 --seed 42 --output outputs/corruption
```

Probabilities use fractions: 0.05 means 5%. `--burst-loss 3` creates three consecutive drops for each loss trigger; it does not promise exactly the configured fraction. `--playout-ms` is the receiver deadline budget. Larger values repair more reordering but add modeled latency. Packets arriving after that deadline are counted as late losses. Run `--intra-interval 0` only as a deliberate no-refresh ablation; recovery may never occur after loss.

## 9. Channel subsets, thresholds, and smoothing

```bash
semanticodec encode input.mp4 outputs/mouth.scl --channel-set MOUTH_ONLY
semanticodec encode input.mp4 outputs/eyes.scl --channel-set MOUTH_EYES
semanticodec encode input.mp4 outputs/full.scl --channel-set FULL
semanticodec encode input.mp4 outputs/custom.scl --channel-set CUSTOM --channels jawOpen mouthPucker eyeBlinkLeft eyeBlinkRight yaw pitch roll
semanticodec encode input.mp4 outputs/threshold.scl --change-threshold 2 --channel-threshold eyeBlinkLeft=1 --channel-threshold eyeBlinkRight=1
semanticodec encode input.mp4 outputs/unsmoothed.scl --smoothing none
semanticodec encode input.mp4 outputs/ema.scl --smoothing ema --ema-alpha 0.65
semanticodec encode input.mp4 outputs/euro.scl --smoothing one-euro --one-euro-min-cutoff 1.0 --one-euro-beta 0.03
```

Thresholds are quantized integer steps, not float coefficients. Larger thresholds can reduce jitter and rate while losing motion detail. Smoothing is causal. The receiver's optional display smoother is separate:

```bash
semanticodec decode outputs/input.scl outputs/receiver_ema.mp4 --smoothing ema
```

## 10. Benchmark and profile

```bash
semanticodec benchmark input.mp4 --quant-bits 6 --intra-interval 30 --profile --output results/benchmark
semanticodec benchmark synthetic --frames 300 --smoothing none --no-render --profile --output results/core_benchmark
semanticodec compare input.mp4 --output results/baselines --plots
```

Open `benchmark.json` and `frames.csv` for a single run. The comparator writes `experiments.csv`, `experiments.json`, a manifest, a semantic cache, and one real .scl/report directory for each baseline. The baseline .scl file sizes and entropy decisions are measured, not theoretical budgets. Do not add face-only bitrate to an unstated audio channel; audio is excluded explicitly. Profiling reports mean stage times sorted from largest to smallest.

## 11. Quantization/loss/refresh experiment

```bash
semanticodec experiment input.mp4 \
  --quant-bits 4 5 6 7 8 \
  --packet-loss 0 0.01 0.02 0.05 0.10 0.20 \
  --intra-interval 10 15 30 60 120 \
  --no-render --seed 42 --output results/main_grid --plots
```

This evaluates 150 configurations after one perception pass. A smaller first experiment:

```bash
semanticodec experiment input.mp4 --max-frames 120 --quant-bits 4 8 --packet-loss 0 0.05 --intra-interval 15 30 --no-render --output results/quick_grid --plots
```

## 12. Ablations

```bash
semanticodec experiment input.mp4 --coding full delta --entropy none huffman --no-render --output results/coding_ablation
semanticodec experiment input.mp4 --intra-interval 0 10 30 120 --packet-loss 0.05 --no-render --output results/refresh_ablation
semanticodec experiment input.mp4 --smoothing none ema one-euro --change-threshold 0 1 2 4 --no-render --output results/filter_ablation
semanticodec experiment input.mp4 --channel-set FULL MOUTH_ONLY MOUTH_EYES EXPRESSION EXPRESSION_POSE --no-render --output results/channel_ablation
semanticodec experiment input.mp4 --packet-loss 0.05 0.10 --concealment hold decay velocity --no-render --output results/concealment_ablation
semanticodec plots results/quick_grid/experiments.csv --output results/quick_grid/plots
```

Plots use actual experiment CSV rows and label synthetic data. Missing recovery events remain missing and are not drawn as zero-time recovery. Each point can include different settings: inspect the CSV or run controlled single-axis sweeps before using plots for a paper.

## 13. Google Colab

1. In Colab, choose File → Upload notebook and select `notebooks/SemantiCodec_Lite_Colab.ipynb` from this ZIP.
2. Run the project upload cell and select `SemantiCodec-Lite-Soumya-MazumdarV2.2.zip`.
3. Run cells in order. They install into an isolated `/content/scl-venv`, download the model explicitly, run doctor and the synthetic demo, and display its PNG preview.
4. Run the video upload cell and select one consented MP4/MOV/MKV/AVI file.
5. Run encode, inspect, decode, loss experiment, benchmark, and plot cells.
6. Run the final cell to download the result ZIP.

No GPU is needed; choosing a GPU runtime does not change the CPU codec. No source repository URL is assumed to have been published. Colab requires its own account to open a notebook; the codec itself requires no API key or authentication. To reproduce directly in a notebook shell after extraction:

```bash
/content/scl-venv/bin/semanticodec demo --output /content/scl-results/demo
/content/scl-venv/bin/semanticodec benchmark synthetic --frames 120 --output /content/scl-results/benchmark --no-render
```

## 14. Kaggle

1. Upload this repository ZIP as a private Kaggle Dataset and attach it to the notebook.
2. Import `notebooks/SemantiCodec_Lite_Kaggle.ipynb`.
3. For online installation, enable Internet in Notebook settings and run cells in order.
4. For offline use, attach the official `face_landmarker.task` as another Dataset and attach a wheelhouse made for the notebook's Linux architecture and Python minor version. The notebook searches `/kaggle/input` for both.
5. Attach a consented input video Dataset. The notebook discovers the first supported video and prints its basename so you can verify the selection.
6. Run the remaining cells and download `/kaggle/working/SemantiCodec-Lite-results.zip` from the output panel.

Prepare an offline wheelhouse on an Internet-enabled matching Linux/Python environment, from the extracted repository:

```bash
python -m pip download -d wheelhouse '.[perception,plots,dev]' -c constraints.txt
python -m pip download -d wheelhouse 'setuptools>=68' wheel
```

Upload `wheelhouse/` as a Dataset. Wheels downloaded on an M4 Mac are not interchangeable with Kaggle Linux wheels. The notebook never writes under `/kaggle/input` and does not require camera access. If the optional dependencies cannot be installed offline, it retains the core codec when existing NumPy/Pillow permit it and gives a precise setup message; real-video cells require the model and perception extra.

## 15. Tests

```bash
python -m pip install -e '.[dev]'
pytest -q
bash scripts/run_tests.sh
```

The same suite can run with the standard library when pytest cannot be installed:

```bash
python -m unittest discover -s tests -v
```

No test opens a webcam. Face perception integration is opt-in through locally installed assets. For a consented real-face image named `face.jpg` in the current directory:

```bash
semanticodec model
SEMANTICODEC_FACE_IMAGE=face.jpg python -m pytest tests/test_cli.py -q
```

`semanticodec doctor` and `demo` are small extra checks, not substitutes for the full test suite. See docs/VERIFICATION.md for the actual execution record of this delivered ZIP.

## 16. Clean reinstall on Mac

From the repository root, preserve the previous environment rather than deleting project data:

```bash
mv .venv .venv_previous
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[perception,plots,dev]' -c constraints.txt
semanticodec doctor
semanticodec demo
```

If `.venv_previous` already exists, rename it before running the first command. Model cache and experiment outputs are outside .venv and remain available.

## 17. Troubleshooting

| Symptom | Exact next action |
| --- | --- |
| `semanticodec: command not found` | `source .venv/bin/activate`, then `python -m pip install -e .` |
| Unsupported Python | Use `python3.11 -m venv .venv` in a fresh environment; Python 3.12 also works |
| MediaPipe unavailable/version mismatch | `python -m pip install -e '.[perception]' -c constraints.txt` |
| Missing model | `semanticodec model` or append `--model face_landmarker.task` |
| Offline model setup | Supply the official .task bundle locally; no codec command needs Internet afterward |
| Camera cannot open | Enable Camera permission, close other camera apps, then try `semanticodec live --camera 1` |
| No display on Colab/Kaggle/Linux server | Use `semanticodec stream input.mp4 --headless` |
| Multiple OpenCV distributions | In the project venv only, run `python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless`, then reinstall the perception extra |
| Linux `libGL.so.1` import error | Use a desktop-capable Python image or install the OS OpenCV runtime libraries; on headless notebooks follow their isolated setup cells |
| Damaged .scl or unsupported version | Re-encode from the input; strict files are not repaired or guessed |
| Receiver freezes during loss | Check `intra_interval`, late count and playout budget; dependent deltas intentionally wait for refresh |
| No recovery value in JSON | No recovery event occurred, or the run ended unsynchronized; null is not zero |
| MP4 will not play in a browser | Open it in a local video player or convert only the visualization with FFmpeg to an available browser-compatible codec; PNG previews remain available |
| Lower-than-expected FPS | Run benchmark with `--profile`; compare `--no-render`, source resolution, and tracking conditions using actual timings |
| FFmpeg absent | Core codec still works; the perception extra supplies OpenCV video writing |

Source facial data are sensitive even when represented as semantic tokens. Do not publish input videos, diagnostic source-panel images, or semantic caches by accident. Generated outputs are ignored by the repository's .gitignore.


## V2.2 comparison and publication evaluation

Use the CPU setup above. For your own live portrait, no photograph filename is necessary when capturing yourself:

```bash
semanticodec portrait live --capture-reference --camera 0 --width 256 --height 320
```

Press Space after facing the camera with open eyes and relaxed lips. The capture is one local initialization still. If your reference lacks enough surrounding image for the requested portrait aspect ratio, use `--framing contain` or select a portrait with more margin. Never use a fictional fixture for a real-user live session.

Encode once and compare both renderers using the same reference profile:

```bash
semanticodec encode input.mp4 outputs/motion.scl
semanticodec portrait prepare my_photo.jpg --width 384 --height 384 --output outputs/my_reference.npz
semanticodec portrait compare outputs/motion.scl --reference-profile outputs/my_reference.npz \
  --width 384 --height 384 --plots --output results/v2_2_comparison
```

The last command works after the source video is moved or removed. To evaluate against the source as a separate research step:

```bash
semanticodec compare-video --source input.mp4 \
  --candidate results/v2_2_comparison/videos/V2.1.mp4 --name "V2.1" \
  --candidate results/v2_2_comparison/videos/V2.2.mp4 --name "V2.2" \
  --fps 30 --width 384 --height 384 --comparison-video --output results/face_evaluation
semanticodec portrait evaluate --source input.mp4 \
  --reconstructed results/v2_2_comparison/videos/V2.2.mp4 \
  --fps 30 --width 384 --height 384 --output results/v22_evaluation
```

Set `--fps` to the common evaluation rate you intend to report. All candidates use the same rate/range; duration mismatches are rejected. Real face metrics require `.[perception]` and the MediaPipe asset. `--pixel-only` explicitly runs only secondary full-frame metrics and does not replace missing face measurements with synthetic values.

Run actual loss and ablation experiments:

```bash
semanticodec portrait compare outputs/motion.scl --reference-profile outputs/my_reference.npz \
  --loss 0 0.01 0.02 0.05 0.10 0.20 --jitter-ms 20 --reorder-probability 0.01 \
  --seed 42 --plots --output results/v22_loss
semanticodec portrait compare outputs/motion.scl --reference-profile outputs/my_reference.npz \
  --loss 0.05 --burst-loss 3 --jitter-ms 20 --output results/v22_burst
semanticodec portrait compare outputs/motion.scl --reference-profile outputs/my_reference.npz \
  --ablations --plots --output results/v22_ablations
semanticodec video-baselines input.mp4 --bitrates 32 64 128 --fps 30 \
  --width 384 --height 384 --output results/conventional
```

A complete, explicitly fictional regression comparison without a camera or MediaPipe is:

```bash
semanticodec portrait compare synthetic --fixture 0 --frames 180 --width 256 --height 256 \
  --ablations --plots --output results/synthetic_v22
python -m unittest discover -s tests -v
```

These are engineering tests, not measurements of human perceptual quality. Conventional baselines and the external video evaluator require optional FFmpeg/ffprobe. The runtime portrait writer still uses OpenCV or FFmpeg as before; new evaluation functions do not make FFmpeg mandatory for core SCL operation.

Prepare unfilled human-study materials:

```bash
semanticodec blind-study --a results/v2_2_comparison/videos/V2.1.mp4 \
  --b results/v2_2_comparison/videos/V2.2.mp4 --seed 42 --trials 12 \
  --output results/blind_study
```

Keep `private_allocation.csv` away from raters. No scores exist until people actually participate. See `docs/V2_2_EVALUATION.md` for fairness rules, method manifests, and limitations.

## Paired CPU profiling and a fixed comparison prefix

```bash
semanticodec portrait compare outputs/motion.scl \
  --reference-profile outputs/my_reference.npz --width 384 --height 384 \
  --max-frames 180 --profile-repeats 3 --plots \
  --output results/v2_2_profile
python scripts/measure_environment.py --output results/environment.json
```

The profile and command dimensions must match. The prefix contains unchanged motion packets plus a new END marker; the original SCL is preserved. The paired CPU profile alternates renderer order and excludes source inference/video encoding. Do not report it as total live FPS.
