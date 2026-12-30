# CPU-only policy

Every stage run by this project uses CPUs: video decoding, landmarks, fitting, coding, decoding, rendering, conventional codecs, external baselines, statistics, benchmarks and tests.

- The MediaPipe delegate is set to CPU in `facerelay_cpu/perception/face_landmarker.py`. FFmpeg uses libx264, libx265 and libsvtav1 only.
- No package in `constraints.txt` or `pyproject.toml` needs CUDA, ROCm, MPS, DirectML or a TPU. PyTorch is not a dependency.
- LivePortrait, an optional external baseline, needs CPU PyTorch in a separate environment. `research/baselines/liveportrait_cpu.py` hides accelerators and stops if one is visible.
- Set `CUDA_VISIBLE_DEVICES=` before running. `python scripts/validate_cpu.py` prints the environment and exits with status 1 if an accelerator is visible.

## Pretrained models

The Face Landmarker and LivePortrait were pretrained by their authors. That training may have used accelerators, and nothing here claims otherwise. This project ran them for inference only, on a CPU, and trained no neural network.

## Reported runs

All reported runs used a 2-core Intel Xeon (2.6 GHz) Linux virtual machine with 15 GB of memory and no GPU. Nothing was run on Kaggle, Colab or macOS.
