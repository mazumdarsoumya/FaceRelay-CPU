# Model assets

No pretrained model is bundled. Run `facerelay model` to explicitly download the version-1 Face Landmarker task bundle.

macOS default: `~/Library/Caches/facerelay-cpu/face_landmarker.task`.
Linux default: `${XDG_CACHE_HOME:-~/.cache}/facerelay-cpu/face_landmarker.task`.

Use `--model face_landmarker.task` for an explicit local model. Set `FACERELAY_MODEL` to override the default for all commands. A supplied file is validated and never uploaded. For offline Kaggle, attach the file as a Kaggle Dataset and use its discovered `/kaggle/input/...` path through the notebook cells.

Downloads check byte limits, archive CRCs, the three required TFLite model entries, and an optional caller-supplied SHA-256. A computed checksum is stored adjacent to a newly downloaded model for later integrity checks. The computed checksum is not an upstream signed authenticity assertion.
