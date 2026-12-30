# Changelog

## 0.4.0

Codec and renderer
- Head shift and size added to the stream: 37 controls, SCL2 version 2. Files of 0.3.0 (34 controls) and SCL1 files still read.
- Face basis fitted to measured landmarks on 24 people, stronger eyelid and mouth opening.
- Detection masks coded in every study run. The encoder pads incomplete blocks.

Evidence
- Primary evaluation on 48 CREMA-D actors with a scalar coder, transform ablations, half-rate updates and AV1.
- External evaluation on 43 further actors with FAP-inspired, PCA and Trioux-inspired coders, AV1 and LivePortrait.
- Selection rule corrected: 0.3.0 had compared rounded values.

Repository preparation, no change to package code, settings or measurements
- Manuscript, corpus images and the private history bundle removed from the public tree.
- CI repaired. The old workflow called `facerelay_cpu`, but the command is `facerelay`.
- `run_statistics.sh` compares with `results/expected/` and also checks `EXTERNAL_BASELINE_RESULTS.md`.
- `research` extra, checksum tool, README number check and `examples/scl2_roundtrip.py` added.
- `.gitignore` corrected. It had hidden `results/` and `*.npz`, so one baseline model (`trioux_inspired.npz`) was missing from the private history.
- `CLAIM_EVIDENCE_MAP.md`: the table of external values had been empty and is now filled.

## 0.3.0

- SCL2: self-contained three-frame blocks with a geometry-weighted transform, 34 controls.
- Relative head pose. Study on 45 held-out GRID and RAVDESS people, who later became development people.

## 0.2.x and 0.1.0

Earlier unpublished versions under another project name: the SCL1 codec, the network simulator, the portrait renderer and its evaluation tools. See `historical/`.
