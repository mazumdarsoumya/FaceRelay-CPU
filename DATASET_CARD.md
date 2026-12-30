# Dataset and model card

No recording, portrait, landmark file or pretrained network is in this repository. The scripts fetch them from the official sources.

## Corpora

| | GRID | RAVDESS | CREMA-D |
|---|---|---|---|
| Official source | [Zenodo 3625687](https://doi.org/10.5281/zenodo.3625687), version 1.0 | [Zenodo 1188976](https://doi.org/10.5281/zenodo.1188976), version 1.0.0 | [CheyneyComputerScience/CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), default branch, downloaded 2026-12-29 and 2026-12-30 |
| Licence | CC BY 4.0 | CC BY-NC-SA 4.0; commercial licences are sold separately | Open Database License 1.0, contents under the Database Contents License 1.0 |
| Cite | Cooke et al., J. Acoust. Soc. Am. 120(5), 2006 | Livingstone and Russo, PLoS ONE 13(5): e0196391, 2018 | Cao et al., IEEE Trans. Affective Computing 5(4), 2014, doi 10.1109/TAFFC.2014.2336244 |
| Role | fit s01 to s12, selection s13 to s34 without s21 | fit a01 to a12, selection a13 to a24 | test only |
| People | 33 | 24 | 48 (primary), 43 (external) |
| Clips per person | 20, plus 1 reference clip | 5, plus 1 reference clip | 10, plus 1 reference clip |
| Video | 360 x 288, 25 frames/s | 1280 x 720, 29.97 frames/s | 480 x 360, 29.97 frames/s |
| Content | scripted six-word sentences | two scripted sentences, acted | twelve scripted sentences, acted |
| Fetch | `research/fetch.py DIR grid 20` | `research/fetch.py DIR ravdess 5` | `research/fetch_crema.py DIR`; `research/baselines/people.py fetch` |
| File list with SHA-256 | `results/manifest_grid.json` | `results/manifest_ravdess.json` | `results/manifest_crema.json`, `results/manifest_crema2.json` |

The CREMA-D authors ask users to fill in a form linked from their README. Everyone who downloads it should do that.

Folders created under `FACERELAY_ROOT`: `data/<corpus>/<person>/<clip>`, `feat/<corpus>/<person>/<clip>.npz` (landmarks), `work/profiles/` (portraits), `results/`. All of these except the result tables contain personal data and stay local. `.gitignore` excludes them.

## Exclusions

CREMA-D, first group: 480 motion clips drawn, 8 shorter than 50 frames, 1 without any detected face (1076_MTI_SAD_XX), 471 kept. Second group: 430 clips, no portrait rejected, no frame without a detected face; the 50-frame rule applied as before. GRID: four development clips that decode to 2 to 5 frames. The reference frame was replaced by rule for s22 (frame 15) and a01 (frame 5).

Not used: emotion labels, perceptual ratings, audio. Nobody is identified beyond the corpus codes.

## What the repository holds about these people

`results/` has numeric scores per person or clip, keyed by corpus codes: rates, errors, correlations, timing. `results/manifest_*.json` has file names and checksums. The fitted tables in `facerelay_cpu/*/data/` and `research/baselines/*.npz` are averages over the fitting people.

Data derived from CREMA-D: this repository contains information from CREMA-D, which is made available under the Open Database License 1.0.

## Pretrained models

| | MediaPipe Face Landmarker | LivePortrait |
|---|---|---|
| Source | Google model host, `face_landmarker/float16/1`; fetched by `facerelay model` | [KwaiVGI/LivePortrait](https://huggingface.co/KwaiVGI/LivePortrait), model revision starting 82a4fa67, code from the Hugging Face space at revision a5317308 |
| Version | bundle version 1, run with MediaPipe 0.10.32 | base models of July 2024 |
| Licence | MediaPipe is Apache 2.0; the model cards state the terms of the models | MIT |
| Purpose | input motion and scoring | external renderer baseline |
| SHA-256 of the file used | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` | not recorded; the revisions are pinned |

The checksum was computed after download. It is not published by Google.

The LivePortrait repository also contains InsightFace detector weights with non-commercial terms. They were not downloaded or used.

## Limits

Frontal studio recordings of scripted English. Demographic balance was not analysed. These data say nothing about webcams, poor light, glasses glare, occlusion or large head turns.
