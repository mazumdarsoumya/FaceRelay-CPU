# Third-party notices

The MIT licence in `LICENSE` covers the original source code and documentation of this repository. It does not relicense anything below. This page is a record, not legal advice.

## Outside the MIT statement

| Files | Why |
|---|---|
| `facerelay_cpu/block/data/rigid_v4.npz`, `facerelay_cpu/renderer/portrait/data/basis_v4.npz`, `research/baselines/pca_30.npz`, `research/baselines/fap_inspired.npz`, `research/baselines/trioux_inspired.npz` | numeric tables estimated from landmarks of GRID (CC BY 4.0) and 12 RAVDESS actors (CC BY-NC-SA 4.0). Whether such tables are adapted material under the RAVDESS licence is unsettled. Until the authors decide, treat them as research material for non-commercial use. |
| `facerelay_cpu/block/data/grid_fit8.npz` | tables estimated from GRID only (CC BY 4.0, attribution: Cooke, Barker, Cunningham, Shao) |
| `results/*crema*`, `results/test4_*`, `results/external_*` and other tables computed on CREMA-D | contain information from CREMA-D, made available under the Open Database License 1.0, contents under the Database Contents License 1.0 |
| `results/` tables computed on RAVDESS actors (ids a01 to a24) | measurements of material under CC BY-NC-SA 4.0 |
| `facerelay_cpu/renderer/portrait/data/fictional_reference*.jpg` | synthetic portraits of fictional people from an image generator, see `docs/FIXTURES.md`. Copyright in such images is uncertain in several countries. |

## Software used at run time, not redistributed

| Component | Role | Licence |
|---|---|---|
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | arrays | BSD-3-Clause |
| [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | images | MIT-CMU (HPND) |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) 0.10.32 | landmarks | Apache 2.0 |
| [opencv-python](https://github.com/opencv/opencv-python#licensing) 4.11.0.86 | video, warping | Apache 2.0; the wheels include FFmpeg under LGPL 2.1 |
| [Matplotlib](https://matplotlib.org/stable/project/license.html), [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [pandas](https://github.com/pandas-dev/pandas/blob/main/LICENSE) | plots, statistics | PSF-based; BSD-3-Clause; BSD-3-Clause |
| [remotezip](https://github.com/gtsystem/python-remotezip) | partial downloads from Zenodo | MIT |
| [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE), [Ruff](https://github.com/astral-sh/ruff/blob/main/LICENSE) | tests, lint | MIT |
| [FFmpeg](https://ffmpeg.org/legal.html) 6.1.1 | conventional codec baselines | LGPL or GPL, depending on the build |
| [SVT-AV1](https://gitlab.com/AOMediaCodec/SVT-AV1) 1.7.0 | AV1 baseline | BSD-3-Clause Clear, with the Alliance for Open Media Patent License 1.0 |

## Models, not redistributed

- MediaPipe Face Landmarker, downloaded by an explicit user command from Google's model host. See the [official guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) for its model cards.
- LivePortrait network code and weights by Kuaishou, MIT licence. Needed only to repeat that baseline. The InsightFace weights in the same repository are restricted to non-commercial research and were not used.

## Formats and conventions

Landmark indices follow MediaPipe's published Face Landmarker topology. The arithmetic coder follows Witten, Neal and Cleary (1987) and was written for this project. The bundled GitHub workflow uses `actions/checkout` and `actions/setup-python` (MIT).
