# Research scripts

| Path | Content |
|---|---|
| `protocols/` | protocols as committed before testing |
| `run_statistics.sh` | recomputes all reported numbers from `results/`, no video needed |
| `run_all.sh` | full primary study from the original videos |
| `analyze4.py`, `figures4.py` | statistics and data figures of the primary evaluation |
| `test4_*.py`, `time4.py`, `live4.py`, `verify4.py` | primary evaluation, timing, paced UDP run, receiver check |
| `dev4_*.py`, `fit4.py`, `fit_basis.py`, `check_models.py` | development choices and fitting |
| `baselines/`, `run_external_baselines.py`, `analyze_external_baselines.py` | external evaluation |
| `0.3.0/` | scripts of 0.3.0, unchanged, kept as a record |

`fig_qual4.py` and `baselines/figure_reconstruction.py` draw corpus speakers. Their output goes to `outputs/private_figures` and must not be committed.

## Labels used in code and tables

| Label | Meaning |
|---|---|
| `V2.2` | the sequential baseline: SCL1 with its default settings |
| `V2.2 refresh`, `V2.2 no filter` | the same with an independent frame every time, or without the sender's smoothing |
| `0.3.0` | the hand-tuned mesh renderer of release 0.3.0 |
| `klt_dct_a0.5` | FaceRelay-CPU: spatial and temporal transform, geometry weight 0.5 |
| `klt_dct_a0` | unweighted transform |
| `dct_only_a0`, `klt_only_*` | temporal transform alone, spatial transform alone |
| `scalar_diff_a0` | scalar coding with frame differences inside a block |
| `reduced K.. b.. f..` | fewer blendshapes, b bits, every f-th frame |
| `s0` to `s7` | step index; `G1`, `G5` block length |
| `crema`, `crema2` | the 48 and the 43 CREMA-D actors |
| `FaceRelay`, `FAP`, `PCA`, `Trioux` | motion coders of the external evaluation |
