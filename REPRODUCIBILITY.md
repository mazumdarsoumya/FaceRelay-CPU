# Reproducibility

Tested on Linux x86-64 with Python 3.12, two CPU cores. Run everything from the repository root in an active environment.

## Level 1: installation and smoke tests

No data needed.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[perception,plots,research,dev]" -c constraints.txt
export CUDA_VISIBLE_DEVICES=
make smoke        # validate_cpu.py, facerelay doctor, SCL2 round trip, synthetic demos
make test         # test suite; tests that need a face image or video are skipped
```

The skipped tests run when real media is supplied:

```bash
facerelay model
FACERELAY_FACE_IMAGE=face.png FACERELAY_SOURCE_VIDEO=talk.mp4 python -m pytest -q
```

This level shows that the software works. It tests no result of the study.

## Level 2: numbers, tests and figures from the archived measurements

No video needed.

```bash
make stats        # bash research/run_statistics.sh
make check        # README numbers and file checksums
```

`run_statistics.sh` recomputes every reported value and compares it with `results/expected/` and `EXTERNAL_BASELINE_RESULTS.md`. It stops at the first difference. Data figures go to `outputs/redrawn_figures`. Notebooks 10 and 11 do the same step by step.

## Level 3: the full study

Downloads about 2 GB of video for the primary study and more for the external one, and takes many hours on two cores. Needed besides Python: FFmpeg with libsvtav1 and `taskset`. Read `DATASET_CARD.md` first.

```bash
facerelay model
FACERELAY_ROOT=$PWD/work bash research/run_all.sh
```

This refits the basis and the codec model, stops if they differ from the shipped ones by more than rounding, and repeats the primary evaluation.

External evaluation, afterwards:

```bash
export FACERELAY_ROOT=$PWD/work OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD:$PWD/research
cp results/external_settings.json work/results/        # the frozen settings
cd research/baselines; python people.py audit; python verify.py; python people.py fetch
cd ..; for s in prepare codec network render; do python run_external_baselines.py $s 0 43; done
python run_external_baselines.py av1 0 22; python run_external_baselines.py timing; python run_external_baselines.py export-lp
# LivePortrait: separate environment with CPU PyTorch, LIVEPORTRAIT=folder with code/ and w/
#   python baselines/liveportrait_cpu.py $FACERELAY_ROOT/work/liveportrait/in_ID.npz $FACERELAY_ROOT/work/liveportrait/out_ID.npz 2
python run_external_baselines.py score-lp; python baselines/figure_reconstruction.py
```

`tune.py` repeats the tuning on development people. It writes no AV1 settings: the two in `results/external_settings.json` were taken by hand from the earlier AV1 table, as the protocol says.

`run_all.sh` has not been run as one script. Its steps were run one by one, by the same scripts with other paths, and gave the reported results.

These people have all been examined. A repeat checks the computation. It is not new independent evidence, which needs people from another corpus.

## Level 4: provenance

`historical/README.md` lists earlier versions, archive hashes and commits of the private development history. `research/0.3.0/` holds the scripts of 0.3.0 unchanged; they write to a manuscript folder that is not part of this repository. Protocols are in `research/protocols/`, byte for byte as committed.

```bash
(cd research/protocols && sha256sum -c PROTOCOLS.sha256)
```

## Fixed values

| Item | Value |
|---|---|
| Codec model | `fd3b3cc4c2226f6c` (0.4.0), `0a5ef4db6c85c11e` (0.3.0) |
| Bootstrap seed | 20270131, 10,000 resamples |
| Network trials, primary study | `default_rng([20270131, condition, person, seed])`, 20 seeds |
| Network trials, external study | `default_rng([20270131, condition, person, seed])`, 20 seeds, separate condition list |
| Frozen settings, external study | `results/external_settings.json` |
| Source files | SHA-256 per clip in `results/manifest_*.json` |
| Face Landmarker | SHA-256 in `DATASET_CARD.md` |

## Known differences

- The results were computed with SciPy 1.17.1 and pandas 3.0.6. `constraints.txt` pins SciPy 1.15.3. Level 2 gives identical values with both SciPy versions.
- A refit from cached landmarks agreed with every shipped table to rounding, but its identifier changed because it hashes the last bit. Streams need the shipped model file.
- Timing varies with the machine. MediaPipe output may differ slightly between processors, which could change motion bytes and a refitted model.
- Videos, portraits and landmark files are left out for licence and privacy reasons.
