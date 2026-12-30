#!/usr/bin/env bash
# Full 0.4.0 study. Needs FACERELAY_ROOT, an empty work directory. See REPRODUCIBILITY.md.
set -euo pipefail
: "${FACERELAY_ROOT:?set FACERELAY_ROOT to an empty work directory}"
cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/..:$PWD"
mkdir -p "$FACERELAY_ROOT"/{data,work/profiles,results,logs}
GRID=$(seq -f s%02g -s, 1 34 | sed 's/s21,//'); A=$(seq -f s%02g -s, 1 12); B=$(seq -f s%02g -s, 13 34 | sed 's/s21,//'); RAV=$(seq -f a%02g -s, 1 24)
# development people
python fetch.py "$FACERELAY_ROOT/data" grid 20; python fetch.py "$FACERELAY_ROOT/data" ravdess 5
python extract.py grid "$GRID" 0 1 1; python extract.py ravdess "$RAV" 0 1 1
python refs.py grid "$A"; python refs.py grid "$B"; python refs.py ravdess "$RAV"
# refit the basis, then the codec models, and stop if they differ from the shipped ones
python fit_basis.py; python fit4.py; python check_models.py
python dev4_codec.py; python dev4_geo.py; python dev4_render.py; python dev4_blink.py; python dev4_mouth.py
# held-out people, after the freeze
python fetch_crema.py "$FACERELAY_ROOT/data"; python extract.py crema "$(python -c 'import json,os;print(",".join(m["id"] for m in json.load(open(os.environ["FACERELAY_ROOT"]+"/data/manifest_crema.json"))))')" 0 1 1; python prep_crema.py
python verify4.py; python test4_codec.py 0 48; python test4_net.py 0 48; python test4_recon.py 0 48; python test4_av1.py 0 24
# timing: nothing else may run
for r in 1 2 3; do taskset -c "$(python -c 'import os;print(min(os.sched_getaffinity(0)))')" python time4.py $r; done
python live4.py 2
python analyze4.py; python figures4.py; python fig_qual4.py 0 0
