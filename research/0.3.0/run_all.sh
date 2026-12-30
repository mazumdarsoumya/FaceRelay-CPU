#!/usr/bin/env bash
# Full experiment. Needs FACERELAY_ROOT. See REPRODUCIBILITY.md.
set -euo pipefail
: "${FACERELAY_ROOT:?set FACERELAY_ROOT to an empty work directory}"
cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p "$FACERELAY_ROOT"/{data,work/profiles,results,logs}
DEV=$(seq -f s%02g -s, 1 12); TEST=$(seq -f s%02g -s, 13 34 | sed 's/s21,//'); RAV=$(seq -f a%02g -s, 1 24)
python fetch.py "$FACERELAY_ROOT/data" grid 20; python fetch.py "$FACERELAY_ROOT/data" ravdess 5
for i in "$DEV" "$TEST"; do python extract.py grid "$i" 0 1 1; python refs.py grid "$i"; done
python extract.py ravdess "$RAV" 0 1 1; python refs.py ravdess "$RAV"
python dev_rd.py                                             # writes the geometry metric and the design sweep
python fit_block.py 0 "$FACERELAY_ROOT/work/model_alpha0.npz"  # ablation model; the main model ships with the package
python run_rd.py; python run_net.py
python run_recon.py grid "$TEST" 3 g; python run_recon.py ravdess "$RAV" 2 r
bash run_time_all.sh; taskset -c 0 python run_codec_time.py
python run_udp.py || echo "loopback capture needs root; skipped"
python extract.py grid "$TEST" 0 1 2; python extract.py grid "$TEST" 0 1 3; python run_stride.py
python analyze.py; python figures.py; python fig_qual.py
