#!/usr/bin/env bash
# Statistics, reported numbers and data figures from the archived measurements in results/. No video needed.
# Fails if any recomputed number differs from results/expected/ or from EXTERNAL_BASELINE_RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")"; T=$(mktemp -d); KEEP="$T/keep.md"; cp ../EXTERNAL_BASELINE_RESULTS.md "$KEEP"
trap 'cp "$KEEP" ../EXTERNAL_BASELINE_RESULTS.md; rm -rf "$T"' EXIT
mkdir -p "$T/results" "$T/work" "$T/out" ../outputs/redrawn_figures; cp -r ../results/. "$T/results/"; cp ../results/ref_crema.json "$T/work/"
export CUDA_VISIBLE_DEVICES= FACERELAY_ROOT="$T" FACERELAY_FIGURES="$PWD/../outputs/redrawn_figures"; python analyze4.py "$T/out" > /dev/null
if ! diff "$T/out/numbers.tex" ../results/expected/numbers.tex; then echo "numbers differ from results/expected"; exit 1; fi
E="$T/ext"; mkdir -p "$E"; cp ../results/external_* "$E/"; python analyze_external_baselines.py "$E" "$FACERELAY_FIGURES" "$T/out/external_numbers.tex" > /dev/null
if ! diff "$T/out/external_numbers.tex" ../results/expected/external_numbers.tex; then echo "external numbers differ from results/expected"; exit 1; fi
if ! diff "$KEEP" ../EXTERNAL_BASELINE_RESULTS.md; then echo "EXTERNAL_BASELINE_RESULTS.md differs from a fresh run"; exit 1; fi
echo "all reported numbers reproduced"
python figures4.py; echo "data figures redrawn in outputs/redrawn_figures, in plain styling"
