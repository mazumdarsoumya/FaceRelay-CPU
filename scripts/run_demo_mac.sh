#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/facerelay ]; then
  printf '%s\n' 'Run bash scripts/setup_mac.sh first.'
  exit 1
fi
.venv/bin/facerelay demo
.venv/bin/facerelay inspect outputs/demo.scl --limit 1
printf '%s\n' 'Demo files: outputs/demo.scl, outputs/demo.mp4, outputs/benchmark.json, outputs/frames.csv' 'Next: source .venv/bin/activate && facerelay live'
