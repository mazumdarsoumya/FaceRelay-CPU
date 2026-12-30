#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != "Darwin" ]; then
  printf '%s\n' 'This script targets macOS. Linux: python3.11 -m venv .venv; source .venv/bin/activate; python -m pip install -e ".[perception,plots,dev]" -c constraints.txt'
  exit 1
fi
printf 'Architecture: %s\n' "$(uname -m)"
scl_python=''
for candidate in python3.11 python3.12 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 13) else 1)'; then
    scl_python="$(command -v "$candidate")"
    break
  fi
done
if [ -z "$scl_python" ]; then
  printf '%s\n' 'Install an ARM64/universal2 Python 3.11 or 3.12 from https://www.python.org/downloads/macos/ and rerun this script. Homebrew is not required.'
  exit 1
fi
if [ "$(uname -m)" = "arm64" ] && [ "$("$scl_python" -c 'import platform; print(platform.machine())')" != "arm64" ]; then
  printf '%s\n' 'Use native ARM64 Python and a Terminal running outside Rosetta.'
  exit 1
fi
if [ -d .venv ]; then
  .venv/bin/python -c 'import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] < (3,13) else 1)' || { printf '%s\n' 'Existing .venv has an incompatible Python. Follow the clean reinstall section in README.md.'; exit 1; }
else
  "$scl_python" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -e '.[perception,plots,dev]' -c constraints.txt
if ! .venv/bin/facerelay model; then
  printf '%s\n' 'Model download is unavailable. Synthetic demo still works. Later run facerelay model, or use --model /path/to/face_landmarker.task.'
fi
.venv/bin/facerelay doctor
.venv/bin/facerelay demo --frames 30 --no-video --no-render --output outputs/setup_check
if ! command -v ffmpeg >/dev/null 2>&1; then
  printf '%s\n' 'FFmpeg is optional and not installed. OpenCV supplies normal video IO.'
fi
printf '%s\n' 'Next commands:' 'source .venv/bin/activate' 'facerelay demo' 'facerelay live' 'facerelay portrait demo' 'facerelay portrait prepare reference.jpg' 'facerelay portrait live --camera 0 --width 256 --height 256' 'Press Space to capture YOUR receiver reference; Q / Esc cancels.' 'Grant Camera permission to Terminal when requested. Q or Esc closes the live window.'
