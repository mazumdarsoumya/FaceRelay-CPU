#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scl_python=python
if [ -x .venv/bin/python ]; then
  scl_python=.venv/bin/python
fi
if "$scl_python" -c 'import pytest' >/dev/null 2>&1; then
  "$scl_python" -m pytest -q
else
  printf '%s\n' 'pytest is unavailable; running the same unittest-compatible suite with the standard library.'
  "$scl_python" -m unittest discover -s tests -v
fi
"$scl_python" -m facerelay_cpu doctor
