# All targets run on a CPU, from the repository root, in an active environment.
PY ?= python
export CUDA_VISIBLE_DEVICES =

.PHONY: help install smoke test lint stats check checksums clean

help:
	@echo "install smoke test lint stats check checksums clean"

install:
	$(PY) -m pip install -e ".[perception,plots,research,dev]" -c constraints.txt

smoke:
	$(PY) scripts/validate_cpu.py
	$(PY) -m facerelay_cpu doctor
	$(PY) examples/scl2_roundtrip.py
	$(PY) -m facerelay_cpu demo --frames 30 --no-video --no-render
	$(PY) -m facerelay_cpu portrait demo --frames 12 --width 96 --height 96 --no-video --output outputs/portrait_smoke

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check facerelay_cpu tests scripts examples

stats:
	bash research/run_statistics.sh

check:
	$(PY) scripts/check_reported_numbers.py
	cd research/protocols && sha256sum -c --quiet PROTOCOLS.sha256
	$(PY) scripts/checksums.py verify

checksums:
	$(PY) scripts/checksums.py write

clean:
	rm -rf build dist outputs .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
