import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
import facerelay_cpu
from facerelay_cpu.utils.environment import environment_info

def distribution_size(name: str) -> int | None:
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    paths = {Path(distribution.locate_file(path)).resolve() for path in distribution.files or ()}
    return sum((path.stat().st_size for path in paths if path.is_file()))

def measure(repetitions: int) -> dict:
    times = []
    for _ in range(repetitions):
        start = perf_counter()
        subprocess.run([sys.executable, '-m', 'facerelay_cpu', '--help'], capture_output=True, check=True)
        times.append((perf_counter() - start) * 1000)
    root = Path(facerelay_cpu.__file__).parent
    source_bytes = sum((path.stat().st_size for path in root.rglob('*') if path.is_file() and '__pycache__' not in path.parts))
    return {'environment': environment_info(), 'package_source_and_fixture_bytes': source_bytes, 'installed_distribution_bytes': {name: distribution_size(name) for name in ('numpy', 'Pillow', 'mediapipe', 'opencv-python')}, 'help_startup_ms': times, 'startup_mean_ms': float(np.mean(times)), 'startup_p95_ms': float(np.percentile(times, 95)), 'scope': 'Cold process startup with normal OS filesystem caches; --help, no perception asset initialization. Distribution file sizes are logical installed bytes, not compressed downloads, unique disk blocks, or a complete environment size. Missing extras are null.'}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('results/environment.json'))
    parser.add_argument('--repetitions', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 20:
        parser.error('repetitions must be in [1, 20]')
    report = measure(args.repetitions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))
if __name__ == '__main__':
    main()
