import csv
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.comparison import peak_rss_mib, renderer_variants
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.playout import PortraitPlayout
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.utils.assets import sha256_file

def profile_cpu(path: Path, profile: ReferenceProfile, config: PortraitConfig, directory: Path, repeats: int=3) -> dict:
    if not 1 <= repeats <= 10:
        raise CodecError('CPU profile repetitions must be between 1 and 10.')
    directory.mkdir(parents=True, exist_ok=True)
    methods = renderer_variants(config, False)
    records = []
    cpu_start = process_time()
    start = perf_counter()
    for repeat in range(repeats):
        with PortraitPlayout(path) as playout:
            renderers = [cls(profile, playout.header.channels, settings) for _, cls, settings in methods]
            try:
                for frame, item in enumerate(playout):
                    state = item.decoded.state
                    if frame == 0:
                        for renderer in renderers:
                            renderer.render(state)
                            renderer.reset()
                    order = (0, 1) if (frame + repeat) % 2 == 0 else (1, 0)
                    for index in order:
                        renderer = renderers[index]
                        renderer.render(state)
                        records.append({'method': methods[index][0], 'repeat': repeat, 'frame': frame, 'timestamp_us': state.timestamp_us, **renderer.last_timings})
            finally:
                for renderer in renderers:
                    renderer.close()
    elapsed = perf_counter() - start
    summaries = []
    for name, _, settings in methods:
        rows = [r for r in records if r['method'] == name]
        times = np.array([r['portrait_render_ms'] for r in rows])
        summaries.append({'method': name, 'rendered_frames': len(rows), 'mean_ms': float(times.mean()), 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)), 'fps': 1000 / float(times.mean()), 'stage_mean_ms': {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key.endswith('_ms')}, 'configuration': settings.to_dict()})
    report = {'results': summaries, 'repeats': repeats, 'scl_sha256': sha256_file(path), 'resolution': list(profile.size), 'reference_sha256': profile.metadata['reference_sha256'], 'process_peak_rss_mib': peak_rss_mib(), 'process_cpu_percent_one_core': 100 * (process_time() - cpu_start) / elapsed, 'elapsed_s': elapsed, 'protocol': 'One untimed first-frame warm-up per renderer/repetition; alternating renderer order per frame and repetition. Render stage only; no source inference, video writer, image histogram, or plotting inside timed render calls. Decode is outside render timing.'}
    with (directory / 'cpu_profile_frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (directory / 'cpu_profile.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report
