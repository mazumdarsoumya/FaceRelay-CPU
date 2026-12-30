import csv
import json
from pathlib import Path
from facerelay_cpu.errors import MediaError

def plot_comparison(directory: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MediaError("Publication plots need the optional plots extra: python -m pip install -e '.[plots]'.") from exc
    directory = Path(directory)
    output = directory / 'plots'
    output.mkdir(exist_ok=True)
    report = json.loads((directory / 'metrics.json').read_text())
    results = report['results']
    with (directory / 'frame_metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    files = []

    def save(fig, name):
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            fig.savefig(output / (name + '.' + suffix), dpi=300, bbox_inches='tight')
            files.append(name + '.' + suffix)
        plt.close(fig)
    for key, label in (('render_mean_ms', 'CPU render latency (ms)'), ('render_fps', 'CPU render frames/s'), ('filter_jawOpen_mae', 'Jaw control filter MAE (engineering)'), ('mouth_aperture_range_px', 'Mesh mouth-aperture range (pixels)')):
        selected = [r for r in results if r.get(key) is not None]
        fig, axis = plt.subplots(figsize=(max(4, len(selected) * 1.0), 3.2))
        axis.bar([r['method'] for r in selected], [r[key] for r in selected], color=['#67798f' if r['method'] == 'V2.1' else '#167b81' for r in selected])
        axis.set_ylabel(label)
        axis.tick_params(axis='x', labelrotation=30)
        save(fig, key)
    for key in ('jawOpen', 'eyeBlinkLeft', 'eyeBlinkRight', 'yaw', 'pitch', 'roll'):
        fig, axis = plt.subplots(figsize=(6.4, 2.8))
        plotted = False
        for i, name in enumerate(('V2.1', 'V2.2')):
            selected = [r for r in rows if r['method'] == name and r.get('decoded_' + key)]
            if not selected:
                continue
            t = [float(r['timestamp_us']) / 1000000.0 for r in selected]
            if i == 0:
                axis.plot(t, [float(r['decoded_' + key]) for r in selected], color='black', linewidth=1, label='Decoded control')
            axis.plot(t, [float(r['filtered_' + key]) for r in selected], label=name, linewidth=1, alpha=0.85)
            plotted = True
        if plotted:
            axis.set_xlabel('Stream time (s)')
            axis.set_ylabel(key + ' renderer control')
            axis.legend(ncol=3, frameon=False)
            save(fig, key + '_filter_trajectory')
        else:
            plt.close(fig)
    fig, axis = plt.subplots(figsize=(4.8, 3.1))
    for result in results:
        if result.get('filter_jawOpen_mae') is not None:
            axis.scatter(result['render_mean_ms'], result['filter_jawOpen_mae'])
            axis.annotate(result['method'], (result['render_mean_ms'], result['filter_jawOpen_mae']), fontsize=7)
    axis.set_xlabel('CPU render mean (ms)')
    axis.set_ylabel('Jaw filter MAE (engineering)')
    save(fig, 'compute_control_tradeoff')
    with (output / 'source_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k, v in results[0].items() if not isinstance(v, dict)])
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k) for k in writer.fieldnames})
    return files

def plot_robustness(directory: Path, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(directory) / 'plots'
    output.mkdir(exist_ok=True)
    for key, label in (('semantic_loss_mae', 'Semantic state MAE'), ('recovery_mean_ms', 'Mean resynchronization (ms)')):
        fig, axis = plt.subplots(figsize=(4.7, 3.0))
        for name in ('V2.1', 'V2.2'):
            selected = [r for r in rows if r['method'] == name and r.get(key) is not None]
            axis.plot([r['packet_loss'] * 100 for r in selected], [r[key] for r in selected], marker='o', label=name)
        axis.set_xlabel('Configured packet loss (%)')
        axis.set_ylabel(label)
        axis.legend(frameon=False)
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            fig.savefig(output / ('loss_' + key + '.' + suffix), dpi=300)
        plt.close(fig)

def pareto_indices(costs):
    import numpy as np
    from facerelay_cpu.errors import CodecError
    values = np.asarray(costs, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise CodecError('Pareto costs must be a finite two-dimensional array; use lower-is-better coordinates.')
    return [i for i, row in enumerate(values) if not np.any(np.all(values <= row, axis=1) & np.any(values < row, axis=1))]

def plot_video_evaluation(directory: Path) -> dict:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MediaError('Video evaluation plots need the optional plots extra.') from exc
    report = json.loads((Path(directory) / 'metrics.json').read_text())
    rows = report.get('results', [report])
    output = Path(directory) / 'plots'
    output.mkdir(parents=True, exist_ok=True)
    files = []
    unavailable = []
    for key, label in (('face_nme', 'Aligned face NME'), ('mouth_nme', 'Aligned mouth NME'), ('eyes_nme', 'Aligned eye NME'), ('brows_nme', 'Aligned brow NME'), ('mouth_semantic_mae', 'Mouth/jaw coefficient MAE'), ('landmark_acceleration_error', 'Aligned landmark acceleration error'), ('face_aligned_ssim', 'Aligned face SSIM')):
        selected = [r for r in rows if r.get(key) is not None]
        if not selected:
            unavailable.append(key)
            continue
        fig, axis = plt.subplots(figsize=(max(4, len(selected) * 1.2), 3.1))
        axis.bar([r['method'] for r in selected], [r[key] for r in selected], color='#167b81')
        axis.set_ylabel(label)
        axis.tick_params(axis='x', labelrotation=25)
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            fig.savefig(output / (key + '.' + suffix), dpi=300, bbox_inches='tight')
            files.append(key + '.' + suffix)
        plt.close(fig)
    selected = [r for r in rows if r.get('face_nme') is not None and r.get('candidate_video_kbps') is not None]
    if selected:
        points = [[r['candidate_video_kbps'], r['face_nme']] for r in selected]
        frontier = pareto_indices(points)
        fig, axis = plt.subplots(figsize=(5, 3.3))
        for index, row in enumerate(selected):
            axis.scatter(*points[index], marker='o' if index in frontier else 'x')
            axis.annotate(row['method'], points[index], fontsize=8)
        axis.set_xlabel('Stored candidate MP4 kbps')
        axis.set_ylabel('Aligned face NME')
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            fig.savefig(output / ('stored_video_rate_nme.' + suffix), dpi=300, bbox_inches='tight')
            files.append('stored_video_rate_nme.' + suffix)
        plt.close(fig)
    with (output / 'source_data.csv').open('w', newline='') as stream:
        columns = list(dict.fromkeys((k for r in rows for k, v in r.items() if not isinstance(v, (dict, list)))))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(({k: r.get(k) for k in columns} for r in rows))
    result = {'created': files, 'unavailable_metrics': unavailable, 'rate_note': 'Candidate video container rate is not SCL motion transport rate. No semantic-rate advantage is inferred from this plot.'}
    (output / 'plot_status.json').write_text(json.dumps(result, indent=2) + '\n')
    return result

def plot_cpu_profile(directory: Path) -> list[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report = json.loads((Path(directory) / 'cpu_profile.json').read_text())
    output = Path(directory) / 'plots'
    output.mkdir(exist_ok=True)
    rows = report['results']
    files = []
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    axes[0].bar([r['method'] for r in rows], [r['mean_ms'] for r in rows], color=['#67798f', '#167b81'])
    axes[0].set_ylabel('Mean CPU render latency (ms)')
    axes[1].bar([r['method'] for r in rows], [r['fps'] for r in rows], color=['#67798f', '#167b81'])
    axes[1].set_ylabel('CPU render frames/s')
    fig.suptitle('Alternating order, three repetitions' if report['repeats'] == 3 else 'Alternating renderer order')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(output / ('paired_cpu_profile.' + suffix), dpi=300, bbox_inches='tight')
        files.append('paired_cpu_profile.' + suffix)
    plt.close(fig)
    return files
