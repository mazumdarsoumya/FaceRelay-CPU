from contextlib import ExitStack
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.metrics import aligned_landmark_errors, aligned_pixel_metrics, blink_scores, color_histogram_distance, geometry_features, psnr, ssim, trajectory
from facerelay_cpu.evaluation.observations import FaceObserver
from facerelay_cpu.evaluation.video import EvaluationVideo, probe_video
from facerelay_cpu.utils.assets import sha256_file
from facerelay_cpu.utils.environment import environment_info

def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys((key for row in rows for key in row)))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def finite_mean(values) -> float | None:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(valid)) if valid else None

def summarize_face_rows(rows: list[dict], channels: list[str]) -> dict:
    valid = [r for r in rows if r.get('paired_detection')]
    result = {'frames': len(rows), 'paired_face_frames': len(valid), 'paired_detection_fraction': len(valid) / len(rows) if rows else 0}
    scalar_names = sorted({key for r in rows for key in r if key.endswith(('_nme', '_ssim', '_psnr_db', '_error', '_distance'))})
    for name in scalar_names:
        result[name] = finite_mean((r.get(name) for r in rows))
    trajectories = {}
    names = channels + ['mouth_aperture_px', 'mouth_aperture_normalized', 'mouth_width_normalized', 'eye_left_aperture_normalized', 'eye_right_aperture_normalized']
    for name in names:
        selected = [r for r in valid if 'source_' + name in r and 'candidate_' + name in r]
        if not selected:
            continue
        a = np.array([r['source_' + name] for r in selected])
        b = np.array([r['candidate_' + name] for r in selected])
        t = np.array([r['timestamp_us'] / 1000000.0 for r in selected])
        trajectories[name] = trajectory(a, b, t, angular=name in ('yaw', 'pitch', 'roll'))
        if name.startswith('eyeBlink'):
            if len(selected) == len(rows):
                result[name + '_events'] = {'status': 'complete_paired_detections', **blink_scores(a, b, t)}
            else:
                result[name + '_events'] = {'status': 'not_scored_detection_gaps', 'paired_samples': len(selected), 'total_samples': len(rows), 'precision': None, 'recall': None, 'f1': None, 'timing_mae_ms': None}
    result['trajectories'] = trajectories
    for group, prefixes in (('mouth', ('mouth', 'jaw')), ('eye', ('eye',)), ('brow', ('brow',)), ('expression', ('mouth', 'jaw', 'eye', 'brow', 'cheek', 'nose'))):
        values = [v['mae'] for name, v in trajectories.items() if name in channels and name.startswith(prefixes)]
        result[group + '_semantic_mae'] = finite_mean(values)
    return result

def evaluate_video(source: Path, candidate: Path, name: str, directory: Path, fps: float=30, size: tuple[int, int]=(384, 384), max_frames: int | None=None, model: Path | None=None, pixel_only: bool=False) -> dict:
    source, candidate, directory = (Path(source), Path(candidate), Path(directory))
    source_info, candidate_info = (probe_video(source), probe_video(candidate))
    duration_limit = max_frames / fps if max_frames else float('inf')
    if abs(min(source_info.duration_s, duration_limit) - min(candidate_info.duration_s, duration_limit)) > 1 / fps + 0.002:
        raise CodecError('Controlled evaluation needs matched video durations within one evaluation frame. Trim/resample both to the same time range first.')
    if source.resolve() == candidate.resolve():
        identity_control = True
    else:
        identity_control = False
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    channels = []
    previous = None
    previous_velocity = None
    start = perf_counter()
    with ExitStack() as stack:
        source_video = stack.enter_context(EvaluationVideo(source, fps, size, max_frames))
        candidate_video = stack.enter_context(EvaluationVideo(candidate, fps, size, max_frames))
        source_observer = None if pixel_only else stack.enter_context(FaceObserver(model))
        candidate_observer = None if pixel_only else stack.enter_context(FaceObserver(model))
        if source_observer:
            channels = [c.name for c in source_observer.channels]
        from itertools import zip_longest
        for index, pair in enumerate(zip_longest(source_video, candidate_video)):
            if pair[0] is None or pair[1] is None:
                raise CodecError('Controlled evaluation produced unequal frame counts; inputs must have matched timing.')
            (timestamp, a), (other_timestamp, b) = pair
            if timestamp != other_timestamp:
                raise CodecError('Evaluation timestamps do not match.')
            row = {'frame': index, 'timestamp_us': timestamp, 'paired_detection': False, 'full_frame_psnr_db': psnr(a, b), 'full_frame_ssim': ssim(a, b), 'full_frame_identical': bool(np.array_equal(a, b)), 'full_frame_color_histogram_distance': color_histogram_distance(a, b)}
            if source_observer:
                sa, cb = (source_observer.observe(a, timestamp), candidate_observer.observe(b, timestamp))
                if sa.timestamp_us != timestamp or cb.timestamp_us != timestamp:
                    raise CodecError('Face observation timestamps do not match the shared evaluation grid.')
                row.update(source_detected=sa.detected, candidate_detected=cb.detected, source_extraction_ms=sa.extraction_ms, candidate_extraction_ms=cb.extraction_ms)
                if sa.detected and cb.detected:
                    errors, aligned, transform = aligned_landmark_errors(sa.landmarks, cb.landmarks)
                    row.update(errors)
                    row.update(aligned_pixel_metrics(a, b, sa.landmarks, transform))
                    row['paired_detection'] = True
                    source_features, candidate_features = (geometry_features(sa.landmarks), geometry_features(aligned))
                    row.update({'source_' + k: v for k, v in {**sa.semantics, **source_features}.items()})
                    row.update({'candidate_' + k: v for k, v in {**cb.semantics, **candidate_features}.items()})
                    residual = (aligned - sa.landmarks[:, :2]) / source_features['iod_px']
                    if previous is not None and previous[0] == index - 1:
                        dt = (timestamp - previous[1]) / 1000000.0
                        velocity = (residual - previous[2]) / dt
                        row['landmark_velocity_error'] = float(np.linalg.norm(velocity, axis=1).mean())
                        if previous_velocity is not None and previous_velocity[0] == index - 1:
                            row['landmark_acceleration_error'] = float(np.linalg.norm((velocity - previous_velocity[1]) / dt, axis=1).mean())
                        previous_velocity = (index, velocity)
                    previous = (index, timestamp, residual)
                else:
                    previous = previous_velocity = None
            rows.append(row)
    if not rows:
        raise CodecError('Evaluation input produced no frames.')
    summary = {'method': name, **summarize_face_rows(rows, channels), 'pixel_only': pixel_only, 'identity_control_same_input_file': identity_control, 'source_sha256': sha256_file(source), 'candidate_sha256': sha256_file(candidate), 'candidate_video_bytes': candidate_info.bytes, 'candidate_video_kbps': candidate_info.bytes * 8 / candidate_info.duration_s / 1000, 'evaluation_fps': fps, 'resolution': list(size), 'processing_seconds': perf_counter() - start, 'environment': environment_info(), 'face_metric_status': 'not_requested' if pixel_only else 'measured' if any((r.get('paired_detection') for r in rows)) else 'no_paired_faces', 'protocol': 'v2.2-similarity-iod-v1', 'sampling': 'All frames on a shared FFmpeg nearest CFR grid starting at zero; no optimized time shift.', 'audio_evaluated': False, 'identity_recognition_evaluated': False, 'pixel_note': 'Full-frame pixel metrics are secondary. PSNR null with identical=true means mathematically infinite PSNR; no finite cap is substituted.'}
    write_csv(directory / 'frame_metrics.csv', rows)
    (directory / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    flat = {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}
    write_csv(directory / 'metrics.csv', [flat])
    (directory / 'summary.md').write_text(f"# {name}\n\nProtocol: v2.2-similarity-iod-v1. Frames: {len(rows)}. Paired detections: {summary['paired_face_frames']}.\n\nFace metrics: {summary['face_metric_status']}. Full-frame PSNR/SSIM are secondary, not identity or perceptual naturalness scores. Audio was not evaluated.\n")
    return summary
