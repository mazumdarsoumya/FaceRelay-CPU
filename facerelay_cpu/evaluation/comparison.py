from collections import Counter
from contextlib import ExitStack
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import platform
import resource
from time import perf_counter, process_time
import numpy as np
from PIL import Image, ImageDraw
from facerelay_cpu.coding.bitstream import SCLReader, SCLWriter, StreamHeader
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.baseline_v21.config import PortraitConfig as V21Config
from facerelay_cpu.evaluation.baseline_v21.renderer import ReferenceRenderer as V21Renderer
from facerelay_cpu.evaluation.metrics import color_histogram_distance, correlation
from facerelay_cpu.evaluation.runner import finite_mean, write_csv
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.synthetic import synthetic_sequence
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.playout import PortraitPlayout
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer
from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter
from facerelay_cpu.streaming.packet import PacketType
from facerelay_cpu.streaming.sender import Sender
from facerelay_cpu.utils.assets import sha256_file
from facerelay_cpu.utils.environment import environment_info

def synthetic_scl(path: Path, frames: int, fps: float, seed: int, quant_bits: int=6, intra_interval: int=30) -> dict:
    config = CodecConfig(fps=fps, quant_bits=quant_bits, intra_interval=intra_interval)
    channels = select_channels(config.channel_set, config.quant_bits, config.pose_bits)
    sender = Sender(channels, config)
    measurements = []
    with SCLWriter(path, StreamHeader(channels, fps, {'source': 'synthetic', 'purpose': 'renderer engineering comparison'})) as writer:
        for state in synthetic_sequence(channels, frames, fps, seed):
            encoded = sender.encode(state)
            writer.write(encoded.packet)
            measurements.append({'encode_ms': encoded.encode_ms, 'entropy_ms': encoded.entropy_ms, 'packetization_ms': encoded.packetization_ms})
        writer.write(sender.end_packet())
    return {'kind': 'synthetic', 'frames': frames, 'configuration': config.to_dict(), 'mean_stage_ms': {k: finite_mean((r[k] for r in measurements)) for k in measurements[0]}}

def rate_report(path: Path, reference_bytes: int | None) -> dict:
    sizes = Counter()
    counts = Counter()
    payload = packet_bytes = frames = 0
    first = last = None
    with SCLReader(path) as reader:
        header_bytes = reader.header_size
        for packet in reader:
            size = len(packet.to_bytes())
            if packet.kind == PacketType.END:
                end_bytes = size
                break
            first = packet.timestamp_us if first is None else first
            last = packet.timestamp_us
            sizes[packet.kind.name] += size
            counts[packet.kind.name] += 1
            payload += len(packet.payload)
            packet_bytes += size
            frames += 1
        fps = reader.header.fps
    if not frames:
        raise CodecError('Comparison SCL contains no facial motion frames.')
    duration = (last - first) / 1000000.0 + 1 / fps
    return {'frames': frames, 'duration_s': duration, 'semantic_payload_bytes': payload, 'packet_bytes': packet_bytes, 'container_header_bytes': header_bytes, 'end_packet_bytes': end_bytes, 'file_bytes': path.stat().st_size, 'semantic_kbps': payload * 8 / duration / 1000, 'packet_kbps': packet_bytes * 8 / duration / 1000, 'payload_bits_per_frame': payload * 8 / frames, 'packet_bits_per_frame': packet_bytes * 8 / frames, 'average_packet_bytes': packet_bytes / frames, 'mean_packet_bytes_by_type': {k: sizes[k] / counts[k] for k in counts}, 'packet_counts': dict(counts), 'reference_initialization_bytes': reference_bytes, 'reference_amortized_kbps': {str(seconds): reference_bytes * 8 / seconds / 1000 if reference_bytes is not None else None for seconds in (10, 30, 60, 300)}, 'reference_note': 'One-time selected reference bytes, not semantic packets. Profile/transport negotiation bytes and audio are excluded.'}

def renderer_variants(config: PortraitConfig, ablations: bool) -> list[tuple[str, type, object]]:
    v21 = V21Config(**{f.name: getattr(config, f.name) for f in fields(V21Config)})
    result = [('V2.1', V21Renderer, v21), ('V2.2', ReferenceRenderer, config)]
    if ablations:
        result.extend(((name, ReferenceRenderer, replace(config, **changes)) for name, changes in (('V2.2-no-reference-relative', {'reference_relative': False}), ('V2.2-jaw-gain-1', {'jaw_gain': 1.0}), ('V2.2-uniform-filter', {'group_filtering': False}), ('V2.2-flat-cavity', {'cavity_shading': False}), ('V2.2-linear-blink', {'blink_response': 1.0}))))
    return result

def peak_rss_mib() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 ** 2 if platform.system() == 'Darwin' else 1024)

def compare_renderers(path: Path, profile: ReferenceProfile, config: PortraitConfig, directory: Path, network: NetworkConfig | None=None, ablations: bool=False, write_video: bool=True, preparation_ms: float=0, source_encoding: dict | None=None, concealment: str='hold') -> dict:
    network = network or NetworkConfig()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for sub in ('videos', 'frames', 'plots'):
        (directory / sub).mkdir(exist_ok=True)
    rates = rate_report(path, profile.metadata.get('initialization_bytes'))
    variants = renderer_variants(config, ablations)
    frame_rows = []
    results = []
    digests = {}
    qualitative_indices = set(np.linspace(0, rates['frames'] - 1, min(10, rates['frames'])).astype(int))
    for variant, renderer_class, settings in variants:
        with ExitStack() as stack:
            playout = stack.enter_context(PortraitPlayout(path, network, concealment))
            renderer = stack.enter_context(renderer_class(profile, playout.header.channels, settings))
            reference_decoder = DirectMotionDecoder(playout.header.channels, CodecConfig())
            writer = stack.enter_context(TimestampVideoWriter(directory / 'videos' / (variant + '.mp4'), playout.header.fps, profile.size)) if write_video else None
            control_log = {}
            original_controls = renderer._controls

            def measured_controls(state, timestamp):
                controls = original_controls(state, timestamp)
                control_log.clear()
                control_log.update(controls)
                return controls
            renderer._controls = measured_controls
            digest = hashlib.sha256()
            rows = []
            render_started = perf_counter()
            cpu_started = process_time()
            previous_frame = previous_controls = None
            for item in playout:
                state = item.decoded.state
                clean = reference_decoder.step(item.packet.sequence, item.packet.timestamp_us, item.packet).state
                if item.decoded.recovered:
                    renderer.reset()
                image = renderer.render(state)
                digest.update(state.values.tobytes() + state.timestamp_us.to_bytes(8, 'big'))
                write_start = perf_counter()
                if writer:
                    writer.submit(image, state.timestamp_us)
                write_ms = (perf_counter() - write_start) * 1000
                row = {'method': variant, 'frame': item.packet.sequence, 'timestamp_us': state.timestamp_us, 'concealed': item.decoded.concealed, 'recovered': item.decoded.recovered, 'semantic_loss_mae': float(np.mean(np.abs(state.values - clean.values))), 'decode_ms': item.decode_ms, 'network_ms': item.network_ms, 'video_write_ms': write_ms, **renderer.last_timings, 'geometry_scale': renderer.last_info['geometry_scale'], 'geometry_mouth_aperture_px': renderer.last_info['mouth_aperture_px'], 'geometry_left_eye_aperture_px': renderer.last_info['eye_aperture_px']['left'], 'geometry_right_eye_aperture_px': renderer.last_info['eye_aperture_px']['right'], 'reference_color_histogram_distance': color_histogram_distance(profile.texture, image)}
                for group, prefixes in (('mouth', ('mouth', 'jaw')), ('eyes', ('eye',)), ('pose', ('yaw', 'pitch', 'roll'))):
                    indices = [i for i, c in enumerate(playout.header.channels) if c.name.startswith(prefixes)]
                    if indices:
                        row[group + '_loss_mae'] = float(np.mean(np.abs(state.values[indices] - clean.values[indices])))
                decoded = state.as_dict(playout.header.channels)
                for key in ('jawOpen', 'eyeBlinkLeft', 'eyeBlinkRight', 'yaw', 'pitch', 'roll'):
                    if key in decoded:
                        row['decoded_' + key] = decoded[key]
                        row['filtered_' + key] = control_log[key]
                row['processing_ms'] = item.decode_ms + item.network_ms + renderer.last_timings['portrait_render_ms'] + write_ms
                if previous_frame is not None and np.array_equal(state.values, previous_controls):
                    row['constant_state_pixel_difference'] = float(np.abs(image.astype(float) - previous_frame.astype(float)).mean())
                previous_frame, previous_controls = (image, state.values.copy())
                if item.packet.sequence in qualitative_indices and variant in ('V2.1', 'V2.2'):
                    Image.fromarray(image).save(directory / 'frames' / f'{variant}_{item.packet.sequence:06d}.png')
                rows.append(row)
            cpu_elapsed = process_time() - cpu_started
            elapsed = perf_counter() - render_started
            summary = playout.summary()
            frames = len(rows)
            render_values = np.array([r['portrait_render_ms'] for r in rows])
            result = {'method': variant, 'frames': frames, 'packet_loss': network.packet_loss, 'semantic_kbps': rates['semantic_kbps'], 'packet_kbps': rates['packet_kbps'], 'render_mean_ms': float(render_values.mean()), 'render_median_ms': float(np.median(render_values)), 'render_p95_ms': float(np.percentile(render_values, 95)), 'render_fps': 1000 / float(render_values.mean()), 'median_instantaneous_fps': float(np.median(1000 / render_values)), 'processing_fps': frames / elapsed, 'processing_seconds': elapsed, 'cpu_seconds': cpu_elapsed, 'process_cpu_percent_one_core': 100 * cpu_elapsed / elapsed, 'process_peak_rss_mib': peak_rss_mib(), 'reference_preparation_ms': preparation_ms, 'semantic_loss_mae': finite_mean((r['semantic_loss_mae'] for r in rows)), 'mouth_aperture_peak_px': max((r['geometry_mouth_aperture_px'] for r in rows)), 'mouth_aperture_range_px': float(np.ptp([r['geometry_mouth_aperture_px'] for r in rows])), 'geometry_limited_fraction': float(np.mean([r['geometry_scale'] < 0.999 for r in rows])), 'concealed_frames': summary['concealed_frames'], 'dropped_packets': summary['dropped_packets'], 'late_packets': summary['late_packets'], 'reordered_arrivals': summary['reordered_arrivals'], 'recovered_frames': summary['recovered_frames'], 'recovery_mean_ms': finite_mean(summary['recovery_ms_recent_4096']), 'synchronized_at_end': summary['synchronized_at_end'], 'constant_state_pixel_difference': finite_mean((r.get('constant_state_pixel_difference') for r in rows)), 'reference_color_histogram_distance': finite_mean((r['reference_color_histogram_distance'] for r in rows)), 'warp_backend': renderer.warper.backend}
            for group in ('mouth', 'eyes', 'pose'):
                result[group + '_loss_mae'] = finite_mean((r.get(group + '_loss_mae') for r in rows))
            for key in ('jawOpen', 'eyeBlinkLeft', 'eyeBlinkRight', 'yaw', 'pitch', 'roll'):
                selected = [r for r in rows if 'decoded_' + key in r]
                if selected:
                    source = np.array([r['decoded_' + key] for r in selected])
                    filtered = np.array([r['filtered_' + key] for r in selected])
                    result['filter_' + key + '_mae'] = float(np.mean(np.abs(filtered - source)))
                    result['filter_' + key + '_correlation'] = correlation(source, filtered)
            for stage in renderer.last_timings:
                result[stage + '_mean'] = finite_mean((r[stage] for r in rows))
            result['configuration'] = settings.to_dict()
            results.append(result)
            frame_rows.extend(rows)
            digests[variant] = digest.hexdigest()
    if len(set(digests.values())) != 1:
        raise CodecError('Comparison failed: renderers did not receive identical decoded semantic motion.')
    frame_indices = sorted(qualitative_indices)
    for frame in frame_indices:
        images = [Image.open(directory / 'frames' / f'{name}_{frame:06d}.png').convert('RGB') for name in ('V2.1', 'V2.2')]
        panel = Image.new('RGB', (profile.size[0] * 2, profile.size[1] + 28), 'white')
        for i, im in enumerate(images):
            panel.paste(im, (i * profile.size[0], 28))
            ImageDraw.Draw(panel).text((i * profile.size[0] + 8, 8), f"{('V2.1', 'V2.2')[i]} | frame {frame}", fill='black')
        panel.save(directory / 'frames' / f'comparison_{frame:06d}.png')
    report = {'protocol': 'same-scl-same-profile-v1', 'scl_sha256': sha256_file(path), 'decoded_state_sha256': digests, 'reference_sha256': profile.metadata['reference_sha256'], 'reference_geometry_source': profile.metadata['geometry_source'], 'configuration': config.to_dict(), 'network': network.to_dict(), 'concealment': concealment, 'rates': rates, 'results': results, 'environment': environment_info(), 'source_encoding': source_encoding, 'original_source_pixels_required': False, 'audio_evaluated': False, 'measurement_scope': 'Render/geometry/filter engineering metrics. Filter MAE compares renderer controls against decoded controls, not MediaPipe output-frame fidelity. RSS is the cumulative process high-water mark, not isolated per-method memory. CPU percent excludes FFmpeg child processes.', 'face_fidelity_status': 'Requires separately running compare-video against a matched source with the perception extra. Not inferred from internal renderer geometry.'}
    (directory / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    write_csv(directory / 'metrics.csv', [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in results])
    write_csv(directory / 'frame_metrics.csv', frame_rows)
    write_csv(directory / 'latency.csv', [{k: v for k, v in r.items() if k in ('method', 'frame', 'timestamp_us') or k.endswith('_ms')} for r in frame_rows])
    write_csv(directory / 'bitrate.csv', [{k: v for k, v in rates.items() if not isinstance(v, dict)}])
    (directory / 'summary.md').write_text('# V2.1 / V2.2 controlled renderer comparison\n\nBoth renderers received identical decoded states from one SCL1 file and the same prepared appearance. See metrics.json for checksums, settings, and environment.\n\n| Method | Render FPS | Mean ms | p95 ms | Mouth filter MAE | Semantic kbps |\n|---|---:|---:|---:|---:|---:|\n' + ''.join((f"| {r['method']} | {r['render_fps']:.3f} | {r['render_mean_ms']:.3f} | {r['render_p95_ms']:.3f} | {r.get('filter_jawOpen_mae', 0):.5f} | {r['semantic_kbps']:.4f} |\n" for r in results)) + '\nThese are engineering metrics, not measured perceptual naturalness or source facial landmark fidelity. One-time reference bytes and audio are separate. Uniformly sampled figures are not selected by candidate quality.\n')
    return report

def prefix_scl(source: Path, output: Path, frames: int) -> Path:
    from facerelay_cpu.streaming.packet import NO_BASE, Packet
    if frames <= 0 or source.resolve() == output.resolve():
        raise CodecError('A comparison prefix needs a positive frame count and a separate output file.')
    with SCLReader(source) as reader:
        with SCLWriter(output, reader.header) as writer:
            count = 0
            last_timestamp = 0
            for packet in reader:
                if packet.kind == PacketType.END:
                    break
                writer.write(packet)
                count += 1
                last_timestamp = packet.timestamp_us
                if count >= frames:
                    break
            if not count:
                raise CodecError('SCL comparison prefix contains no motion packets.')
            writer.write(Packet(PacketType.END, count, NO_BASE, last_timestamp + round(1000000.0 / reader.header.fps), detected=False))
    return output
