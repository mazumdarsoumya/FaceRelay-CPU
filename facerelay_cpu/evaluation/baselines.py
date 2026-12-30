import json
from pathlib import Path
import random
import shutil
import subprocess
from time import perf_counter
from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.evaluation.runner import evaluate_video, write_csv
from facerelay_cpu.evaluation.video import probe_video
from facerelay_cpu.utils.assets import sha256_file

def conventional_baselines(source: Path, directory: Path, bitrates: list[int], fps: float=30, size: tuple[int, int]=(384, 384)) -> dict:
    executable = shutil.which('ffmpeg')
    if not executable:
        raise MediaError('Conventional video baselines require optional FFmpeg.')
    if not bitrates or any((value <= 0 for value in bitrates)):
        raise CodecError('Conventional target bitrates must be positive integer kbps.')
    probe_video(source)
    directory.mkdir(parents=True, exist_ok=True)
    available = subprocess.run([executable, '-hide_banner', '-encoders'], capture_output=True, text=True, check=True).stdout
    methods = (('H264', 'libx264', ['-preset', 'medium']), ('HEVC', 'libx265', ['-preset', 'medium', '-x265-params', 'pools=1:frame-threads=1:log-level=error']), ('AV1', 'libaom-av1', ['-cpu-used', '6', '-row-mt', '1']))
    rows = []
    unavailable = []
    for name, codec, options in methods:
        if codec not in available:
            unavailable.append(name)
            continue
        for bitrate in bitrates:
            output = directory / f'{name}_{bitrate}kbps.mp4'
            if output.resolve() == source.resolve():
                raise CodecError('Conventional baseline output would overwrite the input.')
            command = [executable, '-hide_banner', '-v', 'error', '-y', '-threads', '2', '-i', str(source), '-an', '-vf', f'fps={fps}:start_time=0:round=near,scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease,pad={size[0]}:{size[1]}:(ow-iw)/2:(oh-ih)/2', '-c:v', codec, '-b:v', f'{bitrate}k', *options, '-threads', '2', '-pix_fmt', 'yuv420p', str(output)]
            start = perf_counter()
            result = subprocess.run(command, capture_output=True, text=True)
            seconds = perf_counter() - start
            if result.returncode:
                raise MediaError(f'FFmpeg {name} encoder failed. Check encoder availability and supported output size.')
            metrics = evaluate_video(source, output, name, directory / f'{name}_{bitrate}kbps_metrics', fps, size, pixel_only=True)
            rows.append({'method': name, 'encoder': codec, 'target_kbps': bitrate, 'actual_container_kbps': metrics['candidate_video_kbps'], 'output_bytes': output.stat().st_size, 'encode_seconds': seconds, 'fps': fps, 'width': size[0], 'height': size[1], 'full_frame_psnr_db': metrics['full_frame_psnr_db'], 'full_frame_ssim': metrics['full_frame_ssim'], 'encoder_options': options, 'source_sha256': sha256_file(source)})
    report = {'results': rows, 'unavailable_encoders': unavailable, 'protocol': 'Same source CFR grid, aspect-fit dimensions, no audio; single-pass target bitrate, actual MP4 bytes reported. CPU encode wall time includes startup. Presets recorded, no claim of globally optimal codec tuning.'}
    (directory / 'baselines.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    write_csv(directory / 'baselines.csv', [{k: v for k, v in row.items() if not isinstance(v, list)} for row in rows])
    return report

def blind_pairs(a: Path, b: Path, directory: Path, seed: int=42, trials: int=12) -> dict:
    if trials <= 0 or trials > 1000:
        raise CodecError('Human-study trials must be between 1 and 1000.')
    ia, ib = (probe_video(a), probe_video(b))
    if abs(ia.duration_s - ib.duration_s) > 0.05 or (ia.width, ia.height) != (ib.width, ib.height):
        raise CodecError('Blinded pairs must have matched duration and dimensions.')
    if directory.exists() and any(directory.iterdir()):
        raise CodecError('Choose an empty output directory for a blinded study.')
    directory.mkdir(parents=True, exist_ok=True)
    public = directory / 'stimuli'
    public.mkdir()
    rng = random.Random(seed)
    allocation = []
    rating = []
    for trial in range(trials):
        order = [('method_a', a), ('method_b', b)]
        rng.shuffle(order)
        for slot, (name, path) in zip(('A', 'B'), order):
            filename = f'trial_{trial + 1:03d}_{slot}.mp4'
            shutil.copyfile(path, public / filename)
            allocation.append({'trial': trial + 1, 'slot': slot, 'method': name, 'source_sha256': sha256_file(path)})
        rating.append({'participant_code': '', 'trial': trial + 1, 'identity_preference': '', 'motion_preference': '', 'mouth_naturalness_preference': '', 'expression_preference': '', 'temporal_stability_preference': '', 'overall_preference': ''})
    write_csv(directory / 'private_allocation.csv', allocation)
    write_csv(directory / 'ratings_empty.csv', rating)
    protocol = '# Blinded paired evaluation protocol\n\nNo participant responses or scores have been collected. Keep private_allocation.csv hidden from raters. Method labels and filenames are randomized by trial; recognizable content can still unblind a viewer. Show the same authorized reference and source motion to each rater for identity/motion questions. Collect informed consent, define recruitment and exclusions before the study, and assign random participant codes. Never put names or contact details in rating files.\n\nFor each criterion choose A, B, or tie. Each row is an unfilled trial template. Repeated copies of one clip are not independent experimental samples: use several authorized source clips/identities and analyze preferences with participant and clip dependence respected. Do not calculate MOS from these paired preferences. Do not report a study until real ratings exist. Preview all stimuli and ensure no method watermark discloses allocation.\n'
    (directory / 'protocol.md').write_text(protocol)
    (directory / 'configuration.json').write_text(json.dumps({'seed': seed, 'trials': trials, 'responses_collected': 0}, indent=2) + '\n')
    return {'trials_prepared': trials, 'responses_collected': 0, 'randomization_seed': seed}
