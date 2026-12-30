import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.comparison import compare_renderers, synthetic_scl
from facerelay_cpu.evaluation.runner import evaluate_video, write_csv
from facerelay_cpu.renderer.portrait.commands import portrait_configuration, prepared_from_args, reference_options, renderer_options

def evaluation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--width', type=int, default=384)
    parser.add_argument('--height', type=int, default=384)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--pixel-only', action='store_true', help='Explicit secondary full-frame pixel evaluation without face perception.')

def add_evaluation_parsers(subparsers) -> None:
    compare = subparsers.add_parser('compare-video', help='Evaluate external candidate videos with the same timestamp/alignment protocol.')
    evaluation_options(compare)
    compare.add_argument('--candidate', type=Path, action='append', required=True)
    compare.add_argument('--name', action='append', required=True)
    compare.add_argument('--output', type=Path, default=Path('results/video_comparison'))
    compare.add_argument('--plots', action='store_true')
    compare.add_argument('--comparison-video', action='store_true')
    conventional = subparsers.add_parser('video-baselines', help='Optional FFmpeg H.264/HEVC/AV1 controlled CPU baselines.')
    conventional.add_argument('input', type=Path)
    conventional.add_argument('--output', type=Path, default=Path('results/video_baselines'))
    conventional.add_argument('--bitrates', type=int, nargs='+', default=[32, 64, 128])
    conventional.add_argument('--fps', type=float, default=30)
    conventional.add_argument('--width', type=int, default=384)
    conventional.add_argument('--height', type=int, default=384)
    blind = subparsers.add_parser('blind-study', help='Prepare randomized paired clips and empty rating sheets; no human scores generated.')
    blind.add_argument('--a', type=Path, required=True)
    blind.add_argument('--b', type=Path, required=True)
    blind.add_argument('--output', type=Path, default=Path('results/blind_study'))
    blind.add_argument('--seed', type=int, default=42)
    blind.add_argument('--trials', type=int, default=12)

def add_portrait_evaluation(commands) -> None:
    compare = commands.add_parser('compare', help='Render one SCL through frozen V2.1 and V2.2; optionally run ablations/loss sweeps.')
    compare.add_argument('input', help='Existing .scl, video, or explicitly synthetic.')
    compare.add_argument('--output', type=Path, default=Path('results/v2_2_comparison'))
    compare.add_argument('--source', type=Path, help='Optional original source for evaluation only; never passed to a renderer.')
    reference_options(compare)
    renderer_options(compare)
    compare.add_argument('--frames', type=int, default=180)
    compare.add_argument('--max-frames', type=int)
    compare.add_argument('--fps', type=float, default=30)
    compare.add_argument('--seed', type=int, default=42)
    compare.add_argument('--quant-bits', type=int, choices=range(4, 9), default=6)
    compare.add_argument('--intra-interval', type=int, default=30)
    compare.add_argument('--loss', type=float, nargs='+', default=[0])
    compare.add_argument('--jitter-ms', type=float, default=0)
    compare.add_argument('--reorder-probability', type=float, default=0)
    compare.add_argument('--burst-loss', type=int, default=1)
    compare.add_argument('--concealment', choices=('hold', 'decay', 'velocity'), default='hold')
    compare.add_argument('--ablations', action='store_true')
    compare.add_argument('--plots', action='store_true')
    compare.add_argument('--profile-repeats', type=int, default=0, help='Optional alternating-order CPU renderer profile, 1 to 10 repetitions.')
    compare.add_argument('--no-video', action='store_true')
    compare.add_argument('--evaluate', action='store_true')
    evaluate = commands.add_parser('evaluate', help='MediaPipe/aligned pixel evaluation; source is evaluation-only.')
    evaluation_options(evaluate)
    evaluate.add_argument('--reconstructed', type=Path, required=True)
    evaluate.add_argument('--output', type=Path, default=Path('results/portrait_evaluation'))

def execute_video_evaluation(args: argparse.Namespace) -> dict:
    if args.command == 'video-baselines':
        from facerelay_cpu.evaluation.baselines import conventional_baselines
        return conventional_baselines(args.input, args.output, args.bitrates, args.fps, (args.width, args.height))
    if args.command == 'blind-study':
        from facerelay_cpu.evaluation.baselines import blind_pairs
        return blind_pairs(args.a, args.b, args.output, args.seed, args.trials)
    if len(args.candidate) != len(args.name) or len(set(args.name)) != len(args.name):
        raise CodecError('Supply one distinct --name for each --candidate, in the same order.')
    summaries = []
    for index, (candidate, name) in enumerate(zip(args.candidate, args.name)):
        summaries.append(evaluate_video(args.source, candidate, name, args.output / f'candidate_{index + 1:02d}', args.fps, (args.width, args.height), args.max_frames, args.model, args.pixel_only))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps({'results': summaries}, indent=2, allow_nan=False) + '\n')
    write_csv(args.output / 'metrics.csv', [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in summaries])
    if args.comparison_video:
        from facerelay_cpu.evaluation.qualitative import comparison_video
        comparison_video([args.source, *args.candidate], ['SOURCE', *args.name], args.output / 'comparison.mp4', args.fps, (args.width, args.height), args.max_frames)
    if args.plots:
        from facerelay_cpu.evaluation.plots import plot_video_evaluation
        plot_video_evaluation(args.output)
    return {'results': summaries}

def execute_portrait_evaluation(args: argparse.Namespace) -> dict:
    if args.portrait_command == 'evaluate':
        return evaluate_video(args.source, args.reconstructed, 'FaceRelay-CPU portrait', args.output, args.fps, (args.width, args.height), args.max_frames, args.model, args.pixel_only)
    inputs = [getattr(args, key, None) for key in ('input', 'source', 'reference', 'reference_profile', 'model')]
    output_root = args.output.resolve()
    if any((Path(value).resolve().is_relative_to(output_root) for value in inputs if value is not None and value != 'synthetic')):
        raise CodecError('Choose a comparison output directory separate from the input stream, source, reference, profile, and model.')
    if not args.loss or len(set(args.loss)) != len(args.loss):
        raise CodecError('Use distinct packet-loss probabilities for a comparison sweep.')
    if not 0 <= args.profile_repeats <= 10:
        raise CodecError('CPU profile repetitions must be between 0 and 10.')
    for loss in args.loss:
        NetworkConfig(packet_loss=loss, jitter_ms=args.jitter_ms, reorder_probability=args.reorder_probability, burst_loss=args.burst_loss)
    config = portrait_configuration(args)
    reference = prepared_from_args(args, config)
    args.output.mkdir(parents=True, exist_ok=True)
    encoding = None
    source = args.source
    if args.input == 'synthetic':
        path = args.output / 'motion.scl'
        encoding = synthetic_scl(path, args.frames, args.fps, args.seed, args.quant_bits, args.intra_interval)
    elif Path(args.input).suffix.lower() == '.scl':
        path = Path(args.input)
    else:
        if args.fixture is not None:
            raise CodecError("Real-source comparison requires the sender's own --reference or --reference-profile. Fictional fixtures are only for explicit synthetic comparison.")
        from facerelay_cpu.experiments.session import run_session
        from facerelay_cpu.experiments.sources import video_samples
        from facerelay_cpu.media.video import VideoSource
        from facerelay_cpu.perception.channels import select_channels
        from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
        path = args.output / 'motion.scl'
        source = Path(args.input)
        with ExitStack() as stack:
            video = stack.enter_context(VideoSource(args.input))
            codec = CodecConfig(fps=video.fps, quant_bits=args.quant_bits, intra_interval=args.intra_interval)
            channels = select_channels(codec.channel_set, codec.quant_bits, codec.pose_bits)
            extractor = stack.enter_context(FaceSemanticExtractor(channels, args.model))
            encoding = run_session(video_samples(video, extractor, args.max_frames), channels, codec, NetworkConfig(), args.output / 'encoding', stream_path=path, render=False, source_kind='video')
    if args.max_frames is not None and Path(args.input).suffix.lower() == '.scl':
        from facerelay_cpu.evaluation.comparison import prefix_scl
        path = prefix_scl(path, args.output / 'comparison_prefix.scl', args.max_frames)
    if args.evaluate and (source is None or args.no_video):
        raise CodecError('--evaluate requires the original source for evaluation and video outputs. For an existing SCL provide --source; the renderer still receives only decoded states.')
    summaries = []
    robustness = []
    for index, loss in enumerate(args.loss):
        network = NetworkConfig(packet_loss=loss, jitter_ms=args.jitter_ms, reorder_probability=args.reorder_probability, burst_loss=args.burst_loss, seed=args.seed)
        output = args.output if index == 0 else args.output / f'loss_{loss:.4f}'
        report = compare_renderers(path, reference.profile, config, output, network, args.ablations, not args.no_video, reference.preparation_ms, encoding, args.concealment)
        summaries.append(report)
        robustness.extend(report['results'])
        if not args.no_video:
            from facerelay_cpu.evaluation.qualitative import comparison_video
            from facerelay_cpu.coding.bitstream import SCLReader
            with SCLReader(path) as reader:
                fps = reader.header.fps
            evaluation_frames = round(report['rates']['duration_s'] * fps)
            inputs = [output / 'videos' / (name + '.mp4') for name in ('V2.1', 'V2.2')]
            names = ['V2.1', 'V2.2']
            if source:
                inputs.insert(0, source)
                names.insert(0, 'SOURCE / EVALUATION ONLY')
            comparison_video(inputs, names, output / 'videos' / 'comparison.mp4', fps, reference.profile.size, evaluation_frames)
            if args.evaluate:
                for name in ('V2.1', 'V2.2'):
                    evaluate_video(source, output / 'videos' / (name + '.mp4'), name, output / 'evaluation' / name, fps, reference.profile.size, evaluation_frames, args.model)
        if args.plots:
            from facerelay_cpu.evaluation.plots import plot_comparison
            plot_comparison(output)
    if args.profile_repeats:
        from facerelay_cpu.evaluation.profiling import profile_cpu
        profile_cpu(path, reference.profile, config, args.output, args.profile_repeats)
        if args.plots:
            from facerelay_cpu.evaluation.plots import plot_cpu_profile
            plot_cpu_profile(args.output)
    write_csv(args.output / 'robustness.csv', [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in robustness])
    if args.plots and len(args.loss) > 1:
        from facerelay_cpu.evaluation.plots import plot_robustness
        plot_robustness(args.output, robustness)
    return {'comparisons': len(summaries), 'same_scl_sha256': summaries[0]['scl_sha256'], 'results': robustness, 'face_fidelity_evaluated': bool(args.evaluate), 'reference_substitution': False}
