import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from PIL import Image

from facerelay_cpu.config import NetworkConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.experiments.session import run_session
from facerelay_cpu.experiments.sources import synthetic_samples, video_samples
from facerelay_cpu.media.video import VideoSource
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
from facerelay_cpu.renderer.portrait.benchmark import render_scl
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.prepare import PreparedReference, prepare_reference
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.session import PortraitSink
from facerelay_cpu.utils.assets import sha256_file


def renderer_options(parser: argparse.ArgumentParser, model_option: bool = True) -> None:
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--portrait-smoothing", choices=("none", "ema", "one-euro"), default="ema")
    parser.add_argument("--portrait-alpha", type=float, default=.72)
    parser.add_argument("--yaw-limit", type=float, default=15)
    parser.add_argument("--pitch-limit", type=float, default=12)
    parser.add_argument("--roll-limit", type=float, default=15)
    parser.add_argument("--expression-gain", type=float, default=.85)
    parser.add_argument("--velocity-limit", type=float, default=12)
    parser.add_argument("--background", choices=("reference", "solid", "blur"), default="reference")
    parser.add_argument("--warp-backend", choices=("auto", "numpy", "opencv"), default="auto")
    parser.add_argument("--framing", choices=("face", "contain"), default="face")
    parser.add_argument("--absolute-expressions", action="store_true", help="Disable reference-relative expression preprocessing for a controlled ablation.")
    parser.add_argument("--jaw-gain", type=float, default=1.5)
    parser.add_argument("--mouth-gain", type=float, default=1.0)
    parser.add_argument("--smile-gain", type=float, default=1.0)
    parser.add_argument("--blink-gain", type=float, default=1.0)
    parser.add_argument("--blink-response", type=float, default=1.6)
    parser.add_argument("--brow-gain", type=float, default=1.0)
    parser.add_argument("--pose-gain", type=float, default=1.0)
    parser.add_argument("--uniform-filter", action="store_true")
    parser.add_argument("--cache-dir", type=Path, help="Explicit opt-in private reference cache for this authorized session/user; default is memory only.")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    if model_option:
        parser.add_argument("--model", type=Path)


def reference_options(parser: argparse.ArgumentParser, required: bool = True, capture: bool = False) -> None:
    source = parser.add_mutually_exclusive_group(required=required)
    if capture:
        source.add_argument("--capture-reference", action="store_true", help="Capture your own portrait from the webcam (the live default).")
    source.add_argument("--reference", type=Path)
    source.add_argument("--reference-profile", type=Path)
    source.add_argument("--fixture", type=int, choices=(0, 1), help=argparse.SUPPRESS if capture else "Explicit fictional test reference with manual geometry; no face perception.")


def network_options(parser: argparse.ArgumentParser) -> None:
    for name, default, kind in (("packet-loss", 0, float), ("jitter-ms", 0, float), ("delay-ms", 0, float),
                                ("reorder-probability", 0, float), ("corruption", 0, float),
                                ("playout-ms", 60, float), ("burst-loss", 1, int), ("seed", 42, int)):
        parser.add_argument("--"+name, type=kind, default=default)
    parser.add_argument("--concealment", choices=("hold", "decay", "velocity"), default="hold")


def add_portrait_parser(subparsers) -> None:
    from facerelay_cpu.cli import add_options
    parser = subparsers.add_parser("portrait", help="CPU reference-conditioned rendering from decoded facial semantics.")
    commands = parser.add_subparsers(dest="portrait_command", required=True)
    from facerelay_cpu.evaluation.commands import add_portrait_evaluation
    add_portrait_evaluation(commands)
    prepare = commands.add_parser("prepare", help="Preprocess a reference photograph; no training.")
    prepare.add_argument("reference", type=Path, nargs="?")
    prepare.add_argument("--fixture", type=int, choices=(0, 1))
    prepare.add_argument("--output", type=Path, help="Also save a reusable .npz reference profile.")
    renderer_options(prepare)
    for name in ("render", "benchmark"):
        item = commands.add_parser(name)
        item.add_argument("input", type=Path)
        if name == "render":
            item.add_argument("output", type=Path)
            item.add_argument("--report", type=Path)
        else:
            item.add_argument("--output", type=Path, default=Path("results/portrait"))
            item.add_argument("--no-video", action="store_true")
        item.add_argument("--profile", action="store_true", help="List measured CPU stages in descending latency order.")
        reference_options(item)
        renderer_options(item)
        network_options(item)
    for name in ("demo", "retarget", "live", "stream"):
        item = commands.add_parser(name)
        if name in ("retarget", "stream"):
            item.add_argument("input")
        if name == "retarget":
            item.add_argument("output", type=Path)
            item.add_argument("--report", type=Path)
            item.add_argument("--audio", choices=("none",), default="none", help="V2 outputs silent video. Audio must be supplied/muxed separately.")
        elif name == "demo":
            item.add_argument("--output", type=Path, default=Path("outputs/portrait_demo"))
            item.add_argument("--no-video", action="store_true")
        else:
            item.add_argument("--output", type=Path, help="Explicitly record a portrait video.")
            item.add_argument("--report", type=Path, help="Explicitly store local measurement reports.")
            item.add_argument("--headless", action="store_true")
        item.add_argument("--save-scl", type=Path, help="Explicitly retain sender semantic packets.")
        item.add_argument("--profile", action="store_true")
        if name == "live":
            item.add_argument("--camera", type=int, default=0)
            item.add_argument("--save-reference", type=Path, help="Explicitly save the captured portrait and a companion .npz profile; otherwise keep both in memory.")
        add_options(item, include_renderer=False)
        reference_options(item, required=name not in ("demo", "live"), capture=name == "live")
        renderer_options(item, model_option=False)


def portrait_configuration(args: argparse.Namespace) -> PortraitConfig:
    return PortraitConfig(width=args.width, height=args.height, smoothing=args.portrait_smoothing,
                          alpha=args.portrait_alpha, yaw_limit=args.yaw_limit, pitch_limit=args.pitch_limit,
                          roll_limit=args.roll_limit, expression_gain=args.expression_gain,
                          velocity_limit=args.velocity_limit, background=args.background, backend=args.warp_backend,
                          framing=args.framing, reference_relative=not args.absolute_expressions,
                          jaw_gain=args.jaw_gain, mouth_gain=args.mouth_gain, smile_gain=args.smile_gain,
                          blink_gain=args.blink_gain, blink_response=args.blink_response, brow_gain=args.brow_gain, pose_gain=args.pose_gain,
                          group_filtering=not args.uniform_filter)


def prepared_from_args(args: argparse.Namespace, config: PortraitConfig) -> PreparedReference:
    start = perf_counter()
    if getattr(args, "reference_profile", None):
        profile = ReferenceProfile.load(args.reference_profile)
        if profile.size != (config.width, config.height):
            raise CodecError("Profile resolution differs. Set --width and --height to its prepared size or prepare again.")
        return PreparedReference(profile, True, args.reference_profile, (perf_counter()-start)*1000)
    if getattr(args, "fixture", None) is not None or (args.portrait_command == "demo" and not args.reference):
        if getattr(args, "reference", None):
            raise CodecError("Choose a reference image or an explicit fictional fixture, not both.")
        profile = fixture_profile(config, args.fixture or 0)
        return PreparedReference(profile, False, None, (perf_counter()-start)*1000)
    if not getattr(args, "reference", None):
        raise CodecError("Supply your own reference photograph. For a one-time webcam capture, run portrait live --capture-reference.")
    return prepare_reference(args.reference, config, args.model, args.cache_dir,
                             use_cache=bool(args.cache_dir) and not args.no_cache, refresh=args.refresh_cache)


def protect_inputs(args: argparse.Namespace) -> None:
    sources = [getattr(args, name, None) for name in ("input", "reference", "reference_profile", "model")]
    destinations = [getattr(args, name, None) for name in ("output", "save_scl", "save_reference")]
    saved_reference = getattr(args, "save_reference", None)
    if saved_reference:
        destinations.append(saved_reference.with_suffix(".npz"))
    inputs = {Path(p).resolve() for p in sources if p is not None and p != "synthetic"}
    outputs = [Path(p).resolve() for p in destinations if p is not None]
    if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
        raise CodecError("Source, reference, profile, output video, and saved .scl must be different files.")


def execute_portrait(args: argparse.Namespace) -> dict:
    from facerelay_cpu.cli import configurations, verify_synthetic_file
    if args.portrait_command in ("compare", "evaluate"):
        from facerelay_cpu.evaluation.commands import execute_portrait_evaluation
        return execute_portrait_evaluation(args)
    protect_inputs(args)
    if args.portrait_command == "live" and getattr(args, "fixture", None) is not None:
        raise CodecError("Live mode must use your own appearance. Remove --fixture to capture your webcam portrait, or supply --reference with your own image.")
    if args.portrait_command in ("stream", "retarget") and args.input != "synthetic" and getattr(args, "fixture", None) is not None:
        raise CodecError("For user video, supply --reference with the sender's own image. Fixtures are restricted to explicit synthetic tests.")
    portrait_config = portrait_configuration(args)
    capture = args.portrait_command == "live" and not any(
        (getattr(args, "reference", None), getattr(args, "reference_profile", None),
         getattr(args, "fixture", None) is not None))
    if capture and args.headless:
        raise CodecError("Webcam reference capture needs a local preview. Remove --headless, or supply --reference / --reference-profile.")
    if getattr(args, "save_reference", None) and not capture:
        raise CodecError("--save-reference applies to webcam reference capture. Omit --reference / --fixture to capture yourself.")
    prepared = None if capture else prepared_from_args(args, portrait_config)
    reference = prepared.profile if prepared else None
    command = args.portrait_command
    if command == "prepare":
        if args.output:
            reference.save(args.output)
        return {**prepared.report(), "saved_profile": args.output.name if args.output else None}
    if command in ("render", "benchmark"):
        network = NetworkConfig(**{name: getattr(args, name) for name in
                    ("packet_loss", "jitter_ms", "delay_ms", "reorder_probability", "corruption", "playout_ms", "burst_loss", "seed")})
        report = args.report or args.output.parent/(args.output.stem+"_report") if command == "render" else args.output
        video = args.output if command == "render" else None if args.no_video else report/"portrait.mp4"
        summary = render_scl(args.input, video, reference, portrait_config, report,
                             network, args.concealment, prepared.preparation_ms)
    else:
        codec, network = configurations(args)
        channels = select_channels(codec.channel_set, codec.quant_bits, codec.pose_bits, codec.custom_channels)
        with ExitStack() as stack:
            synthetic = command == "demo" or (command != "live" and args.input == "synthetic")
            source_metadata = {}
            if synthetic:
                samples = synthetic_samples(channels, args.frames, codec.fps, args.seed)
            else:
                source = stack.enter_context(VideoSource(args.camera if command == "live" else args.input))
                codec = replace(codec, fps=source.fps)
                if capture:
                    from facerelay_cpu.renderer.portrait.capture import capture_reference
                    prepared = capture_reference(source, portrait_config, args.model, args.save_reference)
                    reference = prepared.profile
                extractor = stack.enter_context(FaceSemanticExtractor(channels, args.model))
                samples = video_samples(source, extractor, args.max_frames, command == "live")
                source_metadata = {"model_sha256": extractor.model_sha256}
                if command != "live":
                    source_metadata["video_sha256"] = sha256_file(Path(args.input))
            report = args.output if command == "demo" else getattr(args, "report", None)
            if command == "retarget" and report is None:
                report = args.output.parent/(args.output.stem+"_report")
            video = (None if args.no_video else args.output/"portrait.mp4") if command == "demo" else args.output
            scl = args.save_scl or (args.output/"motion.scl" if command == "demo" else None)
            live = command in ("live", "stream")
            sink = stack.enter_context(PortraitSink(reference, channels, portrait_config, codec.fps,
                                                    video, live and not args.headless, asynchronous=live))
            processing_start = perf_counter()
            core = run_session(samples, channels, codec, network, report, stream_path=scl,
                               render=False, display=False, realtime=live,
                               source_kind="synthetic" if synthetic else "camera" if command == "live" else "video",
                               source_metadata=source_metadata, frame_callback=sink)
            sink.close()
            processing_duration = perf_counter()-processing_start
            perception_mean = core["latencies"]["mediapipe"]["mean_ms"]
            summary = {**sink.summary(), "semantic_pipeline": core,
                       "reference_preparation_ms": prepared.preparation_ms,
                       "reference_sha256": reference.metadata["reference_sha256"],
                       "reference_geometry_source": reference.metadata["geometry_source"],
                       "reference_appearance_source": reference.metadata.get("appearance_source", "supplied_reference"),
                       "reference_initialization_bytes": reference.metadata.get("initialization_bytes"),
                       "reference_initialization_scope": "Separate receiver appearance; local in-memory handoff, not a physical network transfer. Excluded from facial-motion kbps.",
                       "processing_duration_s": processing_duration,
                       "effective_portrait_fps": sink.summary().get("frames_rendered", 0)/processing_duration,
                       "semantic_extraction_fps": 1000/perception_mean if perception_mean else None,
                       "source_semantic_kbps": core["rates"]["payload"]["kbps"],
                       "packet_kbps": core["rates"]["packet"]["kbps"],
                       "source_pixels_used_by_portrait_renderer": False,
                       "audio": {"mode": "none", "bytes": 0, "included_in_semantic_bitrate": False}}
            if synthetic and scl:
                summary["semantic_verification"] = verify_synthetic_file(scl, codec, args.frames, args.seed)
            if command == "demo":
                Image.fromarray(reference.texture).save(args.output/"reference.jpg")
                reference.save(args.output/"reference.npz")
                summary["disk_portrait_verification"] = render_scl(scl, None if args.no_video else args.output/"from_scl.mp4", reference,
                    portrait_config, args.output/"from_scl_report", network, codec.concealment)
            if report:
                if sink.first_frame is not None:
                    Image.fromarray(sink.first_frame).save(report/"portrait_first.png")
                    Image.fromarray(sink.latest_frame).save(report/"portrait_last.png")
                (report/"portrait_benchmark.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    if args.profile:
        summary["profile_descending_mean_ms"] = sorted(
            [(name, value["mean_ms"]) for name, value in summary.get("stage_latencies", {}).items()
             if name in ("controls_ms", "geometry_ms", "warp_ms", "mouth_ms", "composite_ms", "video_write_ms", "decode_ms") and value["mean_ms"] is not None],
            key=lambda item: item[1], reverse=True)
    return summary
