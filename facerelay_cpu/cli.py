import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import logging
from pathlib import Path
import numpy as np

from facerelay_cpu.coding.bitstream import SCLReader
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.experiments.session import run_session
from facerelay_cpu.experiments.sources import synthetic_samples, video_samples
from facerelay_cpu.media.decoding import decode_file, inspect_file
from facerelay_cpu.media.video import VideoSource
from facerelay_cpu.perception.channels import CHANNEL_SETS, select_channels
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
from facerelay_cpu.perception.synthetic import synthetic_sequence
from facerelay_cpu.streaming.packet import PacketType
from facerelay_cpu.streaming.sender import Sender
from facerelay_cpu.utils.assets import obtain_model, sha256_file
from facerelay_cpu.utils.environment import doctor_info
from facerelay_cpu.version import __version__


def add_options(parser: argparse.ArgumentParser, sweep: bool = False, include_renderer: bool = True) -> None:
    def option(name: str, default, **kwargs) -> None:
        if sweep and name in ("quant-bits", "intra-interval", "change-threshold", "entropy", "coding", "smoothing", "concealment", "channel-set", "packet-loss"):
            parser.add_argument("--" + name, nargs="+", default=[default], **kwargs)
        else:
            parser.add_argument("--" + name, default=default, **kwargs)
    option("quant-bits", 6, type=int, choices=range(4, 9))
    option("pose-bits", 7, type=int, choices=range(4, 9))
    option("channel-set", "EXPRESSION_POSE", choices=CHANNEL_SETS, type=str.upper)
    parser.add_argument("--channels", nargs="+", default=[])
    option("intra-interval", 30, type=int)
    option("change-threshold", 1, type=int)
    parser.add_argument("--channel-threshold", action="append", default=[], metavar="NAME=STEPS")
    option("entropy", "huffman", choices=("none", "huffman"))
    option("coding", "delta", choices=("raw", "full", "delta"))
    option("smoothing", "ema", choices=("none", "ema", "one-euro"))
    option("ema-alpha", 0.65, type=float)
    option("one-euro-min-cutoff", 1.0, type=float)
    option("one-euro-beta", 0.03, type=float)
    option("receiver-smoothing", "none", choices=("none", "ema", "one-euro"))
    option("concealment", "hold", choices=("hold", "decay", "velocity"))
    option("fps", 30.0, type=float, help="Synthetic FPS; source video FPS is read from the file.")
    option("packet-loss", 0.0, type=float)
    option("jitter-ms", 0.0, type=float)
    option("delay-ms", 0.0, type=float)
    option("reorder-probability", 0.0, type=float)
    option("burst-loss", 1, type=int)
    option("corruption", 0.0, type=float)
    option("playout-ms", 60.0, type=float)
    option("seed", 42, type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--frames", type=int, default=180, help="Synthetic sequence length.")
    if include_renderer:
        parser.add_argument("--renderer", choices=("avatar", "semantic"), default="avatar")
        parser.add_argument("--no-render", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="facerelay", description="FaceRelay-CPU (formerly SemantiCodec-Lite): CPU-only facial semantic streaming. Author: Soumya Mazumdar.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Inspect environment and run pure-code self-tests.")
    doctor.add_argument("--camera", action="store_true")
    doctor.add_argument("--model", type=Path)
    model = sub.add_parser("model", help="Download or validate the upstream Face Landmarker asset.")
    model.add_argument("--model", type=Path)
    model.add_argument("--sha256")
    demo = sub.add_parser("demo", help="Run the deterministic synthetic end-to-end codec demonstration.")
    add_options(demo)
    demo.add_argument("--output", type=Path, default=Path("outputs"))
    demo.add_argument("--no-video", action="store_true")
    for name in ("encode", "benchmark", "stream", "live"):
        item = sub.add_parser(name)
        if name != "live":
            item.add_argument("input")
        if name == "encode":
            item.add_argument("output", type=Path)
        else:
            item.add_argument("--output", type=Path, default=None if name == "live" else Path("results") / name)
        add_options(item)
        if name in ("stream", "live"):
            item.add_argument("--headless", action="store_true")
            item.add_argument("--record", type=Path, help="Explicitly save facial packets; live mode otherwise stores no session.")
        if name == "live":
            item.add_argument("--camera", type=int, default=0)
        if name == "benchmark":
            item.add_argument("--profile", action="store_true")
    decode = sub.add_parser("decode")
    decode.add_argument("input", type=Path)
    decode.add_argument("output", type=Path)
    decode.add_argument("--renderer", choices=("avatar", "semantic"), default="avatar")
    decode.add_argument("--smoothing", choices=("none", "ema", "one-euro"), default="none")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("input", type=Path)
    inspect.add_argument("--limit", type=int, default=3, help="Printed frame records; the entire file is always validated. -1 prints all.")
    inspect.add_argument("--output", type=Path)
    for name in ("experiment", "compare"):
        item = sub.add_parser(name)
        item.add_argument("input")
        item.add_argument("--output", type=Path, default=Path("results") / name)
        item.add_argument("--plots", action="store_true")
        add_options(item, sweep=name == "experiment")
    plots = sub.add_parser("plots")
    plots.add_argument("input", type=Path)
    plots.add_argument("--output", type=Path, default=Path("results/plots"))
    from facerelay_cpu.renderer.portrait.commands import add_portrait_parser
    add_portrait_parser(sub)
    from facerelay_cpu.evaluation.commands import add_evaluation_parsers
    add_evaluation_parsers(sub)
    from facerelay_cpu.block.commands import add_scl2_parser
    add_scl2_parser(sub)
    return parser


def configurations(args: argparse.Namespace) -> tuple[CodecConfig, NetworkConfig]:
    values = vars(args)
    first = lambda name: values[name][0] if isinstance(values[name], list) else values[name]
    thresholds = {}
    for entry in args.channel_threshold:
        try:
            key, value = entry.split("=", 1)
            thresholds[key] = int(value)
        except ValueError as exc:
            raise CodecError("Use --channel-threshold jawOpen=2 (integer token steps).") from exc
    codec_fields = ("quant_bits", "pose_bits", "channel_set", "intra_interval", "change_threshold", "entropy", "coding", "smoothing", "ema_alpha", "one_euro_min_cutoff", "one_euro_beta", "receiver_smoothing", "concealment", "fps")
    network_fields = ("packet_loss", "jitter_ms", "delay_ms", "reorder_probability", "burst_loss", "corruption", "playout_ms", "seed")
    codec = CodecConfig(**{k: first(k) for k in codec_fields}, custom_channels=tuple(args.channels), channel_thresholds=thresholds)
    network = NetworkConfig(**{k: first(k) for k in network_fields})
    if args.frames <= 0 or (args.max_frames is not None and args.max_frames <= 0):
        raise CodecError("Frame counts must be positive.")
    return codec, network


def brief(summary: dict) -> dict:
    return {"frames": summary["frames"], "duration_s": summary["duration_s"],
            "effective_fps_here": summary["effective_fps"],
            "facial_payload_kbps": summary["rates"]["payload"]["kbps"],
            "facial_packet_kbps": summary["rates"]["packet"]["kbps"],
            "audio_included": False, "quality": {k: v for k, v in summary["quality"].items() if k != "per_channel_mae"},
            "network": summary["network"]}


def verify_synthetic_file(path: Path, config: CodecConfig, frames: int, seed: int) -> dict:
    channels = select_channels(config.channel_set, config.quant_bits, config.pose_bits, config.custom_channels)
    sender = Sender(channels, config)
    decoder = DirectMotionDecoder(channels, replace(config, receiver_smoothing="none"))
    count = 0
    with SCLReader(path) as reader:
        iterator = iter(reader)
        for sequence, state in enumerate(synthetic_sequence(channels, frames, config.fps, seed)):
            encoded = sender.encode(state)
            packet = next(iterator)
            if packet.to_bytes() != encoded.data:
                raise CodecError("Saved synthetic stream differs from deterministic sender bytes.")
            decoded = decoder.step(sequence, state.timestamp_us, packet)
            if config.coding == "raw":
                matched = np.array_equal(decoded.state.values, encoded.reference.values.astype(np.float32).astype(float))
            else:
                matched = np.array_equal(encoded.tokens, decoded.tokens)
            if not matched:
                raise CodecError("Saved .scl reconstruction differs from sender state.")
            count += 1
        if next(iterator).kind != PacketType.END:
            raise CodecError("Synthetic stream missing END.")
    return {"disk_round_trip": "PASS", "bit_exact_reconstructed_tokens": "PASS", "frames": count}


def execute(args: argparse.Namespace) -> dict:
    command = args.command
    if command in ("compare-video", "video-baselines", "blind-study"):
        from facerelay_cpu.evaluation.commands import execute_video_evaluation
        return execute_video_evaluation(args)
    if command == "scl2":
        from facerelay_cpu.block.commands import execute_scl2
        return execute_scl2(args)
    if command == "portrait":
        from facerelay_cpu.renderer.portrait.commands import execute_portrait
        return execute_portrait(args)
    if command == "doctor":
        return doctor_info(args.camera, args.model)
    if command == "model":
        path = obtain_model(args.model, args.sha256)
        return {"model": path.name, "status": "validated", "sha256": sha256_file(path)}
    if command == "decode":
        if args.input.resolve() == args.output.resolve():
            raise CodecError("Input and decoded output must be different files.")
        return decode_file(args.input, args.output, args.renderer, args.smoothing)
    if command == "inspect":
        data = inspect_file(args.input, args.limit)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        return data
    if command == "plots":
        from facerelay_cpu.experiments.plots import plot_experiments
        return {"plots": plot_experiments(args.input, args.output)}
    config, network = configurations(args)
    if command == "encode" and args.input != "synthetic" and Path(args.input).resolve() == args.output.resolve():
        raise CodecError("Input video and encoded output must be different files.")
    if command in ("experiment", "compare"):
        from facerelay_cpu.experiments.runner import run_sweep
        keys = ("quant_bits", "intra_interval", "change_threshold", "entropy", "coding", "smoothing", "concealment", "channel_set", "packet_loss")
        grid = {k: getattr(args, k) for k in keys} if command == "experiment" else {}
        result = run_sweep(args.input, args.output, config, network, grid, args.model, args.frames,
                           args.max_frames, compare=command == "compare", render=not args.no_render)
        if args.plots:
            from facerelay_cpu.experiments.plots import plot_experiments
            result["plots"] = plot_experiments(args.output / "experiments.csv", args.output / "plots")
        return result
    channels = select_channels(config.channel_set, config.quant_bits, config.pose_bits, config.custom_channels)
    if command == "demo":
        import importlib.util
        import shutil
        video_available = importlib.util.find_spec("cv2") is not None or shutil.which("ffmpeg") is not None
        if not video_available and not args.no_video:
            logging.warning("No video writer available; producing .scl, PNG, CSV and JSON. Install the perception extra for MP4 output.")
        summary = run_session(synthetic_samples(channels, args.frames, config.fps, args.seed), channels, config, network,
                              args.output, stream_path=args.output / "demo.scl",
                              video_path=args.output / "demo.mp4" if video_available and not args.no_video else None,
                              render=not args.no_render, renderer=args.renderer)
        verification = verify_synthetic_file(args.output / "demo.scl", config, args.frames, args.seed)
        (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
        return {**brief(summary), "verification": verification, "output": args.output.name}
    with ExitStack() as stack:
        synthetic = command != "live" and args.input == "synthetic"
        source_metadata = {}
        if synthetic:
            samples = synthetic_samples(channels, args.frames, config.fps, args.seed)
        else:
            source = stack.enter_context(VideoSource(args.camera if command == "live" else args.input))
            config = replace(config, fps=source.fps)
            extractor = stack.enter_context(FaceSemanticExtractor(channels, args.model))
            samples = video_samples(source, extractor, args.max_frames, command == "live")
            source_metadata = {"model_sha256": extractor.model_sha256}
            if command != "live":
                source_metadata["video_sha256"] = sha256_file(Path(args.input))
        if command == "encode":
            output = args.output.parent / (args.output.stem + "_report")
            stream_path = args.output
        else:
            output = args.output
            stream_path = getattr(args, "record", None)
            if command == "benchmark":
                stream_path = output / "stream.scl"
        summary = run_session(samples, channels, config, network, output, stream_path=stream_path,
                              render=not args.no_render, display=command in ("live", "stream") and not args.headless,
                              realtime=command in ("live", "stream"),
                              source_kind="synthetic" if synthetic else "camera" if command == "live" else "video",
                              source_metadata=source_metadata, renderer=args.renderer)
        result = brief(summary)
        if getattr(args, "profile", False):
            stages = [(name, value["mean_ms"]) for name, value in summary["latencies"].items() if name not in ("end_to_end", "modeled_end_to_end", "network_delay") and value["mean_ms"] is not None]
            result["profile_descending_mean_ms"] = sorted(stages, key=lambda pair: pair[1], reverse=True)
        return result


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = execute(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        logging.info("Stopped by user.")
        return 130
    except (CodecError, MediaError, OSError) as exc:
        message = str(exc) if not isinstance(exc, OSError) else "File or device access failed. Check the input filename, output permissions, and installed media dependencies."
        logging.error(message)
        return 2
