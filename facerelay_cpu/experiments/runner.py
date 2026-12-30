from contextlib import ExitStack
from dataclasses import replace
import csv
import itertools
import json
from pathlib import Path
from typing import Iterator

from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.experiments.session import run_session
from facerelay_cpu.experiments.sources import cached_samples, save_semantic_cache, synthetic_samples, video_samples
from facerelay_cpu.media.video import VideoSource
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
from facerelay_cpu.utils.assets import sha256_file


def prepare_source(input_name: str, output: Path, config: CodecConfig, model: Path | None,
                   frames: int, seed: int, maximum_frames: int | None) -> tuple:
    output.mkdir(parents=True, exist_ok=True)
    full_channels = select_channels("FULL", 8, 8)
    path = output / "semantic_source.bin"
    source_metadata = {}
    with ExitStack() as stack:
        if input_name == "synthetic":
            samples = synthetic_samples(full_channels, frames, config.fps, seed)
            fps = config.fps
        else:
            video = stack.enter_context(VideoSource(input_name))
            extractor = stack.enter_context(FaceSemanticExtractor(full_channels, model))
            samples = video_samples(video, extractor, maximum_frames)
            fps = video.fps
            source_metadata = {"video_sha256": sha256_file(Path(input_name)), "model_sha256": extractor.model_sha256}
        metadata = save_semantic_cache(path, samples, full_channels, fps)
        if input_name != "synthetic":
            source_metadata["actual_blendshape_names"] = list(extractor.actual_blendshape_names)
    if not metadata["frames"]:
        raise CodecError("Experiment input produced no semantic frames.")
    source_metadata["cache_sha256"] = sha256_file(path)
    return path, metadata, source_metadata


def flatten_summary(summary: dict, run_id: str) -> dict:
    config = summary["configuration"]
    network = summary["network_configuration"]
    result = {"run_id": run_id, "source_kind": summary["source_kind"], "frames": summary["frames"],
              "duration_s": summary["duration_s"], "effective_fps": summary["effective_fps"],
              **{k: config[k] for k in ("quant_bits", "pose_bits", "channel_set", "intra_interval", "change_threshold", "entropy", "coding", "smoothing", "concealment", "fps")},
              **network}
    for name, rate in summary["rates"].items():
        result[name + "_kbps"] = rate["kbps"]
        result[name + "_bytes"] = rate["bytes"]
    for name, value in summary["quality"].items():
        if not isinstance(value, dict):
            result[name] = value
    result["resynchronization_ms"] = summary["network"]["resynchronization"]["mean_ms"]
    result["recovered_frames"] = summary["network"]["recovered_frames"]
    result["concealed_frames"] = summary["network"]["concealed_frames"]
    result["unrecovered_at_end"] = summary["network"]["unrecovered_at_end"]
    result["measured_drop_fraction"] = summary["network"]["measured_drop_fraction"]
    for name, latency in summary["latencies"].items():
        result[name + "_mean_ms"] = latency["mean_ms"]
    return result


def run_sweep(input_name: str, output: Path, base: CodecConfig, network: NetworkConfig,
              grid: dict[str, list], model: Path | None = None, frames: int = 180,
              maximum_frames: int | None = None, compare: bool = False,
              render: bool = False) -> dict:
    path, metadata, source_metadata = prepare_source(input_name, output, base, model, frames, network.seed, maximum_frames)
    base = replace(base, fps=metadata["fps"])
    if compare:
        configurations = [
            ("RAW_FLOAT_SEMANTICS", replace(base, coding="raw", entropy="none"), network),
            ("QUANTIZED_FULL_STATE", replace(base, coding="full", entropy="none"), network),
            ("QUANTIZED_DELTA", replace(base, coding="delta", entropy="none"), network),
            ("SEMANTICODEC_LITE", replace(base, coding="delta", entropy="huffman"), network),
        ]
    else:
        def configurations_iterator() -> Iterator[tuple]:
            for index, values in enumerate(itertools.product(*(grid[k] for k in grid))):
                parameters = dict(zip(grid, values))
                loss = parameters.pop("packet_loss", network.packet_loss)
                yield f"run_{index:05d}", replace(base, **parameters), replace(network, packet_loss=loss)
        configurations = configurations_iterator()
    manifest = {"input_kind": "synthetic" if input_name == "synthetic" else "video",
                "source": source_metadata, "configuration": base.to_dict(),
                "network_configuration": network.to_dict(), "grid": grid,
                "comparison": compare, "semantic_cache": path.name,
                "perception_policy": "Extract once, replay identical cached float32 states for every configuration.",
                "runs": []}
    rows = []
    with (output / "experiments.csv").open("w", newline="") as stream:
        writer = None
        for run_id, config, network_config in configurations:
            channels = select_channels(config.channel_set, config.quant_bits, config.pose_bits, config.custom_channels)
            run_output = output / run_id
            summary = run_session(cached_samples(path, metadata["channels"], channels), channels,
                                  config, network_config, run_output,
                                  stream_path=run_output / "stream.scl", render=render,
                                  source_kind=manifest["input_kind"], source_metadata=source_metadata)
            row = flatten_summary(summary, run_id)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            manifest["runs"].append({"run_id": run_id, "configuration": config.to_dict(), "network_configuration": network_config.to_dict()})
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (output / "experiments.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return {"runs": len(rows), "output": output.name, "csv": "experiments.csv", "manifest": "manifest.json"}
