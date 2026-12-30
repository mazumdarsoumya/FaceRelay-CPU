from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter
from PIL import Image

from facerelay_cpu.config import NetworkConfig
from facerelay_cpu.metrics.latency import LatencyAccumulator
from facerelay_cpu.renderer.portrait.config import PortraitConfig, RENDERER_VERSION
from facerelay_cpu.renderer.portrait.playout import PortraitPlayout
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer
from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter
from facerelay_cpu.utils.assets import sha256_file
from facerelay_cpu.utils.environment import environment_info


class PortraitMeasurements:
    def __init__(self) -> None:
        self.latencies: dict[str, LatencyAccumulator] = {}
        self.counts = Counter()

    def add(self, timings: dict, geometry: dict) -> None:
        for key, value in timings.items():
            if key.endswith("_ms"):
                self.latencies.setdefault(key, LatencyAccumulator()).add(value)
        self.counts["frames_rendered"] += 1
        self.counts["geometry_limited_frames"] += int(geometry.get("geometry_scale", 1) < 0.999)

    def summary(self) -> dict:
        timings = {name: latency.summary() for name, latency in self.latencies.items()}
        latency = timings.get("portrait_render_ms", {}).get("mean_ms")
        return {**self.counts, "stage_latencies": timings,
                "portrait_render_fps": 1000/latency if latency else None}


def render_scl(input_path: Path, output_path: Path | None, reference: ReferenceProfile,
               config: PortraitConfig, report_directory: Path,
               network_config: NetworkConfig | None = None, concealment: str = "hold",
               preparation_ms: float = 0) -> dict:
    network_config = network_config or NetworkConfig()
    report_directory.mkdir(parents=True, exist_ok=True)
    measured = PortraitMeasurements()
    writer = None
    start = perf_counter()
    first = last = None
    with PortraitPlayout(input_path, network_config, concealment) as playout:
        renderer = ReferenceRenderer(reference, playout.header.channels, config)
        try:
            if output_path:
                writer = TimestampVideoWriter(output_path, playout.header.fps, reference.size)
            with (report_directory / "frames.csv").open("w", newline="") as stream:
                columns = ["sequence", "timestamp_us", "concealed", "recovered", "decode_ms", "network_ms",
                           "network_delay_ms", "controls_ms", "geometry_ms", "warp_ms", "mouth_ms",
                           "composite_ms", "portrait_render_ms", "video_write_ms", "processing_latency_ms",
                           "mouth_aperture_px", "geometry_scale"]
                csv_writer = csv.DictWriter(stream, fieldnames=columns)
                csv_writer.writeheader()
                for item in playout:
                    if item.decoded.recovered:
                        renderer.reset()
                    image = renderer.render(item.decoded.state)
                    write_start = perf_counter()
                    if writer:
                        writer.submit(image, item.packet.timestamp_us)
                    write_ms = (perf_counter()-write_start)*1000
                    timings = {**renderer.last_timings, "decode_ms": item.decode_ms, "network_ms": item.network_ms,
                               "network_delay_ms": item.network_delay_ms, "video_write_ms": write_ms,
                               "processing_latency_ms": item.decode_ms+item.network_ms+renderer.last_timings["portrait_render_ms"]+write_ms}
                    measured.add(timings, renderer.last_info)
                    csv_writer.writerow({"sequence": item.packet.sequence, "timestamp_us": item.packet.timestamp_us,
                                         "concealed": item.decoded.concealed, "recovered": item.decoded.recovered,
                                         **timings, "mouth_aperture_px": renderer.last_info["mouth_aperture_px"],
                                         "geometry_scale": renderer.last_info["geometry_scale"]})
                    if first is None:
                        first = image
                    last = image
        finally:
            close_start = perf_counter()
            if writer:
                writer.close()
            close_ms = (perf_counter()-close_start)*1000
            renderer.close()
        source = playout.summary()
        channels = [c.name for c in playout.header.channels]
        nominal_fps = playout.header.fps
    elapsed = perf_counter()-start
    summary = {**source, **measured.summary(), "renderer_frames_skipped": 0,
               "renderer_version": RENDERER_VERSION, "configuration": config.to_dict(),
               "network_configuration": network_config.to_dict(), "concealment": concealment,
               "environment": environment_info(), "channels": channels,
               "reference_sha256": reference.metadata["reference_sha256"],
               "reference_geometry_source": reference.metadata["geometry_source"],
               "reference_preparation_ms": preparation_ms, "scl_sha256": sha256_file(input_path),
               "processing_duration_s": elapsed, "effective_portrait_fps": source["frames_decoded"]/elapsed,
               "nominal_fps": nominal_fps, "output_resolution": list(reference.size),
               "video_frames_written": writer.frames if writer else 0,
               "output_duration_s": writer.duration if writer else None,
               "video_finalize_ms": close_ms,
               "output_bytes": output_path.stat().st_size if output_path else 0,
               "video_backend": writer.writer.backend if writer else None,
               "warp_backend": renderer.warper.backend,
               "audio": {"mode": "none", "bytes": 0, "included_in_semantic_bitrate": False},
               "original_source_video_required": False,
               "latency_scope": "CPU processing_latency excludes simulated playout budget and video finalization. Network delay is simulated, not wall-clock transport. Source duration includes the final nominal frame interval; video uses causal hold on the nominal FPS grid."}
    if first is not None:
        Image.fromarray(first).save(report_directory / "first_frame.png")
        Image.fromarray(last).save(report_directory / "last_frame.png")
    (report_directory / "benchmark.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary
