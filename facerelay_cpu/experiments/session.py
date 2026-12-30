from collections import Counter, deque
from contextlib import ExitStack
import csv
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns, sleep
from typing import Callable, Iterable
from PIL import Image

from facerelay_cpu.coding.bitstream import SCLWriter, StreamHeader
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.decoder.direct import DecodedFrame, DirectMotionDecoder
from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.experiments.sources import Sample
from facerelay_cpu.media.video import VideoWriter, require_cv2
from facerelay_cpu.metrics.bitrate import byte_rates
from facerelay_cpu.metrics.latency import LatencyAccumulator
from facerelay_cpu.metrics.reconstruction import ReconstructionMetrics
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.renderer.dashboard import Dashboard
from facerelay_cpu.streaming.channel import NetworkSimulator
from facerelay_cpu.streaming.jitter_buffer import JitterBuffer
from facerelay_cpu.streaming.sender import EncodedFrame, Sender
from facerelay_cpu.utils.environment import environment_info
from facerelay_cpu.version import __version__


FRAME_COLUMNS = ["sequence", "timestamp_us", "detected", "packet_type", "packet_bytes", "payload_bytes",
                 "raw_bytes", "quantized_bytes", "temporal_bytes", "changed_channels", "entropy_used",
                 "mediapipe_ms", "encode_ms", "entropy_ms", "packetization_ms", "decode_ms", "render_ms",
                 "network_delay_ms", "playout_ms", "end_to_end_ms", "modeled_end_to_end_ms", "network_admitted", "received", "concealed", "recovered",
                 "recovery_ms", "normalized_mae", "codec_normalized_mae"]


def run_session(samples: Iterable[Sample], channels: tuple[Channel, ...], config: CodecConfig,
                network_config: NetworkConfig, output: Path | None,
                stream_path: Path | None = None, video_path: Path | None = None,
                render: bool = True, display: bool = False, realtime: bool = False,
                source_kind: str = "synthetic", source_metadata: dict | None = None,
                renderer: str = "avatar",
                frame_callback: Callable[[Sample, EncodedFrame, DecodedFrame, dict], tuple[float, bool]] | None = None) -> dict:
    if math.ceil(network_config.playout_ms * config.fps / 1000) + 2 >= network_config.capacity:
        raise CodecError("Playout delay exceeds the bounded queue capacity; reduce --playout-ms.")
    if display and sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise MediaError("A display is unavailable. Use --headless for streaming, or run locally for a webcam window.")
    sender = Sender(channels, config)
    receiver = DirectMotionDecoder(channels, config)
    network = NetworkSimulator(network_config, config.fps)
    jitter = JitterBuffer(network_config.capacity)
    metrics = ReconstructionMetrics(channels)
    dashboard = Dashboard(channels, renderer) if render or display or video_path else None
    header = StreamHeader(channels, config.fps, {"codec_version": __version__, "source_kind": source_kind,
                          "audio": "excluded", "entropy": config.entropy, "coding": config.coding,
                          "intra_interval": str(config.intra_interval), "smoothing": config.smoothing})
    latency_names = ["mediapipe", "encode", "entropy", "packetization", "decode", "render", "network_delay", "end_to_end", "modeled_end_to_end"]
    latencies = {name: LatencyAccumulator() for name in latency_names}
    recovery_latency = LatencyAccumulator()
    totals = Counter()
    kind_counts = Counter()
    kind_sizes = Counter()
    pending = deque()
    stopped = False
    first_timestamp = last_timestamp = None
    started = perf_counter()
    first_image = None
    final_image = None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    cv2 = require_cv2() if display else None

    with ExitStack() as stack:
        stream_writer = stack.enter_context(SCLWriter(stream_path, header)) if stream_path else None
        video_writer = stack.enter_context(VideoWriter(video_path, config.fps, (960, 760))) if video_path else None
        csv_stream = stack.enter_context((output / "frames.csv").open("w", newline="")) if output else None
        csv_writer = csv.DictWriter(csv_stream, fieldnames=FRAME_COLUMNS) if csv_stream else None
        if csv_writer:
            csv_writer.writeheader()

        def play(item: tuple, deadline: int) -> None:
            nonlocal stopped, first_image, final_image
            sample, encoded, sent_ok = item
            for delivery in network.poll(deadline):
                jitter.push(delivery)
            buffered = jitter.pop(encoded.packet.sequence)
            packet = buffered.packet if buffered else None
            start_decode = perf_counter_ns()
            decoded = receiver.step(encoded.packet.sequence, sample.state.timestamp_us, packet)
            decode_ms = (perf_counter_ns() - start_decode) / 1e6
            quality = metrics.update(sample.state, encoded.reference, decoded.state)
            net_ms = (buffered.arrival_us - buffered.sent_us) / 1000 if buffered else None
            totals["frames"] += 1
            totals["detected_frames"] += int(sample.state.detected)
            totals["concealed_frames"] += int(decoded.concealed)
            totals["recovered_frames"] += int(decoded.recovered)
            totals["received_packets"] += int(buffered is not None)
            totals["changed_channels"] += encoded.changed_channels
            if decoded.recovered:
                recovery_latency.add(decoded.recovery_ms)
                totals["recovery_normalized_error_sum"] += quality["codec_normalized_mae"]
            for name, value in (("raw", encoded.raw_bytes), ("quantized", encoded.quantized_bytes),
                                ("temporal", encoded.temporal_bytes), ("payload", len(encoded.packet.payload)),
                                ("packet", len(encoded.data))):
                totals[name + "_bytes"] += value
            totals["entropy_packets"] += int(encoded.packet.compressed)
            kind_counts[encoded.packet.kind.name] += 1
            kind_sizes[encoded.packet.kind.name] += len(encoded.data)
            duration = max((sample.state.timestamp_us - first_timestamp) / 1e6 + 1 / config.fps, 1 / config.fps)
            stage_sum = (sample.perception_ms or 0) + encoded.encode_ms + encoded.entropy_ms + encoded.packetization_ms + decode_ms
            render_ms = 0.0
            completed_ns = perf_counter_ns()
            if frame_callback is not None:
                callback_stats = {"frames": totals["frames"], "process_fps": totals["frames"] / max(perf_counter()-started, 1e-9),
                                  "mediapipe_ms": sample.perception_ms, "decode_ms": decode_ms,
                                  "packet_bytes": len(encoded.data), "packet_type": encoded.packet.kind.name,
                                  "payload_kbps": totals["payload_bytes"]*8/duration/1000,
                                  "packet_kbps": totals["packet_bytes"]*8/duration/1000,
                                  "network_delay_ms": net_ms, "loss": network.lost,
                                  "late": jitter.late, "corrupt": jitter.corrupt,
                                  "quant_bits": config.quant_bits, "pose_bits": config.pose_bits,
                                  "intra_interval": config.intra_interval, "playout_ms": network_config.playout_ms,
                                  "synchronized": decoded.synchronized}
                render_ms, keep_running = frame_callback(sample, encoded, decoded, callback_stats)
                stopped = stopped or not keep_running
                completed_ns = perf_counter_ns()
            if dashboard is not None:
                rendering_start = perf_counter_ns()
                lines = [
                    f"Measured process FPS: {totals['frames'] / max(perf_counter() - started, 1e-9):.1f}",
                    f"MediaPipe: {sample.perception_ms:.2f} ms" if sample.perception_ms is not None else "MediaPipe: not used (synthetic)",
                    f"Encode: {encoded.encode_ms:.3f} ms | entropy: {encoded.entropy_ms:.3f} ms",
                    f"Packetize: {encoded.packetization_ms:.3f} ms | decode: {decode_ms:.3f} ms",
                    f"Network delay: {net_ms:.2f} ms" if net_ms is not None else "Network: packet unavailable at deadline",
                    f"Playout budget: {network_config.playout_ms:.1f} ms (simulated)",
                    f"Mean prior render: {latencies['render'].total / max(latencies['render'].count, 1):.2f} ms",
                    f"Mean prior observed E2E: {latencies['end_to_end'].total / max(latencies['end_to_end'].count, 1):.2f} ms",
                    f"Facial payload: {totals['payload_bytes'] * 8 / duration / 1000:.3f} kbps",
                    f"Facial packets: {totals['packet_bytes'] * 8 / duration / 1000:.3f} kbps",
                    f"Packet: {len(encoded.data)} B {encoded.packet.kind.name} | Q {config.quant_bits}/{config.pose_bits}",
                    f"Intra: {config.intra_interval} | loss setting: {network_config.packet_loss * 100:.1f}%",
                    f"Dropped: {network.lost} | late: {jitter.late} | corrupt: {jitter.corrupt}",
                    f"Receiver: {'SYNCHRONIZED' if decoded.synchronized else 'CONCEALING'} | audio excluded",
                    "Q / Esc: exit",
                ]
                rendered = dashboard.render(sample.source_rgb, encoded.reference, decoded.state, lines)
                completed_ns = perf_counter_ns()
                render_ms = (completed_ns - rendering_start) / 1e6
                if first_image is None:
                    first_image = rendered
                final_image = rendered
                if video_writer:
                    video_writer.write(rendered)
                if display:
                    cv2.imshow("FaceRelay-CPU / local semantic streaming", cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        stopped = True
            end_to_end_ms = (completed_ns - sample.started_ns) / 1e6 if sample.started_ns else stage_sum + render_ms
            modeled_end_to_end_ms = stage_sum + render_ms + network_config.playout_ms
            row = {"sequence": encoded.packet.sequence, "timestamp_us": sample.state.timestamp_us,
                   "detected": sample.state.detected, "packet_type": encoded.packet.kind.name,
                   "packet_bytes": len(encoded.data), "payload_bytes": len(encoded.packet.payload),
                   "raw_bytes": encoded.raw_bytes, "quantized_bytes": encoded.quantized_bytes,
                   "temporal_bytes": encoded.temporal_bytes, "changed_channels": encoded.changed_channels,
                   "entropy_used": encoded.packet.compressed, "mediapipe_ms": sample.perception_ms,
                   "encode_ms": encoded.encode_ms, "entropy_ms": encoded.entropy_ms,
                   "packetization_ms": encoded.packetization_ms, "decode_ms": decode_ms, "render_ms": render_ms,
                   "network_delay_ms": net_ms, "playout_ms": network_config.playout_ms,
                   "end_to_end_ms": end_to_end_ms, "modeled_end_to_end_ms": modeled_end_to_end_ms,
                   "network_admitted": sent_ok, "received": buffered is not None,
                   "concealed": decoded.concealed, "recovered": decoded.recovered,
                   "recovery_ms": decoded.recovery_ms, **quality}
            for name in latency_names:
                latencies[name].add(row[name + "_ms"])
            if csv_writer:
                csv_writer.writerow(row)

        for sample in samples:
            if first_timestamp is None:
                first_timestamp = sample.state.timestamp_us
            if realtime:
                target = started + (sample.state.timestamp_us - first_timestamp) / 1e6
                remaining = target - perf_counter()
                if remaining > 0:
                    sleep(min(remaining, 1 / config.fps))
            encoded = sender.encode(sample.state)
            if stream_writer:
                stream_writer.write(encoded.packet)
            sent_ok = network.send(encoded.data, sample.state.timestamp_us)
            if len(pending) >= network_config.capacity:
                raise CodecError("Pending frame capacity exceeded; reduce playout delay.")
            pending.append((sample, encoded, sent_ok))
            last_timestamp = sample.state.timestamp_us
            while pending and pending[0][0].state.timestamp_us + round(network_config.playout_ms * 1000) <= last_timestamp:
                item = pending.popleft()
                deadline = item[0].state.timestamp_us + round(network_config.playout_ms * 1000)
                play(item, deadline)
            if stopped:
                break
        while pending:
            item = pending.popleft()
            deadline = item[0].state.timestamp_us + round(network_config.playout_ms * 1000)
            play(item, deadline)
        if first_timestamp is None:
            raise MediaError("No decodable input frames were produced.")
        end = sender.end_packet()
        if stream_writer:
            stream_writer.write(end)
        for delivery in network.poll(2**63):
            jitter.push(delivery)
        actual_container_bytes = stream_writer.total_bytes if stream_writer else None
        video_backend = video_writer.backend if video_writer else None
    if cv2 is not None:
        cv2.destroyAllWindows()
    wall_seconds = perf_counter() - started
    frames = totals["frames"]
    duration = (last_timestamp - first_timestamp) / 1e6 + 1 / config.fps
    rate_names = ("raw", "quantized", "temporal", "payload", "packet")
    rates = {name: byte_rates(totals[name + "_bytes"], frames, duration) for name in rate_names}
    if actual_container_bytes is not None:
        rates["container"] = byte_rates(actual_container_bytes, frames, duration)
    summary = {
        "source_kind": source_kind, "source_metadata": source_metadata or {},
        "configuration": config.to_dict(), "network_configuration": network_config.to_dict(),
        "environment": environment_info(), "channels": [c.name for c in channels],
        "frames": frames, "duration_s": duration, "wall_seconds": wall_seconds,
        "effective_fps": frames / wall_seconds, "latencies": {k: v.summary() for k, v in latencies.items()},
        "latency_scope": "end_to_end is observed time from sample availability (after capture read) through reconstruction/render, including queue age; modeled_end_to_end is sum of measured stages plus configured simulated playout delay. Neither is sensor-to-screen latency. Stage render excludes video output IO.",
        "rates": rates, "container_overhead_bytes": actual_container_bytes - totals["packet_bytes"] if actual_container_bytes else None,
        "average_packet_bytes": totals["packet_bytes"] / frames,
        "packet_types": {kind: {"count": count, "mean_bytes": kind_sizes[kind] / count} for kind, count in kind_counts.items()},
        "intra_fraction": kind_counts["INTRA"] / frames,
        "changed_channels_per_frame": totals["changed_channels"] / frames,
        "entropy_compressed_packets": totals["entropy_packets"],
        "tracking_detected_fraction": totals["detected_frames"] / frames,
        "network": {"sent_packets": network.sent, "dropped_packets": network.lost,
                    "measured_drop_fraction": network.lost / network.sent, "damaged_packets": jitter.corrupt,
                    "late_packets": jitter.late, "reordered_arrivals": jitter.reordered,
                    "duplicates": jitter.duplicate, "network_queue_overflow": network.overflow,
                    "jitter_queue_overflow": jitter.overflow, "received_packets": totals["received_packets"],
                    "missing_playout_packets": receiver.missing, "rejected_packets": receiver.rejected,
                    "concealed_frames": totals["concealed_frames"], "recovered_frames": receiver.recoveries,
                    "unrecovered_at_end": not receiver.synchronized,
                    "resynchronization": recovery_latency.summary(),
                    "recovery_state_normalized_mae": totals["recovery_normalized_error_sum"] / receiver.recoveries if receiver.recoveries else None},
        "quality": metrics.summary(), "audio": {"mode": "none", "bytes": 0, "included_in_rates": False},
        "video_writer_backend": video_backend,
    }
    if output:
        if first_image is not None:
            Image.fromarray(first_image).save(output / "first_frame.png")
            Image.fromarray(final_image).save(output / "last_frame.png")
        (output / "benchmark.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
