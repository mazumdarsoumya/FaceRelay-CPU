import os
import sys
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from facerelay_cpu.decoder.direct import DecodedFrame
from facerelay_cpu.errors import MediaError
from facerelay_cpu.experiments.sources import Sample
from facerelay_cpu.media.video import require_cv2
from facerelay_cpu.perception.channels import Channel
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.avatar2d import Avatar2DRenderer
from facerelay_cpu.renderer.base import BaseRenderer, font
from facerelay_cpu.renderer.portrait.benchmark import PortraitMeasurements
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.latest import PortraitWorker, RenderRequest
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer
from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter
from facerelay_cpu.streaming.sender import EncodedFrame


class PortraitDashboard:
    def __init__(self, channels: tuple[Channel, ...]) -> None:
        self.semantic = BaseRenderer(channels, 480, 360)
        self.avatar = Avatar2DRenderer(channels, 480, 360)

    def render(self, source: np.ndarray | None, sender: SemanticState, decoded: SemanticState,
               portrait: np.ndarray, lines: list[str]) -> np.ndarray:
        canvas = Image.new("RGB", (1440, 810), "#0b1523")
        draw = ImageDraw.Draw(canvas)
        if source is not None:
            panel = ImageOps.contain(Image.fromarray(source), (470, 310))
            canvas.paste(panel, ((480-panel.width)//2, 45+(310-panel.height)//2))
        else:
            draw.text((25, 150), "SYNTHETIC SEMANTIC INPUT", font=font(18), fill="#70deca")
        canvas.paste(Image.fromarray(self.semantic.render(sender)), (480, 0))
        canvas.paste(Image.fromarray(self.avatar.render(decoded)), (0, 385))
        panel = ImageOps.contain(Image.fromarray(portrait), (460, 640))
        canvas.paste(panel, (970+(460-panel.width)//2, 65+(640-panel.height)//2))
        for x, y, text in ((12, 12, "SOURCE / LOCAL SENDER ONLY"), (495, 12, "SENDER SEMANTICS"),
                           (12, 395, "RECEIVER / SCHEMATIC AVATAR"), (975, 12, "RECEIVER / ACTUAL USER PORTRAIT"),
                           (495, 395, "LOCAL STREAM STATISTICS")):
            draw.rectangle((x-5, y-5, x+462, y+29), fill="#0b1523")
            draw.text((x, y), text, font=font(18), fill="#e4f0ff")
        for i, line in enumerate(lines[:17]):
            draw.text((495, 442+i*20), line, font=font(13), fill="#c3d5e9")
        draw.text((975, 745), "Reference appearance + decoded motion", font=font(15), fill="#70deca")
        draw.text((975, 773), "CPU | no renderer training | audio separate", font=font(14), fill="#b4c5df")
        return np.asarray(canvas).copy()


class PortraitSink:
    def __init__(self, reference: ReferenceProfile, channels: tuple[Channel, ...], config: PortraitConfig,
                 fps: float, output_video: Path | None = None, display: bool = False,
                 asynchronous: bool = False) -> None:
        if display and sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            raise MediaError("A display is unavailable. Add --headless or run portrait live on your local computer.")
        self.cv2 = require_cv2() if display else None
        self.renderer = ReferenceRenderer(reference, channels, config)
        self.writer = TimestampVideoWriter(output_video, fps, reference.size) if output_video else None
        self.worker = PortraitWorker(self.renderer, self.writer) if asynchronous else None
        self.display = display
        self.dashboard = PortraitDashboard(channels) if display else None
        self.measurements = PortraitMeasurements()
        self.latest_frame = reference.texture.copy()
        self.first_frame = None
        self.last_state = None
        self.closed = self.stopped = False
        self.calls = 0
        self.first_timestamp = self.last_timestamp = None

    def __call__(self, sample: Sample, encoded: EncodedFrame, decoded: DecodedFrame,
                 statistics: dict) -> tuple[float, bool]:
        if self.stopped:
            return 0.0, False
        self.calls += 1
        if self.first_timestamp is None:
            self.first_timestamp = decoded.state.timestamp_us
        self.last_timestamp = decoded.state.timestamp_us
        elapsed = 0.0
        if self.worker:
            self.worker.submit(RenderRequest(decoded.state, decoded.recovered, sample.started_ns))
            latest = self.worker.snapshot()
            if latest:
                self.latest_frame, self.last_state = latest.image, latest.state
        else:
            if decoded.recovered:
                self.renderer.reset()
            self.latest_frame = self.renderer.render(decoded.state)
            self.last_state = decoded.state
            elapsed = self.renderer.last_timings["portrait_render_ms"]
            timings = dict(self.renderer.last_timings)
            timings["observed_end_to_end_ms"] = (perf_counter_ns()-sample.started_ns)/1e6 if sample.started_ns else None
            write_start = perf_counter_ns()
            if self.writer:
                self.writer.submit(self.latest_frame, decoded.state.timestamp_us)
            timings["video_write_ms"] = (perf_counter_ns()-write_start)/1e6
            self.measurements.add(timings, self.renderer.last_info)
        if self.first_frame is None and self.last_state is not None:
            self.first_frame = self.latest_frame.copy()
        if self.display:
            info = self.worker.summary() if self.worker else self.measurements.summary()
            mean = info.get("stage_latencies", {}).get("portrait_render_ms", {}).get("mean_ms")
            e2e = info.get("stage_latencies", {}).get("observed_end_to_end_ms", {}).get("mean_ms")
            lines = [f"Semantic processing: {statistics['process_fps']:.1f} FPS",
                     f"MediaPipe: {sample.perception_ms:.2f} ms" if sample.perception_ms is not None else "Perception: synthetic input (not MediaPipe)",
                     f"Encode {encoded.encode_ms:.3f} ms; entropy {encoded.entropy_ms:.3f} ms",
                     f"Packetize {encoded.packetization_ms:.3f} ms; decode {statistics['decode_ms']:.3f} ms",
                     f"Portrait render: {mean:.2f} ms" if mean is not None else "Portrait renderer starting",
                     f"Observed E2E: {e2e:.2f} ms" if e2e is not None else "Observed E2E: awaiting first rendered state",
                     f"Decoded {self.calls}; rendered {info.get('frames_rendered', 0)}",
                     f"Renderer frames skipped: {info.get('renderer_frames_skipped', 0)}",
                     f"Facial semantic payload: {statistics['payload_kbps']:.3f} kbps",
                     f"Facial packets: {statistics['packet_kbps']:.3f} kbps",
                     f"Packet {statistics['packet_type']}: {statistics['packet_bytes']} bytes",
                     f"Quantization {statistics['quant_bits']}/{statistics['pose_bits']} bits; intra {statistics['intra_interval']}",
                     f"Simulated arrival {statistics['network_delay_ms']:.1f} ms; playout {statistics['playout_ms']:.1f} ms" if statistics['network_delay_ms'] is not None else "Packet unavailable at playout deadline",
                     f"Network drops {statistics['loss']}; late {statistics['late']}; corrupt {statistics['corrupt']}",
                     "Receiver synchronized" if decoded.synchronized else "Receiver concealment active",
                     "Original camera pixels stay in the local source panel", "Q / Esc: exit"]
            dashboard = self.dashboard.render(sample.source_rgb, encoded.reference,
                                              self.last_state or decoded.state, self.latest_frame, lines)
            self.cv2.imshow("FaceRelay-CPU / local portrait stream", self.cv2.cvtColor(dashboard, self.cv2.COLOR_RGB2BGR))
            self.stopped = self.cv2.waitKey(1) & 0xFF in (ord("q"), 27)
        return elapsed, not self.stopped

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self.worker:
                self.worker.close()
                latest = self.worker.snapshot()
                if latest:
                    self.latest_frame, self.last_state = latest.image, latest.state
                    if self.first_frame is None:
                        self.first_frame = latest.image.copy()
        finally:
            if self.writer:
                self.writer.close()
            self.renderer.close()
            if self.cv2:
                self.cv2.destroyAllWindows()
            self.closed = True

    def summary(self) -> dict:
        measured = self.worker.summary() if self.worker else {**self.measurements.summary(), "renderer_frames_skipped": 0}
        return {**measured, "frames_decoded": self.calls,
                "warp_backend": self.renderer.warper.backend,
                "video_frames_written": self.writer.frames if self.writer else 0,
                "output_duration_s": self.writer.duration if self.writer else None,
                "rendered_timeline_start_us": self.writer.origin if self.writer else None,
                "output_bytes": self.writer.path.stat().st_size if self.writer else 0,
                "output_resolution": list(self.renderer.profile.size),
                "configuration": self.renderer.config.to_dict(),
                "latency_scope": "Observed latency starts after capture read and ends at portrait render completion, including actual queue age. It excludes display scanning and video writer finalization. Only the latest pending semantic state is retained in asynchronous mode."}

    def __enter__(self) -> "PortraitSink":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
