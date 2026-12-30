from time import perf_counter
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import Channel, ChannelKind, validate_schema
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.portrait.compositor import PortraitCompositor
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.geometry import SemanticGeometry
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.warper import PiecewiseWarper
from facerelay_cpu.utils.smoothing import CausalSmoother


class ReferenceRenderer:
    def __init__(self, profile: ReferenceProfile, channels: tuple[Channel, ...],
                 config: PortraitConfig | None = None) -> None:
        validate_schema(channels)
        self.profile, self.channels = profile, channels
        self.config = config or PortraitConfig(width=profile.size[0], height=profile.size[1])
        if profile.size != (self.config.width, self.config.height):
            raise CodecError("Reference profile size does not match renderer settings. Prepare at the requested resolution.")
        self.geometry = SemanticGeometry(profile, self.config)
        self.warper = PiecewiseWarper(profile, self.config.backend)
        self.compositor = PortraitCompositor(profile, self.config.background, self.config.cavity_shading)
        self.closed = False
        self.reset()

    def reset(self) -> None:
        self.filter = CausalSmoother(self.config.smoothing, self.config.alpha, 4.0, .3)
        self.mouth_filter = CausalSmoother(self.config.smoothing, self.config.mouth_alpha, 6.0, .45)
        self.brow_filter = CausalSmoother(self.config.smoothing, self.config.brow_alpha, 4.0, .3)
        self.mouth_indices = np.array([i for i,c in enumerate(self.channels) if c.name.startswith(("mouth", "jaw"))], dtype=int)
        self.brow_indices = np.array([i for i,c in enumerate(self.channels) if c.name.startswith("brow")], dtype=int)
        self.last_input = self.last_values = self.last_frame = None
        self.last_timestamp = None
        self.last_geometry = self.profile.vertices.copy()
        self.last_info: dict = {}
        self.last_timings: dict[str, float] = {}

    def _controls(self, state: SemanticState, timestamp: int) -> dict[str, float]:
        values = state.values.copy()
        if len(values) != len(self.channels) or not np.isfinite(values).all():
            raise CodecError("Portrait semantic values must match their schema and be finite.")
        for i, channel in enumerate(self.channels):
            if channel.kind == ChannelKind.POSE and (self.config.pose_relative or self.profile.metadata.get("appearance_source") == "webcam_snapshot"):
                values[i] -= self.profile.metadata["reference_pose"].get(channel.name, 0.0)
            bound = getattr(self.config, channel.name+"_limit", channel.maximum) if channel.kind == ChannelKind.POSE else 1.0
            values[i] = np.clip(values[i], -bound if channel.kind == ChannelKind.POSE else 0, bound)
        if self.last_values is not None and self.config.velocity_limit:
            dt = (timestamp-self.last_timestamp)/1e6
            limits = np.array([180.0 if c.kind == ChannelKind.POSE else 100.0 if c.name.startswith("eyeBlink") else self.config.mouth_velocity if self.config.group_filtering and c.name.startswith(("jaw", "mouth")) else self.config.velocity_limit for c in self.channels]) * dt
            values = self.last_values + np.clip(values-self.last_values, -limits, limits)
        filtered = self.filter.update(values, timestamp)
        if self.config.group_filtering:
            if self.mouth_indices.size:
                filtered[self.mouth_indices] = self.mouth_filter.update(values[self.mouth_indices], timestamp)
            if self.brow_indices.size:
                filtered[self.brow_indices] = self.brow_filter.update(values[self.brow_indices], timestamp)
        for i, channel in enumerate(self.channels):
            if channel.name.startswith("eyeBlink"):
                filtered[i] = values[i]
        self.last_values = values.copy()
        return {c.name: float(v) for c, v in zip(self.channels, filtered)}

    def render(self, state: SemanticState, timestamp: int | None = None) -> np.ndarray:
        if self.closed:
            raise CodecError("Portrait renderer is closed; create a new renderer.")
        timestamp = state.timestamp_us if timestamp is None else timestamp
        if not isinstance(timestamp, int) or timestamp < 0:
            raise CodecError("Portrait timestamp must be a nonnegative integer in microseconds.")
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            if timestamp == self.last_timestamp and np.array_equal(state.values, self.last_input):
                return self.last_frame.copy()
            raise CodecError("Portrait rendering requires increasing timestamps; call reset before replaying a sequence.")
        start = perf_counter()
        controls = self._controls(state, timestamp)
        mapped = perf_counter()
        target, info = self.geometry.target(controls)
        projected = perf_counter()
        frame, map_x, map_y = self.warper.warp(target)
        warped = perf_counter()
        frame = self.compositor.mouth(frame, target, info["mouth_aperture_px"])
        mouthed = perf_counter()
        mask = self.warper.sample(self.profile.face_mask, map_x, map_y) if self.config.background != "reference" else None
        frame = self.compositor.compose(frame, mask)
        complete = perf_counter()
        self.last_timings = {"controls_ms": (mapped-start)*1000, "geometry_ms": (projected-mapped)*1000,
                             "warp_ms": (warped-projected)*1000, "mouth_ms": (mouthed-warped)*1000,
                             "composite_ms": (complete-mouthed)*1000, "portrait_render_ms": (complete-start)*1000}
        self.last_geometry, self.last_info = target, info
        self.last_timestamp, self.last_input, self.last_frame = timestamp, state.values.copy(), frame
        return frame.copy()

    def close(self) -> None:
        self.last_frame = None
        self.closed = True

    def __enter__(self) -> "ReferenceRenderer":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
