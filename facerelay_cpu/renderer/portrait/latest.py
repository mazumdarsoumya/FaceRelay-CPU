from dataclasses import dataclass
from threading import Condition, Lock, Thread
from time import perf_counter_ns
import numpy as np

from facerelay_cpu.errors import MediaError
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.portrait.benchmark import PortraitMeasurements
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer
from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter


@dataclass(frozen=True)
class RenderRequest:
    state: SemanticState
    reset: bool = False
    started_ns: int = 0


@dataclass(frozen=True)
class RenderedPortrait:
    state: SemanticState
    image: np.ndarray
    timings: dict


class LatestStateBuffer:
    def __init__(self) -> None:
        self.condition = Condition()
        self.pending: RenderRequest | None = None
        self.closed = False
        self.submitted = self.replaced = 0
        self.maximum_size = 0

    def publish(self, request: RenderRequest) -> None:
        with self.condition:
            if self.closed:
                raise MediaError("Portrait rendering queue is closed.")
            if self.pending is not None:
                self.replaced += 1
                request = RenderRequest(request.state, request.reset or self.pending.reset, request.started_ns)
            self.pending = request
            self.submitted += 1
            self.maximum_size = 1
            self.condition.notify()

    def take(self, timeout: float | None = None) -> RenderRequest | None:
        with self.condition:
            self.condition.wait_for(lambda: self.pending is not None or self.closed, timeout=timeout)
            request, self.pending = self.pending, None
            return request

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class PortraitWorker:
    def __init__(self, renderer: ReferenceRenderer, writer: TimestampVideoWriter | None = None) -> None:
        self.renderer, self.writer = renderer, writer
        self.buffer = LatestStateBuffer()
        self.lock = Lock()
        self.latest: RenderedPortrait | None = None
        self.error: Exception | None = None
        self.measurements = PortraitMeasurements()
        self.thread = Thread(target=self._run, name="facerelay_cpu-portrait-cpu", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while request := self.buffer.take():
                if request.reset:
                    self.renderer.reset()
                frame = self.renderer.render(request.state)
                end = perf_counter_ns()
                timings = dict(self.renderer.last_timings)
                if request.started_ns:
                    timings["observed_end_to_end_ms"] = (end-request.started_ns)/1e6
                start_write = perf_counter_ns()
                if self.writer:
                    self.writer.submit(frame, request.state.timestamp_us)
                timings["video_write_ms"] = (perf_counter_ns()-start_write)/1e6
                with self.lock:
                    self.latest = RenderedPortrait(request.state, frame, timings)
                    self.measurements.add(timings, self.renderer.last_info)
        except Exception as exc:
            with self.lock:
                self.error = exc

    def submit(self, request: RenderRequest) -> None:
        self.check()
        self.buffer.publish(request)

    def check(self) -> None:
        with self.lock:
            if self.error is not None:
                raise MediaError("Portrait worker failed: " + str(self.error)) from self.error

    def snapshot(self) -> RenderedPortrait | None:
        self.check()
        with self.lock:
            return self.latest

    def close(self) -> None:
        self.buffer.close()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise MediaError("CPU portrait renderer did not stop within 30 seconds. Lower the output resolution.")
        self.check()

    def summary(self) -> dict:
        with self.lock:
            return {**self.measurements.summary(), "renderer_frames_skipped": self.buffer.replaced,
                    "renderer_queue_capacity": 1, "renderer_queue_maximum": self.buffer.maximum_size}
