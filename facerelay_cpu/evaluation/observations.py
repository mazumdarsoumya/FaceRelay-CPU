from dataclasses import dataclass
from pathlib import Path
import numpy as np
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor

@dataclass(frozen=True)
class FaceObservation:
    timestamp_us: int
    detected: bool
    landmarks: np.ndarray | None
    semantics: dict[str, float]
    extraction_ms: float

class FaceObserver:

    def __init__(self, model: Path | None=None) -> None:
        self.channels = select_channels('FULL')
        self.extractor = FaceSemanticExtractor(self.channels, model)

    def observe(self, rgb: np.ndarray, timestamp_us: int) -> FaceObservation:
        state = self.extractor.extract(rgb, timestamp_us)
        landmarks = None
        if state.detected and self.extractor.last_landmarks:
            height, width = rgb.shape[:2]
            landmarks = np.array([[p.x * width, p.y * height, p.z * width] for p in self.extractor.last_landmarks])
        return FaceObservation(timestamp_us, landmarks is not None, landmarks, state.as_dict(self.channels), self.extractor.last_latency_ms)

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> 'FaceObserver':
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
