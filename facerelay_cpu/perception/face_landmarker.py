from pathlib import Path
from time import perf_counter_ns
import importlib.metadata
import numpy as np

from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.perception.channels import Channel, ChannelKind, validate_output_names
from facerelay_cpu.perception.pose import matrix_to_pose
from facerelay_cpu.perception.semantic_state import SemanticState, from_mapping
from facerelay_cpu.streaming.concealment import Concealer
from facerelay_cpu.utils.assets import default_model_path, validate_model


class FaceSemanticExtractor:
    def __init__(self, channels: tuple[Channel, ...], model: Path | None = None) -> None:
        try:
            installed = importlib.metadata.version("mediapipe")
            if installed != "0.10.32":
                raise MediaError("This release validates MediaPipe 0.10.32. Install with: python -m pip install -e '.[perception]'")
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except (ImportError, OSError, importlib.metadata.PackageNotFoundError) as exc:
            raise MediaError("MediaPipe is unavailable or incompatible. Use Python 3.11/3.12 and install: python -m pip install -e '.[perception]'") from exc
        model = model or default_model_path()
        self.model_sha256 = validate_model(model)
        self.mp = mp
        self.channels = channels
        self.fallback = Concealer(channels, "decay")
        self.last_ms = -1
        self.last_latency_ms = 0.0
        self.schema_validated = False
        self.actual_blendshape_names: tuple[str, ...] = ()
        self.last_landmarks = None
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        try:
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
        except (RuntimeError, ValueError, OSError) as exc:
            raise MediaError("Face Landmarker could not initialize. Check the .task asset and install the pinned perception extra.") from exc

    def extract(self, rgb: np.ndarray, timestamp_us: int) -> SemanticState:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise CodecError("Face perception requires an RGB uint8 image.")
        timestamp_ms = max(self.last_ms + 1, timestamp_us // 1000)
        self.last_ms = timestamp_ms
        start = perf_counter_ns()
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        self.last_landmarks = result.face_landmarks[0] if result.face_landmarks else None
        if not result.face_blendshapes:
            state = SemanticState(self.fallback.estimate(timestamp_us), timestamp_us, False)
        else:
            categories = result.face_blendshapes[0]
            names = [category.category_name for category in categories]
            validate_output_names(names, self.channels)
            self.actual_blendshape_names = tuple(names)
            self.schema_validated = True
            values = {category.category_name: category.score for category in categories}
            need_pose = any(c.kind == ChannelKind.POSE for c in self.channels)
            if need_pose and not result.facial_transformation_matrixes:
                state = SemanticState(self.fallback.estimate(timestamp_us), timestamp_us, False)
            else:
                try:
                    if need_pose:
                        values.update(matrix_to_pose(result.facial_transformation_matrixes[0]))
                    state = from_mapping(values, self.channels, timestamp_us)
                except CodecError:
                    state = SemanticState(self.fallback.estimate(timestamp_us), timestamp_us, False)
                if state.detected:
                    self.fallback.accept(state.values, timestamp_us)
        self.last_latency_ms = (perf_counter_ns() - start) / 1e6
        return state

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self) -> "FaceSemanticExtractor":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
