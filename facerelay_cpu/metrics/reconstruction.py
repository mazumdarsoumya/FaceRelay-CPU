import numpy as np

from facerelay_cpu.perception.channels import Channel, ChannelKind
from facerelay_cpu.perception.pose import pose_to_matrix
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.quantization.scalar import SemanticQuantizer


class ReconstructionMetrics:
    def __init__(self, channels: tuple[Channel, ...]) -> None:
        self.channels = channels
        self.quantizer = SemanticQuantizer(channels)
        self.scale = np.array([c.maximum - c.minimum for c in channels])
        self.groups = {
            "expression": [i for i, c in enumerate(channels) if c.kind == ChannelKind.EXPRESSION],
            "pose": [i for i, c in enumerate(channels) if c.kind == ChannelKind.POSE],
            "blink": [i for i, c in enumerate(channels) if c.name.startswith("eyeBlink")],
            "jaw": [i for i, c in enumerate(channels) if c.name.startswith("jaw")],
            "mouth_shape": [i for i, c in enumerate(channels) if c.name.startswith("mouth")],
            "mouth_jaw": [i for i, c in enumerate(channels) if c.name.startswith(("mouth", "jaw"))],
        }
        self.count = 0
        self.absolute = np.zeros(len(channels))
        self.squared = np.zeros(len(channels))
        self.derivative = np.zeros(len(channels))
        self.normalized_sum = 0.0
        self.normalized_squared = 0.0
        self.codec_error = 0.0
        self.previous_reference = self.previous_decoded = None
        self.previous_timestamp = None
        self.changed = self.correctly_reconstructed = 0
        self.pose_geodesic_sum = 0.0
        self.pose_indices = [next((i for i, c in enumerate(channels) if c.name == n), -1)
                             for n in ("yaw", "pitch", "roll")]

    def update(self, original: SemanticState, filtered: SemanticState,
               decoded: SemanticState) -> dict[str, float]:
        error = decoded.values - original.values
        normalized = error / self.scale
        self.count += 1
        self.absolute += np.abs(error)
        self.squared += error**2
        self.normalized_sum += float(np.mean(np.abs(normalized)))
        self.normalized_squared += float(np.mean(normalized**2))
        codec_error = float(np.mean(np.abs(decoded.values - filtered.values) / self.scale))
        self.codec_error += codec_error
        if self.previous_reference is not None:
            dt = (original.timestamp_us - self.previous_timestamp) / 1e6
            self.derivative += np.abs((decoded.values - self.previous_decoded) -
                                      (original.values - self.previous_reference)) / dt
            current = self.quantizer.encode(original.values)
            changed = current != self.quantizer.encode(self.previous_reference)
            self.changed += int(changed.sum())
            self.correctly_reconstructed += int(((self.quantizer.encode(decoded.values) == current) & changed).sum())
        self.previous_reference = original.values.copy()
        self.previous_decoded = decoded.values.copy()
        self.previous_timestamp = original.timestamp_us
        if -1 not in self.pose_indices:
            first = pose_to_matrix(*original.values[self.pose_indices])
            second = pose_to_matrix(*decoded.values[self.pose_indices])
            angle = np.rad2deg(np.arccos(np.clip((np.trace(first.T @ second) - 1) / 2, -1, 1)))
            self.pose_geodesic_sum += float(angle)
        return {"normalized_mae": float(np.mean(np.abs(normalized))), "codec_normalized_mae": codec_error}

    def summary(self) -> dict:
        if not self.count:
            return {}
        result = {"normalized_mae": self.normalized_sum / self.count,
                  "normalized_rmse": (self.normalized_squared / self.count)**0.5,
                  "codec_normalized_mae": self.codec_error / self.count,
                  "changed_channels_correct_percent": 100 * self.correctly_reconstructed / self.changed if self.changed else None,
                  "changed_channel_observations": self.changed,
                  "pose_geodesic_error_deg": self.pose_geodesic_sum / self.count if -1 not in self.pose_indices else None}
        for group, indices in self.groups.items():
            unit = "_deg" if group == "pose" else ""
            result[group + "_mae" + unit] = float(np.mean(self.absolute[indices]) / self.count) if indices else None
            result[group + "_rmse" + unit] = float(np.sqrt(np.mean(self.squared[indices]) / self.count)) if indices else None
            result[group + "_temporal_error_per_s"] = float(np.mean(self.derivative[indices]) / (self.count - 1)) if indices and self.count > 1 else None
        result["per_channel_mae"] = {c.name: float(v / self.count) for c, v in zip(self.channels, self.absolute)}
        return result
