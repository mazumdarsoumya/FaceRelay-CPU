from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.renderer.portrait.config import PROFILE_VERSION
from facerelay_cpu.renderer.portrait.topology import REGIONS, signed_areas


@dataclass(frozen=True)
class ReferenceProfile:
    texture: np.ndarray
    vertices: np.ndarray
    triangles: np.ndarray
    groups: dict[str, list[int]]
    face_mask: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        texture, vertices, triangles, mask = self.texture, self.vertices, self.triangles, self.face_mask
        if texture.ndim != 3 or texture.shape[2] != 3 or texture.dtype != np.uint8:
            raise CodecError("Reference texture must be an RGB uint8 image.")
        h, w = texture.shape[:2]
        if not 96 <= min(h, w) <= max(h, w) <= 1536:
            raise CodecError("Reference profile dimensions are unsupported.")
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not 50 <= len(vertices) <= 1024:
            raise CodecError("Invalid reference profile vertex array.")
        if not np.isfinite(vertices).all() or np.max(np.abs(vertices)) > 10000:
            raise CodecError("Reference profile geometry must be finite and bounded.")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in "iu":
            raise CodecError("Invalid reference profile triangle indices.")
        if triangles.size == 0 or triangles.min() < 0 or triangles.max() >= len(vertices):
            raise CodecError("Reference triangle index is outside the vertex array.")
        if np.any(signed_areas(vertices, triangles) <= 1e-8):
            raise CodecError("Reference mesh contains inverted or degenerate triangles.")
        if mask.shape != (h, w) or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
            raise CodecError("Reference mask must match the image and stay in [0, 1].")
        if set(self.groups) != set(REGIONS):
            raise CodecError("Reference profile region schema is unsupported.")
        for name, values in self.groups.items():
            if len(values) != len(REGIONS[name]) or any(type(i) is not int or not 0 <= i < len(vertices) for i in values):
                raise CodecError("Reference feature region has invalid vertex indices.")
        if self.metadata.get("profile_version") != PROFILE_VERSION:
            raise CodecError("Unsupported reference profile version. Prepare the reference again.")
        count = self.metadata.get("face_vertex_count")
        box = self.metadata.get("face_bbox", [])
        pose = self.metadata.get("reference_pose", {})
        if type(count) is not int or not 50 <= count <= len(vertices):
            raise CodecError("Reference profile face vertex count is invalid.")
        if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
            raise CodecError("Reference profile face bounds are invalid.")
        if not 0 <= box[0] < box[2] < w or not 0 <= box[1] < box[3] < h:
            raise CodecError("Reference profile face bounds lie outside its texture.")
        if set(pose) != {"yaw", "pitch", "roll"} or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose.values()):
            raise CodecError("Reference profile pose must contain finite yaw, pitch, and roll.")
        if not all(key in self.metadata for key in ("reference_sha256", "input_resolution", "geometry_source")):
            raise CodecError("Reference profile provenance fields are missing.")
        expressions = self.metadata.get("reference_expressions", {})
        from facerelay_cpu.perception.channels import select_channels
        expression_names = {c.name for c in select_channels("FULL") if c.name not in ("yaw", "pitch", "roll")}
        if not isinstance(expressions, dict) or not set(expressions).issubset(expression_names) or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in expressions.values()):
            raise CodecError("Reference expression baseline must contain valid finite facial coefficients in [0, 1].")
        if len(json.dumps(self.metadata)) > 16384:
            raise CodecError("Reference profile metadata is too large.")
        for array in (texture, vertices, triangles, mask):
            array.setflags(write=False)

    @property
    def size(self) -> tuple[int, int]:
        return self.texture.shape[1], self.texture.shape[0]

    def points(self, name: str) -> np.ndarray:
        return self.vertices[self.groups[name]]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps({"metadata": self.metadata, "groups": self.groups}, sort_keys=True, allow_nan=False).encode()
        fd, temporary = tempfile.mkstemp(prefix=".portrait-", suffix=".npz", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, texture=self.texture, vertices=self.vertices,
                                    triangles=self.triangles, face_mask=self.face_mask,
                                    metadata=np.frombuffer(metadata, dtype=np.uint8))
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "ReferenceProfile":
        try:
            with zipfile.ZipFile(path) as archive:
                if len(archive.infolist()) != 5 or sum(item.file_size for item in archive.infolist()) > 64_000_000:
                    raise CodecError("Reference profile exceeds the supported size.")
                expected_names = {"texture.npy", "vertices.npy", "triangles.npy", "face_mask.npy", "metadata.npy"}
                if set(archive.namelist()) != expected_names:
                    raise CodecError("Reference profile array names are invalid.")
                for item in archive.infolist():
                    with archive.open(item) as stream:
                        version = np.lib.format.read_magic(stream)
                        if version == (1, 0):
                            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                        elif version == (2, 0):
                            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                        else:
                            raise CodecError("Unsupported reference array format.")
                        if dtype.hasobject or any(n < 0 for n in shape) or math.prod(shape)*dtype.itemsize > item.file_size:
                            raise CodecError("Reference profile array size is invalid.")
            with np.load(path, allow_pickle=False) as data:
                expected = {"texture", "vertices", "triangles", "face_mask", "metadata"}
                if set(data.files) != expected or data["metadata"].size > 32000:
                    raise CodecError("Reference profile fields are invalid.")
                info = json.loads(data["metadata"].tobytes().decode())
                return cls(data["texture"].copy(), data["vertices"].copy(), data["triangles"].copy(),
                           info["groups"], data["face_mask"].copy(), info["metadata"])
        except (OSError, ValueError, KeyError, TypeError, UnicodeError, zipfile.BadZipFile) as exc:
            raise CodecError("Reference profile is unreadable or corrupt. Run portrait prepare with --refresh-cache.") from exc
