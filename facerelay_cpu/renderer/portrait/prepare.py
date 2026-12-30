from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError

from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
from facerelay_cpu.renderer.portrait.config import PortraitConfig, PREPARATION_VERSION, PROFILE_VERSION, RENDERER_VERSION
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.topology import REGIONS, SELECTED_IDS, triangulate
from facerelay_cpu.utils.assets import sha256_file


@dataclass(frozen=True)
class PreparedReference:
    profile: ReferenceProfile
    cache_hit: bool
    cache_path: Path | None
    preparation_ms: float

    def report(self) -> dict:
        return {"reference_sha256": self.profile.metadata["reference_sha256"],
                "input_resolution": self.profile.metadata["input_resolution"],
                "detected_face": self.profile.metadata["geometry_source"] == "mediapipe",
                "geometry_source": self.profile.metadata["geometry_source"],
                "face_bbox": self.profile.metadata["face_bbox"],
                "reference_pose": self.profile.metadata["reference_pose"],
                "renderer": "deterministic CPU piecewise facial warp",
                "output_size": list(self.profile.size), "vertices": len(self.profile.vertices),
                "triangles": len(self.profile.triangles),
                "cache_file": self.cache_path.name if self.cache_path else None,
                "cache_hit": self.cache_hit, "preparation_ms": self.preparation_ms,
                "training_required": False, "gpu_required": False, "cpu_renderer_available": True}


def cache_directory() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library/Caches/FaceRelay-CPU/portraits"
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "facerelay-cpu/portraits"


def reference_key(reference: Path, config: PortraitConfig, model: Path | None = None) -> str:
    data = {"image": sha256_file(reference), "width": config.width, "height": config.height,
            "renderer": RENDERER_VERSION, "preparation": PREPARATION_VERSION,
            "profile": PROFILE_VERSION, "framing": config.framing,
            "model": sha256_file(model) if model else "mediapipe-face-landmarker-float16-v1"}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_image(path: Path) -> Image.Image:
    if Path(path).suffix.lower() not in (".jpg", ".jpeg", ".png"):
        raise MediaError("Reference must be a .jpg, .jpeg, or .png portrait.")
    try:
        with Image.open(path) as source:
            if min(source.size) < 128 or source.width * source.height > 24_000_000:
                raise MediaError("Use a reference at least 128 pixels per side and at most 24 megapixels.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise MediaError(f"Reference image cannot be read ({Path(path).name!r}). Supply your actual JPG/PNG filename. For webcam self-capture, run portrait live without --reference.") from exc


def fit_texture(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    resized = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    border = np.asarray(image.resize((16, 16)))
    color = tuple(int(v) for v in np.median(np.concatenate((border[0], border[-1])), axis=0))
    canvas = Image.new("RGB", size, color)
    canvas.paste(resized, ((size[0] - resized.width) // 2, (size[1] - resized.height) // 2))
    return np.asarray(canvas).copy()



def reference_crop(image: Image.Image, landmarks: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    fitted = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    offset = np.array([(size[0]-fitted.width)//2, (size[1]-fitted.height)//2])
    scale = fitted.width/image.width
    original = landmarks.copy()
    original[:, :2] = (original[:, :2]-offset)/scale
    original[:, 2] /= scale
    outline = original[list(REGIONS["outline"]), :2]
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    center = (lo+hi)/2
    center[1] -= (hi[1]-lo[1])*.06
    aspect = size[0]/size[1]
    crop_h = max((hi[1]-lo[1])*1.45, (hi[0]-lo[0])*1.55/aspect)
    crop_h = min(crop_h, image.height, image.width/aspect)
    crop_w = crop_h*aspect
    left = float(np.clip(center[0]-crop_w/2, 0, image.width-crop_w))
    top = float(np.clip(center[1]-crop_h/2, 0, image.height-crop_h))
    box = [left, top, left+crop_w, top+crop_h]
    margin = min(crop_w, crop_h)*.02
    if np.any(lo < np.array(box[:2])+margin) or np.any(hi > np.array(box[2:])-margin):
        raise MediaError("The requested portrait aspect ratio would cut off the face. Use --framing contain or a wider/ taller reference photograph.")
    texture = texture_from_crop(image, size, box)
    output = original.copy()
    output[:, :2] = (output[:, :2]-[left, top])*(size[0]/crop_w)
    output[:, 2] *= size[0]/crop_w
    return texture, output, box


def texture_from_crop(image: Image.Image, size: tuple[int, int], box: list[float] | None) -> np.ndarray:
    if box is None:
        return fit_texture(image, size)
    if len(box) != 4 or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
        raise CodecError("Reference cache crop is invalid. Prepare the selected user image again.")
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS, box=tuple(box))).copy()

def profile_from_landmarks(texture: np.ndarray, landmarks: np.ndarray, metadata: dict) -> ReferenceProfile:
    h, w = texture.shape[:2]
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.ndim != 2 or landmarks.shape[1] != 3 or len(landmarks) < 468 or not np.isfinite(landmarks).all():
        raise CodecError("Reference needs at least 468 finite MediaPipe-compatible x/y/z landmarks.")
    vertices = landmarks[list(SELECTED_IDS)].copy()
    lookup = {index: offset for offset, index in enumerate(SELECTED_IDS)}
    groups = {name: [lookup[i] for i in indices] for name, indices in REGIONS.items()}
    upper_ids, lower_ids = groups["mouth_upper"], groups["mouth_lower"]
    axis = vertices[upper_ids[-1], :2]-vertices[upper_ids[0], :2]
    length = float(np.linalg.norm(axis))
    if length < min(w, h)*.03:
        raise MediaError("Reference mouth geometry is unreliable. Use a clearer, unobstructed portrait.")
    normal = np.array([-axis[1], axis[0]])/length
    for upper, lower in zip(upper_ids[1:-1], lower_ids[1:-1]):
        gap = float((vertices[lower, :2]-vertices[upper, :2]) @ normal)
        minimum = min(w, h)*.0006
        if gap < minimum:
            middle = (vertices[upper, :2]+vertices[lower, :2])/2
            vertices[upper, :2] = middle-normal*minimum/2
            vertices[lower, :2] = middle+normal*minimum/2
    outline = vertices[groups["outline"], :2]
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    if np.any(lo < 1) or hi[0] >= w - 1 or hi[1] >= h - 1:
        raise MediaError("Reference face is cut off. Include the full forehead, cheeks, and chin.")
    if min(hi - lo) < min(w, h) * 0.22:
        raise MediaError("Reference face is too small. Crop closer so the face occupies at least one quarter of the image.")
    for side in ("left", "right"):
        upper = vertices[groups[f"eye_{side}_upper"], 1]
        lower = vertices[groups[f"eye_{side}_lower"], 1]
        if float(np.max(lower - upper)) < min(w, h) * 0.007:
            raise MediaError("Reference eyes are closed or landmarks are unreliable. Use a sharp frontal portrait with both eyes open.")
    center = (lo + hi) / 2
    ring = []
    for angle in np.linspace(0, 2 * np.pi, 28, endpoint=False):
        point = center + (hi - lo) * [0.70 * np.cos(angle), 0.67 * np.sin(angle)]
        point = np.clip(point, [2, 2], [w - 3, h - 3])
        ring.append([point[0], point[1], 0.0])
    for x in np.linspace(0, w - 1, 7):
        ring.extend(([x, 0, 0], [x, h - 1, 0]))
    for y in np.linspace(0, h - 1, 7)[1:-1]:
        ring.extend(([0, y, 0], [w - 1, y, 0]))
    for point in ring:
        if np.min(np.linalg.norm(vertices[:, :2] - np.array(point[:2]), axis=1)) > 0.7:
            vertices = np.vstack((vertices, point))
    triangles = triangulate(vertices)
    mask = Image.new("L", (w * 2, h * 2), 0)
    x0, y0 = center - (hi - lo) * [0.65, 0.71]
    x1, y1 = center + (hi - lo) * [0.65, 0.62]
    ImageDraw.Draw(mask).ellipse((2*x0, 2*y0, 2*x1, 2*y1), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(min(w, h) * 0.035)).resize((w, h), Image.Resampling.LANCZOS)
    metadata = {**metadata, "profile_version": PROFILE_VERSION, "renderer_version": RENDERER_VERSION,
                "preparation_version": PREPARATION_VERSION, "face_vertex_count": len(SELECTED_IDS),
                "face_bbox": [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]}
    return ReferenceProfile(texture.copy(), vertices, triangles, groups, np.asarray(mask).astype(np.float32) / 255, metadata)


def prepare_reference(reference: Path, config: PortraitConfig | None = None,
                      model: Path | None = None, cache: Path | None = None,
                      use_cache: bool | None = None, refresh: bool = False) -> PreparedReference:
    start = perf_counter()
    config = config or PortraitConfig()
    reference = Path(reference)
    if use_cache is None:
        use_cache = cache is not None
    image = load_image(reference)
    key = reference_key(reference, config, model)
    path = (cache or cache_directory()) / (key + ".npz") if use_cache else None
    if path and path.is_file() and not refresh:
        profile = ReferenceProfile.load(path)
        if (profile.metadata.get("cache_key") != key
                or profile.metadata["reference_sha256"] != sha256_file(reference)
                or profile.size != (config.width, config.height)
                or not np.array_equal(profile.texture, texture_from_crop(image, profile.size, profile.metadata.get("source_crop")))):
            raise CodecError("Reference cache does not match the selected user image. Repeat with --refresh-cache; no cached appearance was used.")
        return PreparedReference(profile, True, path, (perf_counter() - start) * 1000)
    profile = prepare_image(image, config, model, sha256_file(reference))
    profile = ReferenceProfile(profile.texture, profile.vertices, profile.triangles, profile.groups,
                               profile.face_mask, {**profile.metadata, "cache_key": key,
                                                   "appearance_source": "provided_user_image",
                                                   "initialization_bytes": reference.stat().st_size})
    if path:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        profile.save(path)
    return PreparedReference(profile, False, path, (perf_counter() - start) * 1000)


def prepare_image(image: Image.Image, config: PortraitConfig, model: Path | None,
                  digest: str) -> ReferenceProfile:
    texture = fit_texture(image, (config.width, config.height))
    channels = select_channels("FULL")
    with FaceSemanticExtractor(channels, model) as extractor:
        state = extractor.extract(texture, 0)
        if not state.detected or extractor.last_landmarks is None:
            raise MediaError("No usable face found in reference. Use one well-lit, near-frontal face with open eyes and an unobstructed mouth.")
        landmarks = np.array([[p.x * config.width, p.y * config.height, p.z * config.width]
                              for p in extractor.last_landmarks])
        values = state.as_dict(channels)
        pose = {name: values[name] for name in ("yaw", "pitch", "roll")}
        if abs(pose["yaw"]) > 25 or abs(pose["pitch"]) > 20 or abs(pose["roll"]) > 25:
            raise MediaError("Reference orientation is too oblique. Use a near-frontal portrait with level eyes.")
        metadata = {"reference_sha256": digest,
                    "input_resolution": list(image.size), "reference_pose": pose,
                    "model_sha256": extractor.model_sha256, "geometry_source": "mediapipe",
                    "reference_expressions": {c.name: float(np.clip(values[c.name], 0, 1)) for c in channels if c.name not in pose},
                    "framing": config.framing}
    if config.framing == "face":
        texture, landmarks, crop = reference_crop(image, landmarks, (config.width, config.height))
        metadata["source_crop"] = crop
    profile = profile_from_landmarks(texture, landmarks, metadata)
    return profile
