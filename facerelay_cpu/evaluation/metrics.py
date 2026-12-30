from dataclasses import dataclass
import math
import numpy as np
from PIL import Image
from facerelay_cpu.errors import CodecError
from facerelay_cpu.renderer.portrait.topology import REGIONS
STABLE_IDS = (33, 133, 362, 263, 168, 6, 197)
REGION_IDS = {'face': tuple(sorted({i for region in REGIONS.values() for i in region})), 'mouth': tuple(sorted(set(REGIONS['lip_upper'] + REGIONS['lip_lower'] + REGIONS['mouth_upper'] + REGIONS['mouth_lower']))), 'eyes': tuple(sorted({i for key, region in REGIONS.items() if key.startswith('eye_') for i in region})), 'brows': tuple(sorted({i for key, region in REGIONS.items() if key.startswith('brow_') for i in region}))}

@dataclass(frozen=True)
class Similarity:
    matrix: np.ndarray
    translation: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points)[..., :2] @ self.matrix + self.translation

def similarity(source: np.ndarray, destination: np.ndarray) -> Similarity:
    source, destination = (np.asarray(source, dtype=float), np.asarray(destination, dtype=float))
    if source.shape != destination.shape or source.ndim != 2 or source.shape[1] != 2 or (len(source) < 3) or (not np.isfinite([source, destination]).all()):
        raise CodecError('Alignment requires matching finite 2D landmarks.')
    x, y = (source - source.mean(0), destination - destination.mean(0))
    denominator = float((x * x).sum())
    if denominator < 1e-12 or np.linalg.matrix_rank(x) < 2:
        raise CodecError('Alignment landmarks are degenerate.')
    u, singular, vt = np.linalg.svd(x.T @ y)
    correction = np.diag([1.0, 1.0 if np.linalg.det(u @ vt) > 0 else -1.0])
    scale = float((singular * np.diag(correction)).sum() / denominator)
    if scale <= 0:
        raise CodecError('Alignment has invalid scale.')
    matrix = scale * u @ correction @ vt
    return Similarity(matrix, destination.mean(0) - source.mean(0) @ matrix)

def correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = (np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    if len(a) < 3 or np.std(a) < 1e-09 or np.std(b) < 1e-09:
        return None
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1, 1))

def trajectory(a: np.ndarray, b: np.ndarray, times: np.ndarray, angular: bool=False) -> dict:
    a, b, times = (np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(times, dtype=float))
    if a.shape != b.shape or a.ndim != 1 or len(times) != len(a) or (not np.isfinite([a, b, times]).all()) or np.any(np.diff(times) <= 0):
        raise CodecError('Trajectory metrics require finite matched samples and strictly increasing timestamps.')
    if not len(a):
        return {'samples': 0, 'mae': None, 'rmse': None, 'correlation': None, 'derivative_mae_per_s': None}
    error = (b - a + 180) % 360 - 180 if angular else b - a
    if angular:
        a, b = (np.rad2deg(np.unwrap(np.deg2rad(a))), np.rad2deg(np.unwrap(np.deg2rad(b))))
    derivative = float(np.mean(np.abs(np.diff(b) / np.diff(times) - np.diff(a) / np.diff(times)))) if len(a) > 1 else None
    return {'samples': len(a), 'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.mean(error ** 2))), 'correlation': correlation(a, b), 'derivative_mae_per_s': derivative}

def aperture(points: np.ndarray, upper: tuple[int, ...], lower: tuple[int, ...]) -> float:
    a, b = (points[list(upper), :2], points[list(lower), :2])
    axis = a[-1] - a[0]
    width = float(np.linalg.norm(axis))
    if width <= 1e-08:
        raise CodecError('Aperture landmarks have zero width.')
    normal = np.array([-axis[1], axis[0]]) / width
    return float(np.abs((b[1:-1] - a[1:-1]) @ normal).mean())

def geometry_features(points: np.ndarray) -> dict[str, float]:
    points = np.asarray(points, dtype=float)
    if points.shape[0] < 468 or points.shape[1] < 2 or (not np.isfinite(points).all()):
        raise CodecError('Face metrics require at least 468 finite landmarks.')
    iod = float(np.linalg.norm(points[33, :2] - points[263, :2]))
    if iod < 1:
        raise CodecError('Face landmark normalization distance is too small.')
    mouth = aperture(points, REGIONS['mouth_upper'], REGIONS['mouth_lower'])
    width = float(np.linalg.norm(points[61, :2] - points[291, :2]))
    result = {'iod_px': iod, 'mouth_aperture_px': mouth, 'mouth_aperture_normalized': mouth / iod, 'mouth_width_normalized': width / iod}
    for side in ('left', 'right'):
        result[f'eye_{side}_aperture_normalized'] = aperture(points, REGIONS[f'eye_{side}_upper'], REGIONS[f'eye_{side}_lower']) / iod
    return result

def aligned_landmark_errors(source: np.ndarray, candidate: np.ndarray) -> tuple[dict, np.ndarray, Similarity]:
    transform = similarity(candidate[list(STABLE_IDS), :2], source[list(STABLE_IDS), :2])
    aligned = transform.apply(candidate)
    iod = geometry_features(source)['iod_px']
    errors = np.linalg.norm(aligned - source[:, :2], axis=1) / iod
    values = {region + '_nme': float(errors[list(ids)].mean()) for region, ids in REGION_IDS.items()}
    values['lip_contour_nme'] = float(errors[list(set(REGIONS['lip_upper'] + REGIONS['lip_lower']))].mean())
    values['mouth_corner_nme'] = float(errors[[61, 291]].mean())
    return (values, aligned, transform)

def blink_events(values: np.ndarray, times: np.ndarray, threshold: float=0.5) -> list[float]:
    active = np.asarray(values) >= threshold
    result = []
    start = None
    for i, value in enumerate(active):
        if value and start is None:
            start = i
        if start is not None and (not value or i == len(active) - 1):
            end = i + 1 if value else i
            peak = start + int(np.argmax(values[start:end]))
            result.append(float(times[peak]))
            start = None
    return result

def blink_scores(source: np.ndarray, candidate: np.ndarray, times: np.ndarray, threshold: float=0.5, tolerance_s: float=0.15) -> dict:
    a, b = (blink_events(source, times, threshold), blink_events(candidate, times, threshold))
    pairs = sorted(((abs(x - y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if abs(x - y) <= tolerance_s))
    used_a, used_b, timing = (set(), set(), [])
    for delay, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            timing.append(delay)
    matched = len(timing)
    precision, recall = (matched / len(b) if b else None, matched / len(a) if a else None)
    f1 = 2 * matched / (len(a) + len(b)) if a or b else None
    return {'threshold': threshold, 'tolerance_s': tolerance_s, 'source_events': len(a), 'candidate_events': len(b), 'matched_events': matched, 'precision': precision, 'recall': recall, 'f1': f1, 'timing_mae_ms': float(np.mean(timing) * 1000) if timing else None}

def psnr(a: np.ndarray, b: np.ndarray) -> float | None:
    error = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return 10 * math.log10(255 ** 2 / error) if error else None

def _gaussian(image: np.ndarray) -> np.ndarray:
    kernel = np.exp(-np.arange(-5, 6, dtype=float) ** 2 / (2 * 1.5 ** 2))
    kernel /= kernel.sum()
    x = np.pad(image, ((0, 0), (5, 5)), mode='reflect')
    x = sum((weight * x[:, i:i + image.shape[1]] for i, weight in enumerate(kernel)))
    y = np.pad(x, ((5, 5), (0, 0)), mode='reflect')
    return sum((weight * y[i:i + image.shape[0]] for i, weight in enumerate(kernel)))

def ssim(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or min(a.shape[:2]) < 11:
        raise CodecError('SSIM needs matched images at least 11 pixels per side.')
    a, b = (a.astype(float), b.astype(float))
    if a.ndim == 3:
        a, b = (a @ [0.299, 0.587, 0.114], b @ [0.299, 0.587, 0.114])
    mu_a, mu_b = (_gaussian(a), _gaussian(b))
    aa, bb = (np.maximum(_gaussian(a * a) - mu_a ** 2, 0), np.maximum(_gaussian(b * b) - mu_b ** 2, 0))
    ab = _gaussian(a * b) - mu_a * mu_b
    value = (2 * mu_a * mu_b + 6.5025) * (2 * ab + 58.5225) / ((mu_a ** 2 + mu_b ** 2 + 6.5025) * (aa + bb + 58.5225))
    return float(value[5:-5, 5:-5].mean())

def aligned_pixel_metrics(source: np.ndarray, candidate: np.ndarray, landmarks: np.ndarray, transform: Similarity) -> dict:
    inverse = np.linalg.inv(transform.matrix)
    offset = -transform.translation @ inverse
    coefficients = (inverse[0, 0], inverse[1, 0], offset[0], inverse[0, 1], inverse[1, 1], offset[1])
    if source.shape == candidate.shape and np.allclose(transform.matrix, np.eye(2), rtol=0, atol=1e-12) and (np.linalg.norm(transform.translation) < 1e-10):
        aligned = candidate
    else:
        aligned = np.asarray(Image.fromarray(candidate).transform((source.shape[1], source.shape[0]), Image.Transform.AFFINE, coefficients, Image.Resampling.BILINEAR))
    result = {}
    for region in ('face', 'mouth', 'eyes'):
        points = landmarks[list(REGION_IDS[region]), :2]
        lo, hi = (points.min(0), points.max(0))
        margin = np.maximum((hi - lo) * 0.12, 3)
        lo = np.maximum(np.floor(lo - margin).astype(int), 0)
        hi = np.minimum(np.ceil(hi + margin).astype(int), [source.shape[1], source.shape[0]])
        if np.any(hi - lo < 11):
            continue
        corners = np.array([[lo[0], lo[1]], [hi[0] - 1, lo[1]], [lo[0], hi[1] - 1], [hi[0] - 1, hi[1] - 1]]) @ inverse + offset
        if np.any(corners < 0) or np.any(corners > [candidate.shape[1] - 1, candidate.shape[0] - 1]):
            continue
        a, b = (source[lo[1]:hi[1], lo[0]:hi[0]], aligned[lo[1]:hi[1], lo[0]:hi[0]])
        result[region + '_aligned_psnr_db'] = psnr(a, b)
        result[region + '_aligned_ssim'] = ssim(a, b)
        result[region + '_pixel_identical'] = bool(np.array_equal(a, b))
    return result

def color_histogram_distance(a: np.ndarray, b: np.ndarray) -> float:
    distances = []
    for channel in range(3):
        pa = np.histogram(a[..., channel], bins=32, range=(0, 256))[0].astype(float)
        pb = np.histogram(b[..., channel], bins=32, range=(0, 256))[0].astype(float)
        pa /= max(pa.sum(), 1)
        pb /= max(pb.sum(), 1)
        distances.append(np.abs(pa - pb).sum() / 2)
    return float(np.mean(distances))
