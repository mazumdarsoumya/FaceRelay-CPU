import numpy as np

from facerelay_cpu.errors import CodecError


REGIONS = {
    "outline": (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109),
    "lip_upper": (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291),
    "lip_lower": (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291),
    "mouth_upper": (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308),
    "mouth_lower": (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308),
    "eye_right_upper": (33, 246, 161, 160, 159, 158, 157, 173, 133),
    "eye_right_lower": (33, 7, 163, 144, 145, 153, 154, 155, 133),
    "eye_left_upper": (263, 466, 388, 387, 386, 385, 384, 398, 362),
    "eye_left_lower": (263, 249, 390, 373, 374, 380, 381, 382, 362),
    "brow_right": (46, 53, 52, 65, 55),
    "brow_right_top": (70, 63, 105, 66, 107),
    "brow_left": (276, 283, 282, 295, 285),
    "brow_left_top": (300, 293, 334, 296, 336),
    "anchors": (1, 2, 4, 5, 6, 168, 197, 195, 94, 19, 97, 326, 327, 98,
                50, 101, 205, 187, 207, 206, 203, 36, 280, 330, 425, 411, 427, 426, 423, 266,
                151, 9, 8, 200, 199, 18, 32, 262, 208, 428),
}
SELECTED_IDS = tuple(sorted({i for group in REGIONS.values() for i in group}))


def signed_areas(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    p = points[triangles, :2]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def triangulate(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)[:, :2]
    if len(points) < 3 or not np.isfinite(points).all():
        raise CodecError("A facial mesh needs at least three finite vertices.")
    if len(np.unique(np.round(points, 5), axis=0)) != len(points):
        raise CodecError("Reference landmarks overlap. Use a sharper, frontal portrait with visible eyes and lips.")
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()), 1.0) * 32
    extended = np.vstack((points, center + [[-radius, -radius], [radius, -radius], [0, radius]]))
    n = len(points)
    triangles = [(n, n + 1, n + 2)]
    for index in range(n):
        tri = np.asarray(triangles)
        p = extended[tri] - extended[index]
        squared = (p * p).sum(axis=2)
        det = (squared[:, 0] * (p[:, 1, 0] * p[:, 2, 1] - p[:, 1, 1] * p[:, 2, 0])
               - squared[:, 1] * (p[:, 0, 0] * p[:, 2, 1] - p[:, 0, 1] * p[:, 2, 0])
               + squared[:, 2] * (p[:, 0, 0] * p[:, 1, 1] - p[:, 0, 1] * p[:, 1, 0]))
        bad = det > 1e-7
        edges: dict[tuple[int, int], int] = {}
        for a, b, c in tri[bad]:
            for edge in ((a, b), (b, c), (c, a)):
                key = tuple(sorted(map(int, edge)))
                edges[key] = edges.get(key, 0) + 1
        triangles = [tuple(map(int, t)) for t in tri[~bad]]
        for (a, b), count in sorted(edges.items()):
            if count == 1:
                cross = np.linalg.det(np.array([extended[b] - extended[a], extended[index] - extended[a]]))
                if abs(cross) > 1e-8:
                    triangles.append((a, b, index) if cross > 0 else (b, a, index))
    result = np.array(sorted(t for t in triangles if max(t) < n), dtype=np.int32)
    if result.ndim != 2 or result.shape[1] != 3 or np.any(signed_areas(points, result) <= 1e-8):
        raise CodecError("Reference facial triangulation failed. Try a clearer frontal reference.")
    return result


def constrain_mesh(reference: np.ndarray, target: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, float]:
    original_area = signed_areas(reference, triangles)
    displacement = target - reference
    if np.all(signed_areas(target, triangles) / original_area >= 0.018):
        return target.copy(), 1.0
    low, high = 0.0, 1.0
    for _ in range(20):
        scale = (low+high)/2
        ratios = signed_areas(reference+displacement*scale, triangles) / original_area
        if np.all(ratios >= 0.018):
            low = scale
        else:
            high = scale
    return reference+displacement*low, low
