import importlib.util
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.media.video import require_cv2
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile


class PiecewiseWarper:
    def __init__(self, profile: ReferenceProfile, backend: str = "auto") -> None:
        self.profile = profile
        self.width, self.height = profile.size
        self.yy, self.xx = np.mgrid[:self.height, :self.width].astype(np.float32)
        self.cv2 = require_cv2() if backend == "opencv" or (backend == "auto" and importlib.util.find_spec("cv2")) else None
        self.source_triangles = profile.vertices[profile.triangles, :2]
        self.backend = "opencv-cpu-remap" if self.cv2 is not None else "numpy-bilinear"

    def mapping(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if target.shape != self.profile.vertices.shape or not np.isfinite(target).all():
            raise CodecError("Warp target geometry is invalid or nonfinite.")
        map_x, map_y = self.xx.copy(), self.yy.copy()
        triangles = target[self.profile.triangles, :2]
        bounds_lo = np.maximum(np.floor(triangles.min(axis=1)).astype(int), 0)
        bounds_hi = np.minimum(np.ceil(triangles.max(axis=1)).astype(int), [self.width-1, self.height-1])
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        determinant = (b[:, 1]-c[:, 1])*(a[:, 0]-c[:, 0])+(c[:, 0]-b[:, 0])*(a[:, 1]-c[:, 1])
        if np.any(determinant <= 1e-8):
            raise CodecError("Portrait geometry contains an inverted triangle.")
        coefficients = np.column_stack(((b[:, 1]-c[:, 1])/determinant, (c[:, 0]-b[:, 0])/determinant,
                                        (c[:, 1]-a[:, 1])/determinant, (a[:, 0]-c[:, 0])/determinant))
        for lo, hi, center, coefficient, source in zip(bounds_lo, bounds_hi, c, coefficients, self.source_triangles):
            x0, y0 = lo
            x1, y1 = hi+1
            if x1 <= x0 or y1 <= y0:
                continue
            x = self.xx[y0:y1, x0:x1]-center[0]
            y = self.yy[y0:y1, x0:x1]-center[1]
            first = coefficient[0]*x+coefficient[1]*y
            second = coefficient[2]*x+coefficient[3]*y
            third = 1-first-second
            inside = (first >= -1e-5) & (second >= -1e-5) & (third >= -1e-5)
            sx = first*source[0, 0]+second*source[1, 0]+third*source[2, 0]
            sy = first*source[0, 1]+second*source[1, 1]+third*source[2, 1]
            np.copyto(map_x[y0:y1, x0:x1], sx, where=inside, casting="unsafe")
            np.copyto(map_y[y0:y1, x0:x1], sy, where=inside, casting="unsafe")
        return map_x, map_y

    def sample(self, texture: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
        if self.cv2 is not None:
            return self.cv2.remap(texture, map_x, map_y, self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REPLICATE)
        x = np.clip(map_x, 0, self.width-1)
        y = np.clip(map_y, 0, self.height-1)
        ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        jx, jy = np.minimum(ix+1, self.width-1), np.minimum(iy+1, self.height-1)
        fx, fy = x-ix, y-iy
        if texture.ndim == 3:
            fx, fy = fx[..., None], fy[..., None]
        top = texture[iy, ix]*(1-fx) + texture[iy, jx]*fx
        bottom = texture[jy, ix]*(1-fx) + texture[jy, jx]*fx
        value = top*(1-fy) + bottom*fy
        return np.clip(np.rint(value), 0, 255).astype(np.uint8) if texture.dtype == np.uint8 else value.astype(np.float32)

    def warp(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        map_x, map_y = self.mapping(target)
        return self.sample(self.profile.texture, map_x, map_y), map_x, map_y
