import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from facerelay_cpu.renderer.portrait.profile import ReferenceProfile


class PortraitCompositor:
    def __init__(self, profile: ReferenceProfile, background: str, shading: bool = True) -> None:
        self.profile, self.background = profile, background
        self.shading = shading
        self.width, self.height = profile.size
        upper = profile.points("mouth_upper")[:, :2]
        lower = profile.points("mouth_lower")[:, :2]
        self.reference_aperture = float(np.mean(np.linalg.norm(lower[2:-2]-upper[2:-2], axis=1)))
        lip = profile.points("lip_lower")[:, :2].mean(axis=0).astype(int)
        x, y = np.clip(lip, [3, 3], [self.width-4, self.height-4])
        local = np.median(profile.texture[y-3:y+4, x-3:x+4], axis=(0, 1)).astype(float)
        self.cavity_color = np.clip(local * [0.21, 0.14, 0.16], [18, 8, 10], [49, 26, 30])
        self.tongue_color = np.clip(local * [.52, .33, .38], [40, 15, 22], [100, 48, 55])
        self.blurred = np.asarray(Image.fromarray(profile.texture).filter(ImageFilter.GaussianBlur(12))).copy()

    def mouth(self, frame: np.ndarray, target: np.ndarray, aperture: float) -> np.ndarray:
        extra = max(0.0, aperture-self.reference_aperture)
        if extra < .15:
            return frame
        upper = target[self.profile.groups["mouth_upper"], :2]
        lower = target[self.profile.groups["mouth_lower"], :2]
        polygon = np.concatenate((upper, lower[-2:0:-1]))
        center = polygon.mean(axis=0)
        polygon = center + (polygon-center)*[.98, .88]
        lo = np.maximum(np.floor(polygon.min(axis=0)-3).astype(int), 0)
        hi = np.minimum(np.ceil(polygon.max(axis=0)+4).astype(int), [self.width, self.height])
        x0, y0 = lo
        x1, y1 = hi
        if x1 <= x0 or y1 <= y0:
            return frame
        mask = Image.new("L", ((x1-x0)*4, (y1-y0)*4), 0)
        points = [tuple(v) for v in ((polygon-lo)*4)]
        ImageDraw.Draw(mask).polygon(points, fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(1.5)).resize((x1-x0, y1-y0), Image.Resampling.LANCZOS)
        alpha = np.asarray(mask, dtype=np.float32)/255 * min(1, extra/1.5)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx = (xx-center[0]) / max(np.ptp(polygon[:, 0])*.5, 1)
        ny = (yy-center[1]) / max(np.ptp(polygon[:, 1])*.5, 1)
        tongue = np.exp(-3*nx*nx-6*(ny-.75)**2)[..., None] * .33
        cavity = self.cavity_color*(1-tongue) + self.tongue_color*tongue
        if self.shading:
            depth = np.exp(-2.0*nx*nx-1.3*(ny+.25)**2)
            rim = np.clip(nx*nx+ny*ny, 0, 1)
            cavity = cavity*(.82+.18*rim[..., None])
            cavity += self.tongue_color[None, None, :]*np.exp(-3*nx*nx-10*(ny-.6)**2)[..., None]*.12
            cavity -= self.cavity_color[None, None, :]*depth[..., None]*.06
        part = frame[y0:y1, x0:x1].astype(float)
        frame[y0:y1, x0:x1] = np.clip(np.rint(part*(1-alpha[..., None])+cavity*alpha[..., None]), 0, 255).astype(np.uint8)
        return frame

    def compose(self, frame: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self.background == "reference":
            return frame
        alpha = np.clip(mask if mask is not None else self.profile.face_mask, 0, 1)[..., None]
        background = self.blurred if self.background == "blur" else np.full_like(frame, (230, 234, 238))
        return np.clip(np.rint(frame*alpha+background*(1-alpha)), 0, 255).astype(np.uint8)
