"""Renderer of release 0.4: a learned linear deformation basis, rigid head shift, scale and in-plane rotation.

The basis maps 35 features (33 control differences and three squares, minus roll) to displacements of the face
mesh in units of the portrait's eye distance. It was fitted by ridge regression on landmarks of 24 people.
Rigid motion is applied to the whole frame, so the background moves with the head.
"""
from pathlib import Path
from time import perf_counter
import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.media.video import require_cv2
from facerelay_cpu.perception.channels import EXPRESSION_NAMES
from facerelay_cpu.renderer.portrait.compositor import PortraitCompositor
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.topology import SELECTED_IDS, constrain_mesh

CONTROLS = EXPRESSION_NAMES + ("yaw", "pitch", "roll", "shiftX", "shiftY", "logScale")
SQUARED = tuple(EXPRESSION_NAMES.index(n) for n in ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen"))
STABLE = tuple(SELECTED_IDS.index(i) for i in (33, 133, 362, 263, 168, 6, 197))
LIMITS = np.array([1.0] * 31 + [35, 30, 35, 0.8, 0.8, 0.35])
BASIS_PATH = Path(__file__).parent / "data" / "basis_v4.npz"


def features(state: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Works on one state or on an array of states."""
    state = np.asarray(state, float)
    difference = state[..., :33] - reference[:33]
    difference = difference / np.r_[np.ones(31), 30, 30]
    return np.concatenate((difference, state[..., SQUARED] ** 2 - reference[list(SQUARED)] ** 2), -1)


class LearnedRenderer:
    def __init__(self, profile: ReferenceProfile, reference: np.ndarray, basis: np.ndarray | None = None,
                 eyelid_gain: float | None = None, mouth_gain: float | None = None, rigid: bool = True) -> None:
        self.cv2 = require_cv2()
        with np.load(BASIS_PATH, allow_pickle=False) as data:
            self.basis = np.asarray(data["B"] if basis is None else basis, float)
            eyelid_gain = float(data["eyelid_gain"]) if eyelid_gain is None else eyelid_gain
            mouth_gain = float(data["mouth_gain"]) if mouth_gain is None else mouth_gain
        self.reference = np.asarray(reference, float)
        if self.reference.shape != (len(CONTROLS),) or self.basis.shape != (36, 2 * len(SELECTED_IDS)):
            raise CodecError("The learned renderer needs a 37-control reference state and a matching basis.")
        self.profile, self.rigid = profile, rigid
        self.vertices = profile.vertices[:, :2].copy()
        self.count = len(SELECTED_IDS)
        eyes = [SELECTED_IDS.index(i) for i in (33, 263)]
        self.eye_distance = float(np.linalg.norm(self.vertices[eyes[0]] - self.vertices[eyes[1]]))
        self.pivot = self.vertices[list(STABLE)].mean(0)
        self.compositor = PortraitCompositor(profile, "reference", True)
        self.width, self.height = profile.size
        self.pairs = []
        for upper, lower, gain in (("eye_left_upper", "eye_left_lower", eyelid_gain), ("eye_right_upper", "eye_right_lower", eyelid_gain),
                                   ("mouth_upper", "mouth_lower", mouth_gain)):
            self.pairs.append((np.array(profile.groups[upper][1:-1]), np.array(profile.groups[lower][1:-1]), gain))
        yy, xx = np.mgrid[:self.height, :self.width]
        self.xx, self.yy = xx.astype(np.float32), yy.astype(np.float32)
        t = profile.triangles
        self.corners = self.vertices[t]
        self.last_timings: dict[str, float] = {}

    def geometry(self, state: np.ndarray) -> np.ndarray:
        displacement = (features(state, self.reference) @ self.basis).reshape(-1, 2) * self.eye_distance
        target = self.vertices.copy()
        target[:self.count] += displacement
        for upper, lower, gain in self.pairs:
            gap0 = self.vertices[lower] - self.vertices[upper]
            gap = target[lower] - target[upper]
            size0 = np.maximum(np.linalg.norm(gap0, axis=1), 1e-6)
            along = (gap * gap0).sum(1) / size0
            wanted = np.maximum(size0 + gain * (along - size0), np.maximum(0.06 * size0, 0.12))
            change = ((wanted - along) / size0)[:, None] * gap0
            is_eye = upper[0] != self.pairs[2][0][0]
            target[upper] -= change * (0.8 if is_eye else 0.15)
            target[lower] += change * (0.2 if is_eye else 0.85)
        safe, _ = constrain_mesh(self.vertices, target, self.profile.triangles)
        return safe

    def similarity(self, state: np.ndarray) -> np.ndarray:
        """2 x 3 matrix that moves the frame rigidly from the portrait pose to the sent pose."""
        shift = state[34:36] - self.reference[34:36]
        scale = np.exp(state[36] - self.reference[36])
        angle = np.radians(state[33] - self.reference[33]) * -1.0
        c, s = scale * np.cos(angle), scale * np.sin(angle)
        matrix = np.array([[c, -s], [s, c]])
        return np.c_[matrix, self.pivot + shift * self.eye_distance - matrix @ self.pivot]

    def render(self, state: np.ndarray) -> np.ndarray:
        start = perf_counter()
        state = np.asarray(state, float)
        if state.shape != self.reference.shape or not np.isfinite(state).all():
            raise CodecError("Invalid 37-control state.")
        state = self.reference + np.clip(state - self.reference, -LIMITS, LIMITS)
        target = self.geometry(state)
        shaped = perf_counter()
        corners = target[self.profile.triangles]
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        inverse = np.linalg.inv(np.stack((a - c, b - c), -1))
        source = np.stack((self.corners[:, 0] - self.corners[:, 2], self.corners[:, 1] - self.corners[:, 2]), -1) @ inverse
        offset = self.corners[:, 2] - np.einsum("nij,nj->ni", source, c)
        labels = np.zeros((self.height, self.width), np.int16)
        fixed = np.rint(corners * 256).astype(np.int32)
        for index, triangle in enumerate(fixed, 1):
            self.cv2.fillConvexPoly(labels, triangle, index, self.cv2.LINE_8, 8)
        table = np.zeros((len(corners) + 1, 6), np.float32)
        table[0] = (1, 0, 0, 0, 1, 0)
        table[1:] = np.c_[source[:, 0], offset[:, 0], source[:, 1], offset[:, 1]]
        coefficient = table[labels]
        map_x = coefficient[..., 0] * self.xx + coefficient[..., 1] * self.yy + coefficient[..., 2]
        map_y = coefficient[..., 3] * self.xx + coefficient[..., 4] * self.yy + coefficient[..., 5]
        frame = self.cv2.remap(self.profile.texture, map_x, map_y, self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REPLICATE)
        warped = perf_counter()
        upper, lower = self.pairs[2][:2]
        aperture = float(np.linalg.norm(target[lower][1:-1] - target[upper][1:-1], axis=1).mean())
        frame = self.compositor.mouth(frame, target, aperture)
        if self.rigid:
            frame = self.cv2.warpAffine(frame, self.similarity(state), (self.width, self.height), flags=self.cv2.INTER_LINEAR,
                                        borderMode=self.cv2.BORDER_REPLICATE)
        end = perf_counter()
        self.last_timings = {"geometry_ms": (shaped - start) * 1e3, "warp_ms": (warped - shaped) * 1e3, "render_ms": (end - start) * 1e3}
        return frame
