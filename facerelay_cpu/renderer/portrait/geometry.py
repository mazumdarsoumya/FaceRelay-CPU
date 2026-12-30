import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.pose import pose_to_matrix
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.topology import constrain_mesh


def smoothstep(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3 - 2 * value)


class SemanticGeometry:
    def __init__(self, profile: ReferenceProfile, config: PortraitConfig) -> None:
        self.profile, self.config = profile, config
        self.reference = profile.vertices
        box = np.array(profile.metadata["face_bbox"])
        self.face_width, self.face_height = box[2:] - box[:2]
        self.center = (box[2:] + box[:2]) / 2
        self.groups = {name: np.array(ids) for name, ids in profile.groups.items()}
        self.fields = {}
        for name, ids in self.groups.items():
            if name.startswith("eye_"):
                radii = [self.face_width * 0.055, self.face_height * 0.045]
            elif name.startswith("brow_"):
                radii = [self.face_width * 0.075, self.face_height * 0.055]
            else:
                radii = [self.face_width * 0.14, self.face_height * 0.10]
            delta = (self.reference[:, None, :2] - self.reference[ids, :2]) / radii
            weights = np.exp(-2.0 * (delta * delta).sum(axis=2))
            weights[weights < 0.005] = 0
            self.fields[name] = weights
        x, y = self.reference[:, 0], self.reference[:, 1]
        mouth_y = self.reference[self.groups["mouth_upper"], 1].mean()
        self.jaw_weight = smoothstep((y - mouth_y + 0.025*self.face_height) / (0.13*self.face_height))
        self.jaw_weight *= np.exp(-((x - self.center[0]) / (0.62*self.face_width))**4)
        ellipse = ((self.reference[:, :2] - self.center) / [self.face_width * .55, self.face_height * .55])
        self.pose_weight = 1 - smoothstep((np.linalg.norm(ellipse, axis=1) - 0.95) / 0.55)
        self.pose_weight[:profile.metadata["face_vertex_count"]] = 1
        self.jaw_weight[profile.metadata["face_vertex_count"]:] *= self.pose_weight[profile.metadata["face_vertex_count"]:]

        baseline = profile.metadata.get("reference_expressions", {}) if config.reference_relative else {}
        self.reference_controls = baseline
        self.expression_origin = self._expression_target(baseline)-self.reference if baseline else np.zeros_like(self.reference)

    def _feature(self, movements: list[tuple[str, np.ndarray]], name: str, movement: np.ndarray) -> None:
        movements.append((name, movement))

    def _expression_target(self, controls: dict[str, float]) -> np.ndarray:
        if any(not np.isfinite(v) for v in controls.values()):
            raise CodecError("Portrait semantic controls must be finite.")
        gain = self.config.expression_gain
        def value(name: str) -> float:
            group = self.config.jaw_gain if name.startswith("jaw") else self.config.smile_gain if name.startswith(("mouthSmile", "mouthFrown")) else self.config.mouth_gain if name.startswith("mouth") else self.config.brow_gain if name.startswith("brow") else 1.0
            return float(np.clip(controls.get(name, 0.0), 0, 1)) * gain * group
        target = self.reference.copy()
        movements = []
        fw, fh = self.face_width, self.face_height
        close = float(np.clip(controls.get("mouthClose", 0), 0, 1))
        jaw = value("jawOpen") * (1 - close)
        press = (value("mouthPressLeft") + value("mouthPressRight")) / 2
        jaw *= 1 - 0.6 * press
        target[:, 1] += self.jaw_weight * jaw * fh * 0.085
        target[:, 0] += self.jaw_weight * (value("jawLeft") - value("jawRight")) * fw * 0.045
        target[:, 2] -= self.jaw_weight * value("jawForward") * fw * 0.025
        mouth_ids = np.unique(np.concatenate([self.groups[n] for n in ("lip_upper", "lip_lower", "mouth_upper", "mouth_lower")]))
        mouth_center = self.reference[mouth_ids, :2].mean(axis=0)
        mouth_half = np.ptp(self.reference[self.groups["lip_upper"], 0]) / 2
        shrink = .32 * value("mouthPucker") + .16 * value("mouthFunnel")
        horizontal = value("mouthRight") - value("mouthLeft")
        for name in ("lip_upper", "lip_lower", "mouth_upper", "mouth_lower"):
            ids = self.groups[name]
            points = self.reference[ids, :2]
            u = np.clip((points[:, 0] - mouth_center[0]) / max(mouth_half, 1), -1, 1)
            shape = np.clip(1-u*u, 0, 1)
            left, right = (1+u)/2, (1-u)/2
            smile = left*value("mouthSmileLeft") + right*value("mouthSmileRight")
            frown = left*value("mouthFrownLeft") + right*value("mouthFrownRight")
            stretch = left*value("mouthStretchLeft") + right*value("mouthStretchRight")
            dx = -(points[:, 0] - mouth_center[0])*shrink
            dx += u*fw*(.04*stretch + .016*smile) - horizontal*fw*.035
            dx += (value("jawLeft")-value("jawRight"))*fw*.025*shape
            dy = (-.038*smile + .027*frown)*fh*(.18 + .82*np.abs(u)**1.2)
            opening = jaw + .18*value("mouthFunnel")
            if name.endswith("lower"):
                dy += fh * .086 * opening * shape
                dy += fh*.027*(left*value("mouthLowerDownLeft") + right*value("mouthLowerDownRight"))*shape
                dy -= fh*.009*value("mouthShrugLower")*shape
            else:
                dy -= fh * .009 * opening * shape
                dy -= fh*.024*(left*value("mouthUpperUpLeft") + right*value("mouthUpperUpRight"))*shape
                dy -= fh*.009*value("mouthShrugUpper")*shape
            dy -= (points[:, 1]-mouth_center[1])*(press*.45+close*.85)*shape
            roll_name = "mouthRollLower" if name.endswith("lower") else "mouthRollUpper"
            if name.startswith("lip_"):
                inner = self.reference[self.groups["mouth_lower" if name.endswith("lower") else "mouth_upper"], :2]
                dy += (inner[:, 1]-points[:, 1])*value(roll_name)*.45
            movement = np.column_stack((dx, dy))
            self._feature(movements, name, movement)
        for side, suffix in (("left", "Left"), ("right", "Right")):
            upper_name, lower_name = f"eye_{side}_upper", f"eye_{side}_lower"
            upper, lower = self.reference[self.groups[upper_name], :2], self.reference[self.groups[lower_name], :2]
            gap = lower[:, 1]-upper[:, 1]
            blink = float(np.clip(controls.get("eyeBlink"+suffix, 0)*self.config.blink_gain, 0, 1))
            blink = 1-(1-blink)**self.config.blink_response
            squint = value("eyeSquint"+suffix)*(1-blink)
            wide = value("eyeWide"+suffix)*(1-blink)
            reference_blink = self.profile.metadata.get("reference_expressions", {}).get("eyeBlink"+suffix, 0.0) if self.config.reference_relative else 0.0
            reference_blink = 1-(1-float(np.clip(reference_blink*self.config.blink_gain,0,1)))**self.config.blink_response
            blink /= max(1-.97*reference_blink, .15)
            upper_delta = gap*(.79*blink + .18*squint - .30*wide)
            lower_delta = gap*(-.18*blink - .38*squint + .12*wide)
            self._feature(movements, upper_name, np.column_stack((np.zeros_like(gap), upper_delta)))
            self._feature(movements, lower_name, np.column_stack((np.zeros_like(gap), lower_delta)))
            for name in (f"brow_{side}", f"brow_{side}_top"):
                ids = self.groups[name]
                t = np.linspace(0, 1, len(ids))
                dy = fh*(.026*value("browDown"+suffix) - .039*value("browOuterUp"+suffix)*(1-t)**1.4
                         - .037*value("browInnerUp")*t**1.4)
                self._feature(movements, name, np.column_stack((np.zeros_like(dy), dy)))
            sneer_center = self.reference[self.groups["anchors"][:3], :2].mean(axis=0)
            sign = 1 if side == "left" else -1
            nose_weight = np.exp(-((self.reference[:, 0]-sneer_center[0]-sign*fw*.075)/(fw*.09))**2
                                 - ((self.reference[:, 1]-sneer_center[1])/(fh*.075))**2)
            target[:, 1] -= nose_weight * value("noseSneer"+suffix) * fh*.013
        baseline = target[:, :2] - self.reference[:, :2]
        accumulated = np.zeros_like(baseline)
        total = np.zeros((len(target), 1))
        for name, movement in movements:
            weights = self.fields[name]
            accumulated += weights @ (movement-baseline[self.groups[name]])
            total += weights.sum(axis=1, keepdims=True)
        target[:, :2] += accumulated/np.maximum(total, 1)
        for name, movement in movements:
            target[self.groups[name], :2] = self.reference[self.groups[name], :2]+movement
        return target

    def target(self, controls: dict[str, float]) -> tuple[np.ndarray, dict]:
        target = self._expression_target({**self.reference_controls, **controls})-self.expression_origin
        if self.reference_controls:
            upper, lower = self.groups["mouth_upper"], self.groups["mouth_lower"]
            axis = target[upper[-1], :2]-target[upper[0], :2]
            normal = np.array([-axis[1],axis[0]])/max(np.linalg.norm(axis),1e-6)
            gap = (target[lower,:2]-target[upper,:2])@normal
            correction = np.maximum(min(self.profile.size)*.0006-gap,0)
            correction[[0,-1]] = 0
            target[lower,:2] += correction[:,None]*normal
            target[self.groups["lip_lower"],:2] += correction[:,None]*normal
        angles = {name: float(np.clip(controls.get(name, 0)*self.config.pose_gain, -limit, limit)) for name, limit in
                  (("yaw", self.config.yaw_limit), ("pitch", self.config.pitch_limit), ("roll", self.config.roll_limit))}
        base = np.column_stack((target[:, 0]-self.center[0], -(target[:, 1]-self.center[1]), -target[:, 2]))
        rotated = base @ pose_to_matrix(**angles).T
        distance = 3.5*self.face_width
        projected = rotated[:, :2]*distance/np.maximum(distance-rotated[:, 2:3], distance*.65)
        unrotated = base[:, :2]*distance/np.maximum(distance-base[:, 2:3], distance*.65)
        change = (projected-unrotated)*[1, -1]
        target[:, :2] += change*self.pose_weight[:, None]
        target[:, 2] = -rotated[:, 2]
        safe, scale = constrain_mesh(self.reference, target, self.profile.triangles)
        upper = safe[self.groups["mouth_upper"], :2]
        lower = safe[self.groups["mouth_lower"], :2]
        mouth_aperture = float(np.mean(np.linalg.norm(lower[2:-2]-upper[2:-2], axis=1)))
        eye_apertures = {side: float(np.mean(np.linalg.norm(
            safe[self.groups[f"eye_{side}_upper"]][1:-1, :2] - safe[self.groups[f"eye_{side}_lower"]][1:-1, :2], axis=1)))
                        for side in ("left", "right")}
        return safe, {"pose_degrees": angles, "geometry_scale": scale, "mouth_aperture_px": mouth_aperture,
                      "eye_aperture_px": eye_apertures}
