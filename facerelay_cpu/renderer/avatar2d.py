import math
import numpy as np
from PIL import Image, ImageDraw

from facerelay_cpu.perception.pose import pose_to_matrix
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.base import BaseRenderer, font


class Avatar2DRenderer(BaseRenderer):
    def render(self, state: SemanticState) -> np.ndarray:
        values = state.as_dict(self.channels)
        value = lambda name: values.get(name, 0.0)
        canvas = Image.new("RGB", (self.width, self.height), "#101d30")
        draw = ImageDraw.Draw(canvas)
        rotation = pose_to_matrix(value("yaw"), value("pitch"), value("roll"))
        scale = min(self.width / 4.2, self.height / 3.8)

        def project(points: list[tuple]) -> list[tuple[int, int]]:
            coordinates = np.asarray(points) @ rotation.T
            return [(round(self.width / 2 + scale * x), round(self.height / 2 + scale * y)) for x, y, _ in coordinates]

        def ellipse(cx: float, cy: float, rx: float, ry: float, depth: float = 0.0) -> list[tuple[int, int]]:
            return project([(cx + rx * math.cos(a), cy + ry * math.sin(a), depth) for a in np.linspace(0, 2 * math.pi, 65)])

        draw.text((18, 14), "RECEIVER / SCHEMATIC AVATAR", font=font(19), fill="#e7f2ff")
        face = ellipse(0, 0, 0.9, 1.25, 0)
        draw.polygon(face, fill="#ecd6b8")
        draw.line(face, fill="#6bbdb2", width=3)
        for side, cx in (("Left", -0.34), ("Right", 0.34)):
            opening = max(0.025, 0.12 * (1 - value("eyeBlink" + side)) * (1 - 0.6 * value("eyeSquint" + side)) + 0.07 * value("eyeWide" + side))
            draw.polygon(ellipse(cx, -0.28, 0.18, opening, 0.18), fill="white")
            pupil_x = cx + 0.08 * (value("eyeLookOut" + side) - value("eyeLookIn" + side)) * (-1 if side == "Left" else 1)
            if opening > 0.04:
                draw.polygon(ellipse(pupil_x, -0.28, 0.055, min(0.065, opening), 0.20), fill="#142334")
            brow_y = -0.57 - 0.18 * value("browInnerUp") - 0.15 * value("browOuterUp" + side) + 0.15 * value("browDown" + side)
            draw.line(project([(cx - 0.19, brow_y, 0.17), (cx, brow_y - 0.03, 0.17), (cx + 0.19, brow_y, 0.17)]), fill="#473a35", width=5)
        jaw = value("jawOpen") * (1 - 0.7 * value("mouthClose"))
        pucker = value("mouthPucker")
        smile = (value("mouthSmileLeft") + value("mouthSmileRight")) / 2
        width = 0.30 + 0.16 * smile - 0.17 * pucker + 0.04 * (value("mouthStretchLeft") + value("mouthStretchRight"))
        height = 0.025 + 0.25 * jaw + 0.07 * value("mouthFunnel")
        center = 0.53 + 0.07 * jaw
        mouth = ellipse(0.10 * (value("jawRight") - value("jawLeft")), center, width, height, 0.23)
        draw.polygon(mouth, fill="#683c45")
        draw.line(mouth, fill="#ba6c70", width=3)
        if jaw > 0.25:
            draw.line(project([(-width * 0.7, center - height * 0.4, 0.24), (width * 0.7, center - height * 0.4, 0.24)]), fill="#fff1df", width=4)
        draw.line(project([(0, -0.12, 0.18), (0.08, 0.15, 0.42), (-0.08, 0.18, 0.22)]), fill="#ac8d72", width=3)
        draw.text((18, self.height - 47), f"Yaw {value('yaw'):+.1f}  Pitch {value('pitch'):+.1f}  Roll {value('roll'):+.1f} deg", font=font(14), fill="#ffcc70")
        draw.text((18, self.height - 25), "Decoded controls | illustrative, non-photorealistic", font=font(13), fill="#9fb5d0")
        return np.asarray(canvas).copy()
