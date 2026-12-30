import numpy as np
from PIL import Image, ImageDraw

from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.avatar2d import Avatar2DRenderer
from facerelay_cpu.renderer.base import BaseRenderer, font


class Dashboard:
    def __init__(self, channels: tuple, renderer: str = "avatar") -> None:
        self.sender_renderer = BaseRenderer(channels, 480, 360)
        renderer_class = Avatar2DRenderer if renderer == "avatar" else BaseRenderer
        self.receiver_renderer = renderer_class(channels, 480, 360)

    def render(self, source: np.ndarray | None, sender: SemanticState, receiver: SemanticState,
               statistics: list[str]) -> np.ndarray:
        canvas = Image.new("RGB", (960, 760), "#0a1322")
        draw = ImageDraw.Draw(canvas)
        if source is not None:
            panel = Image.fromarray(source)
            panel.thumbnail((480, 320))
            canvas.paste(panel, ((480 - panel.width) // 2, 35 + (320 - panel.height) // 2))
        else:
            draw.text((32, 110), "SYNTHETIC SEMANTIC SEQUENCE", font=font(18), fill="#39d7bd")
            draw.text((32, 150), "No camera or face perception was used.", font=font(16), fill="#9fb5d0")
        draw.text((18, 10), "SOURCE / LOCAL SENDER ONLY", font=font(18), fill="#e7f2ff")
        canvas.paste(Image.fromarray(self.sender_renderer.render(sender)), (480, 0))
        draw.rectangle((480, 0, 959, 42), fill="#101d30")
        draw.text((498, 14), "SENDER SEMANTICS", font=font(18), fill="#e7f2ff")
        canvas.paste(Image.fromarray(self.receiver_renderer.render(receiver)), (0, 380))
        draw.text((500, 388), "LOCAL STREAM STATISTICS", font=font(18), fill="#e7f2ff")
        for index, line in enumerate(statistics[:15]):
            draw.text((500, 427 + index * 20), line, font=font(13), fill="#b8d0e9")
        return np.asarray(canvas).copy()
