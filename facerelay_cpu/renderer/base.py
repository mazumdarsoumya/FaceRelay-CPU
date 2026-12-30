from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from facerelay_cpu.perception.channels import Channel, ChannelKind
from facerelay_cpu.perception.semantic_state import SemanticState


@lru_cache(maxsize=32)
def font(size: int = 15) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


@dataclass
class BaseRenderer:
    channels: tuple[Channel, ...]
    width: int = 640
    height: int = 480

    def render(self, state: SemanticState) -> np.ndarray:
        canvas = Image.new("RGB", (self.width, self.height), "#101d30")
        draw = ImageDraw.Draw(canvas)
        draw.text((18, 14), "DECODED SEMANTIC CONTROLS", font=font(20), fill="#e7f2ff")
        columns = 2 if len(self.channels) > 24 else 1
        rows = (len(self.channels) + columns - 1) // columns
        line_height = min(24, (self.height - 80) // max(rows, 1))
        column_width = self.width // columns
        for index, (channel, value) in enumerate(zip(self.channels, state.values)):
            column, row = divmod(index, rows)
            x, y = 16 + column * column_width, 52 + row * line_height
            name = channel.name
            draw.text((x, y), f"{name} {value:.2f}", font=font(10 if columns == 2 else 13), fill="#e7f2ff")
            fraction = (value - channel.minimum) / (channel.maximum - channel.minimum)
            bx = x + column_width - 95
            draw.rectangle((bx, y + 3, bx + 72, y + 10), fill="#243650")
            draw.rectangle((bx, y + 3, bx + round(72 * fraction), y + 10), fill="#39d7bd" if channel.kind == ChannelKind.EXPRESSION else "#ffcc70")
        draw.text((18, self.height - 25), "Semantic values only | no source pixels", font=font(13), fill="#9fb5d0")
        return np.asarray(canvas).copy()
