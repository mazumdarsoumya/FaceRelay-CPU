import numpy as np

from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer


def run_portrait_selftest() -> dict:
    config = PortraitConfig(width=96, height=96, smoothing="none", velocity_limit=0, backend="numpy")
    profile = fixture_profile(config)
    channels = select_channels("EXPRESSION_POSE")
    values = np.zeros(len(channels))
    with ReferenceRenderer(profile, channels, config) as renderer:
        neutral = renderer.render(SemanticState(values, 0))
        before = renderer.last_info["mouth_aperture_px"]
        values[[c.name for c in channels].index("jawOpen")] = .6
        opened = renderer.render(SemanticState(values, 33333))
        if opened.shape != (96, 96, 3) or opened.dtype != np.uint8 or np.array_equal(opened, neutral):
            raise CodecError("Portrait renderer self-test did not produce a valid changing image.")
        if renderer.last_info["mouth_aperture_px"] <= before:
            raise CodecError("Portrait renderer self-test did not increase mouth aperture.")
        values[:] = 0
        restored = renderer.render(SemanticState(values, 66667))
        if not np.array_equal(neutral, restored):
            raise CodecError("Portrait renderer self-test failed non-recursive neutral restoration.")
    return {"portrait_render": "PASS", "jaw_response": "PASS", "neutral_restoration": "PASS",
            "fixture": "fictional image / manual test geometry", "mediapipe_tested": False}
