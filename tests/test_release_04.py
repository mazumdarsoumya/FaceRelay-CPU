import tempfile
import unittest
from pathlib import Path
import numpy as np

from facerelay_cpu.block import BlockDecoder, BlockEncoder
from facerelay_cpu.block.container import read_scl2, write_scl2
from facerelay_cpu.block.model import default_model, fit_model, rigid_channels, rigid_model
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.rigid import rigid_motion
from facerelay_cpu.perception.synthetic import synthetic_sequence
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.learned import CONTROLS, LearnedRenderer

CHANNELS = rigid_channels()


def motion(frames=30):
    x = np.array([s.values for s in synthetic_sequence(select_channels("EXPRESSION_POSE"), frames, 25)])
    t = np.arange(frames) / 25
    return np.c_[x, 0.2 * np.sin(t), 0.1 * np.cos(t), 0.05 * np.sin(2 * t)]


class RigidMotionTests(unittest.TestCase):
    def test_known_similarity_is_recovered(self):
        base = np.random.default_rng(1).uniform(0, 300, (478, 2))
        eye = np.linalg.norm(base[33] - base[263])
        center = base[[33, 133, 362, 263, 168, 6, 197]].mean(0)
        a = 0.2
        moved = (base - center) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * 1.1 + center + [12, -7]
        np.testing.assert_allclose(rigid_motion(moved, base), [12 / eye, -7 / eye, np.log(1.1)], atol=1e-9)


class Release04CodecTests(unittest.TestCase):
    def test_model_ids_are_frozen(self):
        self.assertEqual(default_model().identifier.hex(), "0a5ef4db6c85c11e")
        self.assertEqual(rigid_model().identifier.hex(), "fd3b3cc4c2226f6c")
        self.assertEqual(tuple(c.name for c in CHANNELS), CONTROLS)

    def test_file_round_trip_keeps_every_frame_and_padding_is_not_source(self):
        x = motion(31)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.scl2"
            write_scl2(path, x, 25, x[0])
            _, y = read_scl2(path)
        self.assertEqual(y.shape, (31, 37))
        self.assertFalse(np.array_equal(y[-1], x[-1]))
        self.assertLess(np.abs(y - x)[:, :31].mean(), 0.05)

    def test_all_temporal_modes_round_trip(self):
        x = motion(30)
        for temporal in ("dct", "none", "diff"):
            for spatial in (True, False):
                model = fit_model([c.name for c in CHANNELS], [x - x[0]], np.eye(37) / 37, temporal, spatial)
                encoder, decoder = BlockEncoder(CHANNELS, 3, 0, x[0], model=model), BlockDecoder(CHANNELS, 3, x[0], model=model)
                y = np.concatenate([decoder.decode(encoder.encode(x[i:i + 3]), i // 3)[1] for i in range(0, 30, 3)])
                self.assertLess(np.abs(y - x).max(), 0.2, (temporal, spatial))

    def test_wrong_schema_is_rejected(self):
        with self.assertRaises(CodecError):
            BlockEncoder(CHANNELS, 3, 2, model=default_model())
        with self.assertRaises(CodecError):
            write_scl2(Path("unused"), np.zeros((3, 35)), 25, np.zeros(35))


class LearnedRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = fixture_profile(PortraitConfig(width=256, height=256))
        cls.reference = np.zeros(37)
        cls.renderer = LearnedRenderer(cls.profile, cls.reference)

    def test_reference_state_reproduces_the_portrait(self):
        frame = self.renderer.render(self.reference)
        self.assertLessEqual(np.abs(frame.astype(int) - self.profile.texture).max(), 2)

    def test_shift_moves_the_frame(self):
        state = self.reference.copy()
        state[34] = 10 / self.renderer.eye_distance
        frame = self.renderer.render(state).astype(int)
        self.assertLess(np.abs(frame[40:200, 60:200] - self.profile.texture[40:200, 50:190].astype(int)).mean(), 2)

    def test_blink_closes_the_lids(self):
        state = self.reference.copy()
        state[[20, 21]] = 1.0
        upper, lower, _ = self.renderer.pairs[0]
        gap = lambda v: np.linalg.norm(v[lower] - v[upper], axis=1).mean()
        self.assertLess(gap(self.renderer.geometry(state)), 0.35 * gap(self.renderer.vertices))

    def test_extreme_states_stay_finite(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            state = np.r_[rng.uniform(0, 1, 31), rng.uniform(-60, 60, 3), rng.uniform(-3, 3, 3)]
            self.assertEqual(self.renderer.render(state).shape, (256, 256, 3))


if __name__ == "__main__":
    unittest.main()
