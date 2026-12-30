from dataclasses import replace
import hashlib
import inspect
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from facerelay_cpu.version import __version__, FORMAT_VERSION
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.baseline_v21.config import PortraitConfig as V21Config
from facerelay_cpu.evaluation.baseline_v21.geometry import SemanticGeometry as V21Geometry
from facerelay_cpu.evaluation.baseline_v21.warper import PiecewiseWarper as V21Warper
from facerelay_cpu.evaluation.baseline_v21.renderer import ReferenceRenderer as V21Renderer
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.portrait.config import PortraitConfig, RENDERER_VERSION
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.geometry import SemanticGeometry
from facerelay_cpu.renderer.portrait.prepare import reference_crop, reference_key, texture_from_crop
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer
from facerelay_cpu.renderer.portrait.topology import SELECTED_IDS
from facerelay_cpu.renderer.portrait.warper import PiecewiseWarper

class V22RendererTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=192, height=192, backend='numpy')
        cls.profile = fixture_profile(cls.config)
        cls.channels = select_channels('FULL')

    def state(self, values, timestamp=0):
        return SemanticState(np.array([values.get(c.name, 0) for c in self.channels]), timestamp)

    def test_release_and_format_versions(self):
        self.assertEqual(__version__, '0.4.0')
        self.assertEqual(RENDERER_VERSION, '0.2.2')
        self.assertEqual(FORMAT_VERSION, 1)

    def test_renderer_accepts_no_source_frame(self):
        self.assertEqual(list(inspect.signature(ReferenceRenderer.render).parameters), ['self', 'state', 'timestamp'])

    def test_reference_baseline_identity(self):
        values = {'jawOpen': 0.12, 'mouthPucker': 0.2, 'browInnerUp': 0.2}
        profile = replace(self.profile, metadata={**self.profile.metadata, 'reference_expressions': values})
        target, _ = SemanticGeometry(profile, self.config).target(values)
        np.testing.assert_allclose(target, profile.vertices, atol=1e-09)

    def test_missing_reference_channels_preserve_appearance(self):
        profile = replace(self.profile, metadata={**self.profile.metadata, 'reference_expressions': {'mouthPucker': 0.3}})
        target, _ = SemanticGeometry(profile, self.config).target({})
        np.testing.assert_allclose(target, profile.vertices, atol=1e-09)

    def test_reference_blink_full_closure(self):
        profile = replace(self.profile, metadata={**self.profile.metadata, 'reference_expressions': {'eyeBlinkLeft': 0.2}})
        geometry = SemanticGeometry(profile, self.config)
        neutral = geometry.target({'eyeBlinkLeft': 0.2})[1]['eye_aperture_px']['left']
        blink = geometry.target({'eyeBlinkLeft': 1})[1]['eye_aperture_px']['left']
        self.assertLess(blink, neutral * 0.08)

    def test_reference_baseline_finite_validation(self):
        for value in (float('nan'), float('inf'), -1, 2):
            with self.assertRaises(CodecError):
                replace(self.profile, metadata={**self.profile.metadata, 'reference_expressions': {'jawOpen': value}})

    def test_reference_baseline_unknown_channel(self):
        with self.assertRaises(CodecError):
            replace(self.profile, metadata={**self.profile.metadata, 'reference_expressions': {'not_a_channel': 0.3}})

    def test_gain_bounds(self):
        for value in (-1, 3, float('nan'), float('inf')):
            with self.assertRaises(CodecError):
                replace(self.config, jaw_gain=value)

    def test_jaw_gain_improves_control_range(self):
        old = V21Geometry(self.profile, V21Config(width=192, height=192))
        new = SemanticGeometry(self.profile, self.config)
        a = old.target({'jawOpen': 0.5})[1]['mouth_aperture_px'] - old.target({})[1]['mouth_aperture_px']
        b = new.target({'jawOpen': 0.5})[1]['mouth_aperture_px'] - new.target({})[1]['mouth_aperture_px']
        self.assertGreater(b, a * 1.4)
        self.assertLess(b, a * 1.6)

    def test_group_filter_faster_mouth(self):
        old = V21Renderer(self.profile, self.channels, V21Config(width=192, height=192, backend='numpy'))
        new = ReferenceRenderer(self.profile, self.channels, self.config)
        for renderer in (old, new):
            renderer.render(self.state({}))
            renderer.render(self.state({'jawOpen': 0.5}, 33333))
        old_target = old.geometry.target({'jawOpen': 0.5})[1]['mouth_aperture_px']
        new_target = new.geometry.target({'jawOpen': 0.5})[1]['mouth_aperture_px']
        self.assertLess(abs(new.last_info['mouth_aperture_px'] - new_target) / new_target, abs(old.last_info['mouth_aperture_px'] - old_target) / old_target)

    def test_filter_causality(self):
        a = ReferenceRenderer(self.profile, self.channels, self.config)
        b = ReferenceRenderer(self.profile, self.channels, self.config)
        for i, value in enumerate((0, 0.1, 0.4, 0.7)):
            np.testing.assert_array_equal(a.render(self.state({'jawOpen': value}, i * 33333)), b.render(self.state({'jawOpen': value}, i * 33333)))
        before = a.last_frame.copy()
        b.render(self.state({'jawOpen': 0}, 5 * 33333))
        np.testing.assert_array_equal(before, a.last_frame)

    def test_same_timestamp_idempotent(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        state = self.state({'jawOpen': 0.3})
        a = renderer.render(state)
        b = renderer.render(state)
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(CodecError):
            renderer.render(self.state({'jawOpen': 0.4}))

    def test_batch_warp_matches_v21_coordinates(self):
        old = V21Warper(self.profile, 'numpy')
        new = PiecewiseWarper(self.profile, 'numpy')
        target = SemanticGeometry(self.profile, self.config).target({'jawOpen': 0.7, 'roll': 5})[0]
        a, b = old.mapping(target)
        c, d = new.mapping(target)
        np.testing.assert_allclose(a, c, atol=1e-04)
        np.testing.assert_allclose(b, d, atol=1e-04)
        self.assertLessEqual(np.abs(old.sample(self.profile.texture, a, b).astype(int) - new.sample(self.profile.texture, c, d).astype(int)).max(), 1)

    def test_reference_crop_no_padding(self):
        image = Image.new('RGB', (384, 192), (15, 120, 170))
        image.paste(Image.fromarray(self.profile.texture), (96, 0))
        landmarks = np.zeros((478, 3))
        landmarks[list(SELECTED_IDS)] = self.profile.vertices[:len(SELECTED_IDS)]
        contained = landmarks.copy()
        contained[:, 0] = (contained[:, 0] + 96) * 0.5
        contained[:, 1] = contained[:, 1] * 0.5 + 48
        contained[:, 2] *= 0.5
        texture, projected, box = reference_crop(image, contained, (192, 192))
        self.assertEqual(texture.shape, (192, 192, 3))
        self.assertTrue(np.isfinite(projected).all())
        np.testing.assert_array_equal(texture, texture_from_crop(image, (192, 192), box))
        self.assertGreater(np.std(texture[0]), 0)

    def test_framing_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'user.png'
            Image.fromarray(self.profile.texture).save(path)
            self.assertNotEqual(reference_key(path, self.config), reference_key(path, replace(self.config, framing='contain')))

    def test_invalid_cached_crop(self):
        with self.assertRaises(CodecError):
            texture_from_crop(Image.fromarray(self.profile.texture), (192, 192), [-5, 0, 150, 150])

    def test_reference_texture_remains_read_only(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        digest = hashlib.sha256(self.profile.texture.tobytes()).digest()
        for i in range(4):
            renderer.render(self.state({'jawOpen': i / 4, 'eyeBlinkRight': i / 4}, i * 33333))
        self.assertEqual(digest, hashlib.sha256(self.profile.texture.tobytes()).digest())
        self.assertFalse(self.profile.texture.flags.writeable)
