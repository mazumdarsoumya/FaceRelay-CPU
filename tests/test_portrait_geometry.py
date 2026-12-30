from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.portrait import PortraitConfig, ReferenceProfile, ReferenceRenderer
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.geometry import SemanticGeometry
from facerelay_cpu.renderer.portrait.prepare import load_image, prepare_reference, reference_key
from facerelay_cpu.renderer.portrait.topology import signed_areas, triangulate
from facerelay_cpu.utils.assets import default_model_path


class PortraitGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=192, height=192, smoothing="none", velocity_limit=0, backend="numpy")
        cls.profile = fixture_profile(cls.config)
        cls.channels = select_channels("FULL")
        cls.geometry = SemanticGeometry(cls.profile, cls.config)

    def state(self, controls=None, timestamp=0, channels=None):
        channels = channels or self.channels
        controls = controls or {}
        return SemanticState(np.array([controls.get(c.name, 0) for c in channels]), timestamp)

    def test_mesh_construction(self):
        self.assertGreater(len(self.profile.triangles), 100)
        self.assertTrue(np.all(signed_areas(self.profile.vertices, self.profile.triangles) > 0))

    def test_mesh_topology_stable(self):
        original = self.profile.triangles.copy()
        for control in ({"jawOpen": .8}, {"eyeBlinkRight": 1}, {"yaw": 15}):
            self.geometry.target(control)
        np.testing.assert_array_equal(original, self.profile.triangles)

    def test_triangulation_deterministic(self):
        np.testing.assert_array_equal(triangulate(self.profile.vertices), self.profile.triangles)

    def test_triangulation_rejects_duplicates(self):
        with self.assertRaises(CodecError):
            triangulate(np.array([[0, 0], [0, 0], [1, 1]]))

    def test_neutral_geometry(self):
        points, info = self.geometry.target({})
        np.testing.assert_allclose(points, self.profile.vertices, atol=1e-9)
        self.assertEqual(info["geometry_scale"], 1)

    def test_neutral_reference_appearance(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        frame = renderer.render(self.state())
        self.assertLess(np.abs(frame.astype(float)-self.profile.texture).max(), 2)

    def test_jaw_aperture_monotonic(self):
        apertures = [self.geometry.target({"jawOpen": float(v)})[1]["mouth_aperture_px"] for v in np.linspace(0, 1, 21)]
        self.assertTrue(np.all(np.diff(apertures) > 0))
        self.assertGreater(apertures[-1], apertures[0]*8)

    def test_jaw_upper_face_stability(self):
        points, _ = self.geometry.target({"jawOpen": .7})
        ids = self.profile.groups["eye_left_upper"]+self.profile.groups["brow_left"]
        np.testing.assert_allclose(points[ids, :2], self.profile.vertices[ids, :2], atol=1e-7)

    def test_jaw_close_restoration(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        before = renderer.render(self.state())
        renderer.render(self.state({"jawOpen": .8}, 33333))
        after = renderer.render(self.state(timestamp=66667))
        np.testing.assert_array_equal(before, after)

    def test_mouth_close_control(self):
        open_aperture = self.geometry.target({"jawOpen": .8})[1]["mouth_aperture_px"]
        closed_aperture = self.geometry.target({"jawOpen": .8, "mouthClose": 1})[1]["mouth_aperture_px"]
        self.assertLess(closed_aperture, open_aperture*.3)

    def test_left_blink(self):
        self.check_blink("left", "Left")

    def test_right_blink(self):
        self.check_blink("right", "Right")

    def check_blink(self, side, suffix):
        normal = self.geometry.target({})[1]["eye_aperture_px"]
        closed = self.geometry.target({"eyeBlink"+suffix: 1})[1]["eye_aperture_px"]
        other = "right" if side == "left" else "left"
        self.assertLess(closed[side], normal[side]*.08)
        self.assertAlmostEqual(closed[other], normal[other], places=7)

    def test_blink_aperture_monotonic(self):
        for side, suffix in (("left", "Left"), ("right", "Right")):
            apertures = [self.geometry.target({"eyeBlink"+suffix: float(v)})[1]["eye_aperture_px"][side] for v in np.linspace(0, 1, 21)]
            self.assertTrue(np.all(np.diff(apertures) < 0))

    def test_eye_wide_and_squint(self):
        neutral = self.geometry.target({})[1]["eye_aperture_px"]["left"]
        self.assertGreater(self.geometry.target({"eyeWideLeft": 1})[1]["eye_aperture_px"]["left"], neutral)
        self.assertLess(self.geometry.target({"eyeSquintLeft": 1})[1]["eye_aperture_px"]["left"], neutral)

    def test_asymmetric_smile(self):
        target, _ = self.geometry.target({"mouthSmileLeft": .8})
        left, right = self.profile.groups["lip_upper"][-1], self.profile.groups["lip_upper"][0]
        self.assertLess(target[left, 1], self.profile.vertices[left, 1]-2)
        self.assertAlmostEqual(target[right, 1], self.profile.vertices[right, 1], places=6)

    def test_asymmetric_frown(self):
        target, _ = self.geometry.target({"mouthFrownRight": .8})
        left, right = self.profile.groups["lip_upper"][-1], self.profile.groups["lip_upper"][0]
        self.assertGreater(target[right, 1], self.profile.vertices[right, 1]+1)
        self.assertAlmostEqual(target[left, 1], self.profile.vertices[left, 1], places=6)

    def test_brows(self):
        target, _ = self.geometry.target({"browOuterUpLeft": .8})
        left, right = self.profile.groups["brow_left"], self.profile.groups["brow_right"]
        self.assertLess(target[left[0], 1], self.profile.vertices[left[0], 1])
        np.testing.assert_allclose(target[right, :2], self.profile.vertices[right, :2], atol=1e-7)

    def test_brow_down_and_inner_up(self):
        ids = self.profile.groups["brow_right"]
        down, _ = self.geometry.target({"browDownRight": .6})
        up, _ = self.geometry.target({"browInnerUp": .6})
        self.assertGreater(down[ids[-1], 1], self.profile.vertices[ids[-1], 1])
        self.assertLess(up[ids[-1], 1], self.profile.vertices[ids[-1], 1])

    def test_mouth_shape_width(self):
        ids = self.profile.groups["lip_upper"]
        normal = np.ptp(self.profile.vertices[ids, 0])
        pucker, _ = self.geometry.target({"mouthPucker": 1})
        stretch, _ = self.geometry.target({"mouthStretchLeft": .6, "mouthStretchRight": .6})
        self.assertLess(np.ptp(pucker[ids, 0]), normal)
        self.assertGreater(np.ptp(stretch[ids, 0]), normal)

    def test_yaw_direction(self):
        nose = self.profile.groups["anchors"][0]
        positive, _ = self.geometry.target({"yaw": 12})
        negative, _ = self.geometry.target({"yaw": -12})
        self.assertGreater(positive[nose, 0], negative[nose, 0])

    def test_pitch_direction(self):
        nose = self.profile.groups["anchors"][0]
        positive, _ = self.geometry.target({"pitch": 10})
        negative, _ = self.geometry.target({"pitch": -10})
        self.assertGreater(positive[nose, 1], negative[nose, 1])

    def test_roll_direction(self):
        point = self.profile.groups["eye_left_upper"][0]
        positive, _ = self.geometry.target({"roll": 10})
        negative, _ = self.geometry.target({"roll": -10})
        self.assertLess(positive[point, 1], negative[point, 1])

    def test_pose_clamping(self):
        a, info = self.geometry.target({"yaw": 180, "pitch": -180, "roll": 180})
        b, _ = self.geometry.target({"yaw": 15, "pitch": -12, "roll": 15})
        np.testing.assert_array_equal(a, b)
        self.assertEqual(info["pose_degrees"], {"yaw": 15, "pitch": -12, "roll": 15})

    def test_invalid_pose_limit(self):
        for value in (0, -1, 31, float("nan"), float("inf")):
            with self.assertRaises(CodecError):
                PortraitConfig(yaw_limit=value)

    def test_missing_semantic_channels(self):
        channels = select_channels("CUSTOM", custom=("jawOpen",))
        renderer = ReferenceRenderer(self.profile, channels, self.config)
        frame = renderer.render(SemanticState(np.array([.5]), 0))
        self.assertEqual(frame.shape, self.profile.texture.shape)

    def test_nan_rejection(self):
        with self.assertRaises(CodecError):
            self.geometry.target({"jawOpen": float("nan")})

    def test_infinity_rejection(self):
        with self.assertRaises(CodecError):
            self.geometry.target({"pitch": float("inf")})

    def test_extreme_semantic_clamping(self):
        a, _ = self.geometry.target({"jawOpen": 500, "mouthSmileLeft": -5})
        b, _ = self.geometry.target({"jawOpen": 1})
        np.testing.assert_array_equal(a, b)

    def test_safe_pose_expression_grid(self):
        for variant in (0, 1):
            profile = fixture_profile(self.config, variant)
            geometry = SemanticGeometry(profile, self.config)
            for yaw in (-15, 0, 15):
                for pitch in (-12, 0, 12):
                    for roll in (-15, 0, 15):
                        target, info = geometry.target({"yaw": yaw, "pitch": pitch, "roll": roll,
                                                        "jawOpen": .6, "eyeBlinkLeft": .7, "mouthSmileRight": .3})
                        self.assertTrue(np.isfinite(target).all())
                        self.assertTrue(np.all(signed_areas(target, profile.triangles)>0))
                        self.assertGreater(info["geometry_scale"], .3)

    def test_random_extreme_geometry(self):
        rng = np.random.default_rng(81)
        for _ in range(60):
            controls = {c.name: float(rng.uniform(-50, 50) if c.name in ("yaw", "pitch", "roll") else rng.uniform(-.2, 1.2)) for c in self.channels}
            target, _ = self.geometry.target(controls)
            self.assertTrue(np.all(signed_areas(target, self.profile.triangles)>0))

    def test_geometry_continuity(self):
        targets = [self.geometry.target({"jawOpen": float(v), "yaw": float(v)*12})[0] for v in np.linspace(0, 1, 40)]
        jumps = [np.linalg.norm(b[:, :2]-a[:, :2], axis=1).max() for a, b in zip(targets, targets[1:])]
        self.assertLess(max(jumps), 1.0)

    def test_mask_dimensions(self):
        self.assertEqual(self.profile.face_mask.shape, (192, 192))
        self.assertGreater(self.profile.face_mask.max(), .99)
        self.assertGreaterEqual(self.profile.face_mask.min(), 0)

    def test_frame_dimensions_dtype_range(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        frame = renderer.render(self.state({"jawOpen": .6, "roll": 8}))
        self.assertEqual(frame.shape, (192, 192, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertTrue(np.isfinite(frame).all())
        self.assertGreater(frame.mean(), 30)
        self.assertLess(np.mean(np.all(frame<4, axis=2)), .001)

    def test_mouth_interior_rendering(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        renderer.render(self.state({"jawOpen": .7}))
        target = renderer.last_geometry
        without, _, _ = renderer.warper.warp(target)
        frame = renderer.last_frame
        center = target[self.profile.groups["mouth_upper"]+self.profile.groups["mouth_lower"], :2].mean(axis=0).astype(int)
        x, y = center
        self.assertLess(frame[y, x].mean(), without[y, x].mean())
        self.assertGreater(frame[y, x].min(), 3)

    def test_deterministic_rendering(self):
        checksums = []
        for _ in range(2):
            renderer = ReferenceRenderer(self.profile, self.channels, self.config)
            digest = hashlib.sha256()
            for i in range(6):
                digest.update(renderer.render(self.state({"jawOpen": i/10}, i*33333)).tobytes())
            checksums.append(digest.hexdigest())
        self.assertEqual(checksums[0], checksums[1])

    def test_constant_state_no_flicker(self):
        config = replace(self.config, smoothing="ema")
        renderer = ReferenceRenderer(self.profile, self.channels, config)
        a = renderer.render(self.state({"jawOpen": .45}, 0))
        for i in range(1, 8):
            np.testing.assert_array_equal(a, renderer.render(self.state({"jawOpen": .45}, i*33333)))

    def test_non_recursive_texture(self):
        digest = hashlib.sha256(self.profile.texture.tobytes()).hexdigest()
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        neutral = renderer.render(self.state())
        for i in range(1, 8):
            renderer.render(self.state({"jawOpen": .8 if i%2 else 0, "yaw": i-4}, i*33333))
        restored = renderer.render(self.state(timestamp=300000))
        np.testing.assert_array_equal(neutral, restored)
        self.assertEqual(digest, hashlib.sha256(self.profile.texture.tobytes()).hexdigest())

    def test_renderer_reset(self):
        renderer = ReferenceRenderer(self.profile, self.channels, replace(self.config, smoothing="ema"))
        first = renderer.render(self.state({"jawOpen": .5}))
        renderer.render(self.state({"jawOpen": 0}, 33333))
        renderer.reset()
        np.testing.assert_array_equal(first, renderer.render(self.state({"jawOpen": .5})))

    def test_timestamp_validation(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        renderer.render(self.state(timestamp=20))
        with self.assertRaises(CodecError):
            renderer.render(self.state(timestamp=10))

    def test_renderer_close(self):
        renderer = ReferenceRenderer(self.profile, self.channels, self.config)
        renderer.close()
        with self.assertRaises(CodecError):
            renderer.render(self.state())

    def test_blink_bypasses_slow_velocity_limit(self):
        renderer = ReferenceRenderer(self.profile, self.channels, replace(self.config, velocity_limit=12))
        renderer.render(self.state())
        aperture = renderer.last_info["eye_aperture_px"]["left"]
        renderer.render(self.state({"eyeBlinkLeft": 1}, 33333))
        self.assertLess(renderer.last_info["eye_aperture_px"]["left"], aperture*.08)

    def test_background_modes(self):
        images = []
        for mode in ("reference", "solid", "blur"):
            renderer = ReferenceRenderer(self.profile, self.channels, replace(self.config, background=mode))
            images.append(renderer.render(self.state({"jawOpen": .4})))
        self.assertFalse(np.array_equal(images[0], images[1]))
        self.assertFalse(np.array_equal(images[0], images[2]))


class ReferenceProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=192, height=192)
        cls.profile = fixture_profile(cls.config)

    def test_reference_loading(self):
        path = Path(__file__).parents[1]/"facerelay_cpu/renderer/portrait/data/fictional_reference.jpg"
        self.assertEqual(load_image(path).size, (512, 512))

    def test_invalid_reference_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.jpg"
            path.write_bytes(b"not an image")
            with self.assertRaises(MediaError):
                load_image(path)

    def test_reference_too_small(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"small.png"
            Image.new("RGB", (16, 16)).save(path)
            with self.assertRaises(MediaError):
                load_image(path)

    def test_profile_serialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"reference.npz"
            self.profile.save(path)
            loaded = ReferenceProfile.load(path)
            np.testing.assert_array_equal(loaded.texture, self.profile.texture)
            np.testing.assert_array_equal(loaded.vertices, self.profile.vertices)
            np.testing.assert_array_equal(loaded.triangles, self.profile.triangles)
            self.assertEqual(loaded.metadata, self.profile.metadata)

    def test_corrupt_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.npz"
            path.write_bytes(b"corrupted archive")
            with self.assertRaises(CodecError):
                ReferenceProfile.load(path)

    def test_cache_hit_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = directory/"face.png"
            Image.fromarray(self.profile.texture).save(reference)
            key = reference_key(reference, self.config)
            profile = replace(self.profile, metadata={**self.profile.metadata, "cache_key": key, "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()})
            profile.save(directory/(key+".npz"))
            with patch("facerelay_cpu.renderer.portrait.prepare.FaceSemanticExtractor", side_effect=AssertionError("Cache hit requested inference")):
                result = prepare_reference(reference, self.config, cache=directory)
            self.assertTrue(result.cache_hit)

    def test_cache_key_resolution_and_content_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory)/"reference.png"
            Image.fromarray(self.profile.texture).save(reference)
            a = reference_key(reference, self.config)
            b = reference_key(reference, replace(self.config, width=256))
            Image.new("RGB", (192, 192), "white").save(reference)
            c = reference_key(reference, self.config)
            self.assertEqual(len({a, b, c}), 3)

    def test_cache_refresh_requests_preprocessing(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = directory/"face.png"
            Image.fromarray(self.profile.texture).save(reference)
            key = reference_key(reference, self.config)
            replace(self.profile, metadata={**self.profile.metadata, "cache_key": key}).save(directory/(key+".npz"))
            with patch("facerelay_cpu.renderer.portrait.prepare.FaceSemanticExtractor", side_effect=MediaError("Inference deliberately unavailable for this unit test")):
                with self.assertRaisesRegex(MediaError, "Inference deliberately"):
                    prepare_reference(reference, self.config, cache=directory, refresh=True)

    def test_profile_nan_rejected(self):
        vertices = self.profile.vertices.copy()
        vertices[0, 0] = np.nan
        with self.assertRaises(CodecError):
            replace(self.profile, vertices=vertices)

    def test_profile_invalid_triangles(self):
        triangles = self.profile.triangles.copy()
        triangles[0, 0] = len(self.profile.vertices)+1
        with self.assertRaises(CodecError):
            replace(self.profile, triangles=triangles)

    def test_profile_invalid_mask(self):
        with self.assertRaises(CodecError):
            replace(self.profile, face_mask=np.zeros((2, 2)))

    def test_profile_output_size_mismatch(self):
        with self.assertRaises(CodecError):
            ReferenceRenderer(self.profile, select_channels(), PortraitConfig())

    def test_invalid_output_dimensions(self):
        for width in (-5, 0, 63, 193, 2000):
            with self.assertRaises(CodecError):
                PortraitConfig(width=width)

    def test_non_square_fixture(self):
        profile = fixture_profile(PortraitConfig(width=256, height=192))
        self.assertEqual(profile.texture.shape, (192, 256, 3))

    @unittest.skipUnless(importlib.util.find_spec("mediapipe") and default_model_path().is_file(), "Requires MediaPipe and model asset")
    def test_no_face_reference_integration(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory)/"blank.png"
            Image.new("RGB", (384, 384), "white").save(reference)
            with self.assertRaisesRegex(MediaError, "No usable face"):
                prepare_reference(reference, use_cache=False)
