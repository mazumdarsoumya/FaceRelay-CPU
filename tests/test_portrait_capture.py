from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from facerelay_cpu.cli import build_parser
from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.semantic_state import from_mapping
from facerelay_cpu.renderer.portrait.capture import capture_reference, prepare_snapshot
from facerelay_cpu.renderer.portrait.commands import execute_portrait
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.fixture import fixture_profile, fixture_landmarks
from facerelay_cpu.renderer.portrait.prepare import PreparedReference, prepare_image, prepare_reference, reference_key
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.renderer import ReferenceRenderer


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=192, height=192, smoothing="none", velocity_limit=0, backend="numpy")
        cls.profile = fixture_profile(cls.config)

    def args(self, *extra):
        return build_parser().parse_args(["portrait", "live", *extra])

    def reference(self, image, config, model, digest):
        return replace(self.profile, texture=np.asarray(image.resize((192, 192))).copy(),
                       metadata={**self.profile.metadata, "reference_sha256": digest})

    def test_live_no_reference_parses(self):
        args = self.args("--camera", "0")
        self.assertIsNone(args.reference)
        self.assertIsNone(args.fixture)

    def test_explicit_capture_parses(self):
        self.assertTrue(self.args("--capture-reference").capture_reference)

    def test_live_fixture_is_blocked_before_camera(self):
        with self.assertRaisesRegex(CodecError, "own appearance"):
            execute_portrait(self.args("--fixture", "0"))

    def test_real_video_fixture_blocked(self):
        args = build_parser().parse_args(["portrait", "stream", "video.mp4", "--fixture", "0"])
        with self.assertRaisesRegex(CodecError, "sender's own image"):
            execute_portrait(args)

    def test_capture_headless_actionable(self):
        with self.assertRaisesRegex(CodecError, "local preview"):
            execute_portrait(self.args("--headless"))

    def test_missing_reference_no_substitution(self):
        with patch("facerelay_cpu.renderer.portrait.commands.fixture_profile", side_effect=AssertionError("Fixture substitution")):
            with self.assertRaisesRegex(MediaError, "actual JPG/PNG"):
                execute_portrait(self.args("--reference", "nonexistent-user-image.png"))

    def test_snapshot_no_disk_default_and_exact_appearance(self):
        rgb = self.profile.texture.copy()
        with patch("facerelay_cpu.renderer.portrait.capture.prepare_image", side_effect=self.reference):
            with patch.object(Path, "write_bytes", side_effect=AssertionError("Unexpected image save")):
                result = prepare_snapshot(rgb, self.config)
        self.assertIsNone(result.cache_path)
        self.assertEqual(result.profile.metadata["appearance_source"], "webcam_snapshot")
        self.assertGreater(result.profile.metadata["initialization_bytes"], 0)
        self.assertTrue(np.array_equal(result.profile.texture, rgb))
        rgb[:] = 0
        self.assertGreater(result.profile.texture.mean(), 0)

    def test_save_only_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"mine.png"
            with patch("facerelay_cpu.renderer.portrait.capture.prepare_image", side_effect=self.reference):
                result = prepare_snapshot(self.profile.texture, self.config, save=path)
            self.assertEqual(path.stat().st_size, result.profile.metadata["initialization_bytes"])
            loaded = ReferenceProfile.load(path.with_suffix(".npz"))
            self.assertEqual(loaded.metadata["reference_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertTrue(np.array_equal(loaded.texture, result.profile.texture))

    def test_invalid_snapshot(self):
        for rgb in (np.zeros((10, 10, 3), np.uint8), np.zeros((192, 192, 3)), np.zeros((192, 192), np.uint8)):
            with self.assertRaises(MediaError):
                prepare_snapshot(rgb, self.config)

    def test_invalid_save_extension(self):
        with self.assertRaisesRegex(MediaError, "save-reference"):
            prepare_snapshot(self.profile.texture, self.config, save=Path("mine.txt"))

    def test_session_appearance_isolation(self):
        a = self.profile.texture.copy()
        b = np.flip(a, axis=2).copy()
        with patch("facerelay_cpu.renderer.portrait.capture.prepare_image", side_effect=self.reference):
            pa = prepare_snapshot(a, self.config).profile
            pb = prepare_snapshot(b, self.config).profile
        channels = select_channels()
        state = from_mapping({c.name: 0 for c in channels}, channels, 0)
        with ReferenceRenderer(pa, channels, self.config) as ra, ReferenceRenderer(pb, channels, self.config) as rb:
            fa, fb = ra.render(state), rb.render(state)
        self.assertLess(np.abs(fa.astype(float)-a).mean(), 1)
        self.assertLess(np.abs(fb.astype(float)-b).mean(), 1)
        self.assertFalse(np.array_equal(fa, fb))
        self.assertNotEqual(pa.metadata["reference_sha256"], pb.metadata["reference_sha256"])

    def test_reference_pose_is_neutral_for_self_capture(self):
        origin = {"yaw": 8.0, "pitch": 7.0, "roll": -4.0}
        profile = replace(self.profile, metadata={**self.profile.metadata, "appearance_source": "webcam_snapshot", "reference_pose": origin})
        channels = select_channels()
        values = {c.name: 0 for c in channels}
        values.update(origin)
        with ReferenceRenderer(profile, channels, self.config) as renderer:
            frame = renderer.render(from_mapping(values, channels, 0))
            self.assertTrue(np.allclose(renderer.last_geometry, profile.vertices))
            self.assertLess(np.abs(frame.astype(float)-profile.texture).mean(), 1)

    def test_cache_disabled_without_explicit_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"mine.png"
            Image.fromarray(self.profile.texture).save(path)
            with patch("facerelay_cpu.renderer.portrait.prepare.prepare_image", side_effect=self.reference):
                a = prepare_reference(path, self.config)
                b = prepare_reference(path, self.config)
            self.assertFalse(a.cache_hit or b.cache_hit)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_wrong_identity_cache_rejected_even_with_forged_key(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory/"mine.png"
            Image.fromarray(self.profile.texture).save(path)
            key = reference_key(path, self.config)
            wrong = replace(self.profile, texture=np.zeros_like(self.profile.texture),
                            metadata={**self.profile.metadata, "cache_key": key, "reference_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            wrong.save(directory/(key+".npz"))
            with self.assertRaisesRegex(CodecError, "selected user image"):
                prepare_reference(path, self.config, cache=directory)

    def test_capture_uses_pressed_frame_and_same_source(self):
        frames = [self.profile.texture.copy(), self.profile.texture.copy()//2, self.profile.texture.copy()//3]
        keys = iter([-1, 32])
        shown, closed = [], []
        cv2 = SimpleNamespace(COLOR_RGB2BGR=1, cvtColor=lambda x,c:x,
                              imshow=lambda name,frame:shown.append(frame), waitKey=lambda delay:next(keys),
                              destroyWindow=lambda name:closed.append(name))
        class Source:
            def __iter__(self):
                return iter(frames)
        source = Source()
        source.cv2 = cv2
        result = PreparedReference(self.profile, False, None, 0)
        with patch.dict("os.environ", {"DISPLAY": ":test"}):
            with patch("facerelay_cpu.renderer.portrait.capture.prepare_snapshot", return_value=result) as prepare:
                self.assertIs(capture_reference(source, self.config), result)
                self.assertTrue(np.array_equal(prepare.call_args.args[0], frames[1]))
        self.assertEqual(len(shown), 2)
        self.assertEqual(len(closed), 1)

    def test_shared_preprocessing_validates_landmarks(self):
        channels = select_channels("FULL")
        state = from_mapping({c.name: 0 for c in channels}, channels, 0)
        points = fixture_landmarks(192, 192)/192
        extractor = SimpleNamespace(last_landmarks=[SimpleNamespace(x=x,y=y,z=z) for x,y,z in points],
                                    extract=lambda frame,time:state, model_sha256="test-perception-contract")
        with patch("facerelay_cpu.renderer.portrait.prepare.FaceSemanticExtractor") as factory:
            factory.return_value.__enter__.return_value = extractor
            profile = prepare_image(Image.fromarray(self.profile.texture), self.config, None, "test-image-contract")
        self.assertEqual(profile.texture.shape, (192, 192, 3))
        self.assertEqual(profile.metadata["reference_sha256"], "test-image-contract")

    def test_save_reference_cannot_alias_motion_output(self):
        with self.assertRaisesRegex(CodecError, "different files"):
            execute_portrait(self.args("--save-reference", "mine.png", "--save-scl", "mine.npz"))
