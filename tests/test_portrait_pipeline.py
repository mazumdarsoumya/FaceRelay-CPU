from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np

from facerelay_cpu.coding.bitstream import SCLReader, SCLWriter, StreamHeader
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.perception.synthetic import synthetic_sequence
from facerelay_cpu.renderer.portrait import PortraitConfig, ReferenceRenderer
from facerelay_cpu.renderer.portrait.benchmark import render_scl
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.latest import LatestStateBuffer, PortraitWorker, RenderRequest
from facerelay_cpu.renderer.portrait.playout import PortraitPlayout
from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter
from facerelay_cpu.streaming.sender import Sender
from facerelay_cpu.utils.assets import default_model_path


def write_motion(path, frames=24, intra=10):
    channels = select_channels()
    config = CodecConfig(smoothing="none", change_threshold=0, intra_interval=intra)
    sender = Sender(channels, config)
    with SCLWriter(path, StreamHeader(channels, config.fps)) as writer:
        for state in synthetic_sequence(channels, frames, config.fps, 42):
            writer.write(sender.encode(state).packet)
        writer.write(sender.end_packet())
    return channels


class PortraitPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=96, height=96, smoothing="none", velocity_limit=0, backend="numpy")
        cls.profile = fixture_profile(cls.config)

    def test_scl_to_portrait_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            channels = write_motion(path, 10)
            renderer = ReferenceRenderer(self.profile, channels, self.config)
            with PortraitPlayout(path) as reader:
                frames = [renderer.render(item.decoded.state) for item in reader]
            self.assertEqual(len(frames), 10)
            self.assertTrue(all(f.shape == (96, 96, 3) for f in frames))

    def test_source_independence_after_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source_file = directory/"semantic_source.npy"
            channels = select_channels()
            source = list(synthetic_sequence(channels, 20, 30, 42))
            np.save(source_file, np.array([s.values for s in source]))
            sender = Sender(channels, CodecConfig())
            path = directory/"motion.scl"
            with SCLWriter(path, StreamHeader(channels)) as writer:
                for state in source:
                    writer.write(sender.encode(state).packet)
                writer.write(sender.end_packet())
            del source, sender, state
            source_file.unlink()
            with patch("facerelay_cpu.media.video.VideoSource", side_effect=AssertionError("Receiver requested source video")):
                result = render_scl(path, None, self.profile, self.config, directory/"report")
            self.assertEqual(result["frames_rendered"], 20)
            self.assertFalse(result["original_source_video_required"])
            self.assertFalse(source_file.exists())

    def test_v1_binary_fixture_compatibility(self):
        path = Path(__file__).parent/"fixtures/v1_motion.scl"
        with PortraitPlayout(path) as reader:
            self.assertEqual(reader.header.metadata["codec_version"], "0.1.0")
            frames = list(reader)
        self.assertEqual(len(frames), 40)
        self.assertTrue(all(not f.decoded.concealed for f in frames))

    def test_same_motion_two_references(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            channels = write_motion(path, 16)
            semantic_hashes, image_hashes = [], []
            for variant in (0, 1):
                semantic_hash, image_hash = hashlib.sha256(), hashlib.sha256()
                renderer = ReferenceRenderer(fixture_profile(self.config, variant), channels, self.config)
                with PortraitPlayout(path) as reader:
                    for item in reader:
                        semantic_hash.update(item.decoded.state.values.tobytes())
                        image_hash.update(renderer.render(item.decoded.state).tobytes())
                semantic_hashes.append(semantic_hash.hexdigest())
                image_hashes.append(image_hash.hexdigest())
            self.assertEqual(semantic_hashes[0], semantic_hashes[1])
            self.assertNotEqual(image_hashes[0], image_hashes[1])

    def test_packet_loss_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            write_motion(path, 180, intra=10)
            network = NetworkConfig(packet_loss=.05, jitter_ms=20, reorder_probability=.1, playout_ms=150, seed=42)
            with PortraitPlayout(path, network, "velocity") as reader:
                frames = list(reader)
                summary = reader.summary()
            self.assertGreater(summary["dropped_packets"], 0)
            self.assertGreater(summary["concealed_frames"], 0)
            self.assertGreater(summary["recovered_frames"], 0)
            self.assertTrue(frames[-1].decoded.synchronized)

    def test_renderer_recovers_on_intra(self):
        channels = select_channels()
        config = CodecConfig(smoothing="none", intra_interval=10, change_threshold=0)
        sender = Sender(channels, config)
        clean, impaired = DirectMotionDecoder(channels, config), DirectMotionDecoder(channels, config)
        clean_renderer = ReferenceRenderer(self.profile, channels, self.config)
        impaired_renderer = ReferenceRenderer(self.profile, channels, self.config)
        for i, state in enumerate(synthetic_sequence(channels, 25, 30, 42)):
            packet = sender.encode(state).packet
            good = clean.step(i, state.timestamp_us, packet)
            bad = impaired.step(i, state.timestamp_us, None if i == 12 else packet)
            if bad.recovered:
                impaired_renderer.reset()
            a, b = clean_renderer.render(good.state), impaired_renderer.render(bad.state)
            if i == 20:
                self.assertTrue(bad.recovered)
                np.testing.assert_array_equal(a, b)

    def test_loss_simulation_determinism(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            write_motion(path, 65)
            records = []
            for _ in range(2):
                with PortraitPlayout(path, NetworkConfig(packet_loss=.1, jitter_ms=20, seed=91)) as reader:
                    records.append([(item.decoded.state.values.tobytes(), item.decoded.concealed) for item in reader])
            self.assertEqual(records[0], records[1])

    def test_corrupt_scl_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            write_motion(path)
            data = bytearray(path.read_bytes())
            data[15] ^= 5
            path.write_bytes(data)
            with self.assertRaises(CodecError):
                PortraitPlayout(path)

    def test_latest_queue_capacity(self):
        queue = LatestStateBuffer()
        for i in range(100):
            queue.publish(RenderRequest(SemanticState(np.array([i/100]), i)))
        self.assertEqual(queue.maximum_size, 1)
        self.assertEqual(queue.replaced, 99)
        self.assertEqual(queue.take().state.timestamp_us, 99)
        queue.close()
        self.assertIsNone(queue.take())

    def test_latest_queue_preserves_recovery(self):
        queue = LatestStateBuffer()
        queue.publish(RenderRequest(SemanticState(np.array([0]), 0), reset=True))
        queue.publish(RenderRequest(SemanticState(np.array([.5]), 1)))
        self.assertTrue(queue.take().reset)
        queue.close()

    def test_bounded_worker_renders_final_state(self):
        channels = select_channels()
        renderer = ReferenceRenderer(self.profile, channels, self.config)
        worker = PortraitWorker(renderer)
        for i, state in enumerate(synthetic_sequence(channels, 35, 30, 42)):
            worker.submit(RenderRequest(state))
        worker.close()
        self.assertEqual(worker.snapshot().state.timestamp_us, round(34*1e6/30))
        summary = worker.summary()
        self.assertEqual(summary["frames_rendered"]+summary["renderer_frames_skipped"], 35)
        self.assertEqual(summary["renderer_queue_maximum"], 1)

    def test_worker_shutdown_wakes_idle_thread(self):
        renderer = ReferenceRenderer(self.profile, select_channels(), self.config)
        worker = PortraitWorker(renderer)
        worker.close()
        self.assertFalse(worker.thread.is_alive())

    def test_threaded_queue_handoff(self):
        queue = LatestStateBuffer()
        got = []
        thread = threading.Thread(target=lambda: got.append(queue.take(timeout=2)))
        thread.start()
        queue.publish(RenderRequest(SemanticState(np.array([.2]), 8)))
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(got[0].state.timestamp_us, 8)
        queue.close()


@unittest.skipUnless(shutil.which("ffmpeg") or importlib.util.find_spec("cv2"), "Requires an installed video writer")
class PortraitVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=96, height=96, smoothing="none", velocity_limit=0)
        cls.profile = fixture_profile(cls.config)

    def test_scl_to_video(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory/"motion.scl"
            write_motion(source, frames=14)
            output = directory/"portrait.mp4"
            report = render_scl(source, output, self.profile, self.config, directory/"report")
            self.assertEqual(report["frames_rendered"], 14)
            self.assertEqual(report["video_frames_written"], 14)
            self.assertGreater(output.stat().st_size, 1000)
            self.assertAlmostEqual(report["output_duration_s"], 14/30)
            self.assertEqual(len((directory/"report/frames.csv").read_text().splitlines()), 15)

    def test_video_timestamps_nominal_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            with TimestampVideoWriter(Path(directory)/"video.mp4", 30, (96, 96)) as writer:
                for i in range(40):
                    writer.submit(self.profile.texture, round(i*1e6/30)+1200000)
            self.assertEqual(writer.frames, 40)

    def test_video_irregular_timestamp_hold(self):
        with tempfile.TemporaryDirectory() as directory:
            with TimestampVideoWriter(Path(directory)/"video.mp4", 20, (96, 96)) as writer:
                for timestamp in (0, 50000, 150000, 200000):
                    writer.submit(self.profile.texture, timestamp)
            self.assertEqual(writer.frames, 5)
            self.assertEqual(writer.duration, .25)

    def test_video_frame_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            with TimestampVideoWriter(Path(directory)/"video.mp4", 30, (96, 96)) as writer:
                writer.submit(self.profile.texture, 0)
                with self.assertRaises(CodecError):
                    writer.submit(np.zeros((3, 3, 3)), 33333)


class PortraitCLITests(unittest.TestCase):
    def call(self, *arguments):
        return subprocess.run([sys.executable, "-m", "facerelay_cpu", "portrait", *map(str, arguments)], capture_output=True, text=True, timeout=60)

    def test_portrait_help(self):
        for command in ("prepare", "render", "retarget", "live", "stream", "benchmark", "demo"):
            result = self.call(command, "--help")
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_prepare_fixture_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory)/"reference.npz"
            result = self.call("prepare", "--fixture", 0, "--width", 96, "--height", 96, "--output", profile)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertFalse(data["training_required"])
            self.assertFalse(data["detected_face"])
            self.assertTrue(profile.is_file())

    def test_prepare_invalid_reference_cli(self):
        result = self.call("prepare", "missing-reference.jpg")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Reference image cannot be read", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_invalid_portrait_dimensions(self):
        result = self.call("prepare", "--fixture", 0, "--width", 7)
        self.assertEqual(result.returncode, 2)
        self.assertIn("dimensions", result.stderr)

    def test_inplace_output_guard(self):
        result = self.call("render", "same.scl", "same.scl", "--fixture", 0)
        self.assertEqual(result.returncode, 2)
        self.assertIn("different files", result.stderr)

    def test_benchmark_profile_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            write_motion(path, 8)
            result = self.call("benchmark", path, "--fixture", 0, "--width", 96, "--height", 96,
                               "--no-video", "--profile", "--output", Path(directory)/"results")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["frames_rendered"], 8)
            self.assertTrue(report["profile_descending_mean_ms"])

    @unittest.skipUnless(shutil.which("ffmpeg") or importlib.util.find_spec("cv2"), "Requires video writer")
    def test_portrait_render_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"motion.scl"
            write_motion(path, 8)
            result = self.call("render", path, Path(directory)/"portrait.mp4", "--fixture", 0, "--width", 96, "--height", 96)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["video_frames_written"], 8)

    @unittest.skipUnless(shutil.which("ffmpeg") or importlib.util.find_spec("cv2"), "Requires video writer")
    def test_portrait_retarget_synthetic_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"retarget.mp4"
            scl = Path(directory)/"motion.scl"
            result = self.call("retarget", "synthetic", output, "--fixture", 0, "--width", 96, "--height", 96,
                               "--frames", 10, "--save-scl", scl)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["semantic_verification"]["disk_round_trip"], "PASS")
            self.assertFalse(report["source_pixels_used_by_portrait_renderer"])

    def test_portrait_stream_synthetic_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.call("stream", "synthetic", "--fixture", 0, "--width", 96, "--height", 96,
                               "--frames", 12, "--packet-loss", .05, "--headless", "--report", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["frames_decoded"], 12)
            self.assertEqual(report["renderer_queue_maximum"], 1)

    @unittest.skipUnless(shutil.which("ffmpeg") or importlib.util.find_spec("cv2"), "Requires video writer")
    def test_portrait_demo_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.call("demo", "--frames", 8, "--width", 96, "--height", 96, "--output", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["disk_portrait_verification"]["frames_rendered"], 8)

    @unittest.skipUnless(importlib.util.find_spec("mediapipe") and default_model_path().is_file()
                         and os.environ.get("FACERELAY_SOURCE_VIDEO") and os.environ.get("FACERELAY_FACE_IMAGE"),
                         "Requires MediaPipe/model and explicitly supplied consented video/reference integration assets")
    def test_real_video_retarget_integration(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.call("retarget", os.environ["FACERELAY_SOURCE_VIDEO"], Path(directory)/"portrait.mp4",
                               "--reference", os.environ["FACERELAY_FACE_IMAGE"], "--max-frames", 8)
            self.assertEqual(result.returncode, 0, result.stderr)
