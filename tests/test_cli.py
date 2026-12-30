import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from facerelay_cpu.cli import build_parser
from facerelay_cpu.utils.assets import default_model_path


class CLITests(unittest.TestCase):
    def call(self, *arguments):
        return subprocess.run([sys.executable, "-m", "facerelay_cpu", *map(str, arguments)], capture_output=True, text=True, timeout=60)

    def test_all_command_help(self):
        self.assertIn("demo", build_parser().format_help())
        for command in ("doctor", "model", "demo", "live", "encode", "decode", "stream", "inspect", "benchmark", "experiment", "compare", "plots"):
            result = self.call(command, "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("usage:", result.stdout)

    def test_cli_help(self):
        self.assertEqual(self.call("--help").returncode, 0)

    def test_doctor(self):
        result = self.call("doctor")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["self_test"]["codec_round_trip"], "PASS")
        self.assertNotIn("hostname", report)

    def test_demo_inspect_decode_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = self.call("demo", "--frames", 30, "--no-video", "--no-render", "--output", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["verification"]["disk_round_trip"], "PASS")
            result = self.call("inspect", output / "demo.scl", "--limit", 1)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["frames"], 30)
            self.assertIn("jawOpen", report["packets"][0]["tokens"])
            result = self.call("decode", output / "demo.scl", output / "decoded.csv")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len((output / "decoded.csv").read_text().splitlines()), 31)

    def test_error_is_actionable(self):
        result = self.call("demo", "--packet-loss", 1.5)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("probabilities", result.stderr)

    def test_invalid_bits(self):
        result = self.call("demo", "--quant-bits", 3)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_inplace_output_rejected(self):
        for arguments in (("encode", "input.mp4", "input.mp4"), ("decode", "input.scl", "input.scl")):
            result = self.call(*arguments)
            self.assertEqual(result.returncode, 2)
            self.assertIn("different files", result.stderr)

    def test_missing_input(self):
        result = self.call("inspect", "file-that-does-not-exist.scl")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_synthetic_encode_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for command in (("encode", "synthetic", output / "encoded.scl", "--frames", 12, "--no-render"),
                            ("benchmark", "synthetic", "--frames", 12, "--no-render", "--profile", "--output", output / "benchmark")):
                result = self.call(*command)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_compare(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.call("compare", "synthetic", "--frames", 12, "--no-render", "--output", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["runs"], 4)

    def test_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.call("experiment", "synthetic", "--frames", 12, "--quant-bits", 4, 8,
                               "--packet-loss", 0, 0.05, "--no-render", "--output", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["runs"], 4)
            self.assertTrue((Path(directory) / "manifest.json").is_file())


@unittest.skipUnless(importlib.util.find_spec("mediapipe") is not None and default_model_path().is_file(),
                     "Requires the pinned MediaPipe dependency and explicitly installed task model")
class PerceptionIntegrationTests(unittest.TestCase):
    def test_blank_image_detection(self):
        import numpy as np
        from facerelay_cpu.perception.channels import select_channels
        from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
        with FaceSemanticExtractor(select_channels()) as extractor:
            state = extractor.extract(np.zeros((480, 640, 3), dtype=np.uint8), 0)
            self.assertFalse(state.detected)
            self.assertTrue(np.isfinite(state.values).all())

    @unittest.skipUnless(os.environ.get("FACERELAY_FACE_IMAGE"), "Set FACERELAY_FACE_IMAGE to a consented face photograph")
    def test_real_face_schema(self):
        import numpy as np
        from PIL import Image
        from facerelay_cpu.perception.channels import select_channels
        from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
        rgb = np.asarray(Image.open(os.environ["FACERELAY_FACE_IMAGE"]).convert("RGB"))
        with FaceSemanticExtractor(select_channels()) as extractor:
            state = extractor.extract(rgb, 0)
            self.assertTrue(state.detected)
            self.assertTrue(extractor.schema_validated)
