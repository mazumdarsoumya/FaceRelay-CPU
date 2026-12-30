from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from facerelay_cpu.cli import build_parser, main
from facerelay_cpu.config import NetworkConfig
from facerelay_cpu.errors import CodecError
from facerelay_cpu.evaluation.comparison import compare_renderers, rate_report, synthetic_scl
from facerelay_cpu.evaluation.metrics import aligned_landmark_errors, blink_scores, correlation, geometry_features, psnr, similarity, ssim, trajectory
from facerelay_cpu.evaluation.runner import evaluate_video, summarize_face_rows
from facerelay_cpu.evaluation.video import probe_video
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.fixture import fixture_profile
from facerelay_cpu.renderer.portrait.topology import SELECTED_IDS, REGIONS
from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter

class EvaluationMetricsTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.profile = fixture_profile(PortraitConfig(width=192, height=192))
        cls.points = np.tile(cls.profile.vertices[:len(SELECTED_IDS)].mean(0), (478, 1))
        cls.points[list(SELECTED_IDS)] = cls.profile.vertices[:len(SELECTED_IDS)]

    def test_similarity_removes_scale_rotation_translation(self):
        theta = 0.23
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        candidate = self.points.copy()
        candidate[:, :2] = candidate[:, :2] @ rotation * 1.4 + [14, 9]
        metrics, aligned, _ = aligned_landmark_errors(self.points, candidate)
        self.assertLess(metrics['face_nme'], 1e-12)
        np.testing.assert_allclose(aligned, self.points[:, :2], atol=1e-10)

    def test_alignment_rejects_degenerate(self):
        with self.assertRaises(CodecError):
            similarity(np.zeros((5, 2)), np.zeros((5, 2)))

    def test_alignment_does_not_reflect(self):
        points = np.array([[0.0, 0.0], [2, 0], [0, 1], [0.5, 0.2]])
        fit = similarity(points, points * [-1, 1])
        self.assertGreater(np.linalg.det(fit.matrix), 0)
        self.assertGreater(np.abs(fit.apply(points) - points * [-1, 1]).mean(), 0.1)

    def test_mouth_error_localized(self):
        changed = self.points.copy()
        changed[list(REGIONS['mouth_lower']), 1] += 3
        metrics, _, _ = aligned_landmark_errors(self.points, changed)
        self.assertGreater(metrics['mouth_nme'], 0)
        self.assertLess(metrics['brows_nme'], 1e-10)

    def test_normalized_aperture_scale_invariant(self):
        a, b = (geometry_features(self.points), geometry_features(self.points * 2))
        self.assertAlmostEqual(a['mouth_aperture_normalized'], b['mouth_aperture_normalized'])

    def test_trajectory_known_error(self):
        t = np.arange(8) / 30
        a = np.arange(8) / 10
        result = trajectory(a, a + 0.2, t)
        self.assertAlmostEqual(result['mae'], 0.2)
        self.assertAlmostEqual(result['rmse'], 0.2)
        self.assertAlmostEqual(result['correlation'], 1)
        self.assertLess(result['derivative_mae_per_s'], 1e-10)

    def test_pose_wrap(self):
        result = trajectory(np.array([179.0, 178, 177]), np.array([-179.0, -180, 179]), np.array([0.0, 0.1, 0.2]), True)
        self.assertAlmostEqual(result['mae'], 2)

    def test_undefined_correlation_not_fabricated(self):
        self.assertIsNone(correlation(np.ones(5), np.ones(5)))

    def test_timestamp_validation(self):
        with self.assertRaises(CodecError):
            trajectory(np.ones(3), np.ones(3), np.array([0, 0, 1]))

    def test_nan_metric_rejection(self):
        with self.assertRaises(CodecError):
            trajectory(np.array([1.0, np.nan]), np.ones(2), np.array([0.0, 1.0]))

    def test_blink_one_to_one(self):
        times = np.arange(20) * 0.05
        source = np.zeros(20)
        candidate = source.copy()
        source[[3, 4, 10]] = 1
        candidate[[4, 5, 11, 16]] = 1
        result = blink_scores(source, candidate, times)
        self.assertEqual(result['source_events'], 2)
        self.assertEqual(result['candidate_events'], 3)
        self.assertEqual(result['matched_events'], 2)
        self.assertAlmostEqual(result['f1'], 0.8)
        self.assertAlmostEqual(result['timing_mae_ms'], 50)

    def test_no_blink_events_scores_undefined(self):
        result = blink_scores(np.zeros(5), np.zeros(5), np.arange(5) / 30)
        self.assertIsNone(result['f1'])

    def test_blink_detection_gaps_not_reported_as_complete_events(self):
        rows = [{'frame': i, 'timestamp_us': i * 33333, 'paired_detection': i != 2, 'source_eyeBlinkLeft': 0.8, 'candidate_eyeBlinkLeft': 0.8} for i in range(5)]
        result = summarize_face_rows(rows, ['eyeBlinkLeft'])['eyeBlinkLeft_events']
        self.assertEqual(result['status'], 'not_scored_detection_gaps')
        self.assertIsNone(result['f1'])

    def test_ssim_identity_and_distortion(self):
        image = self.profile.texture
        self.assertAlmostEqual(ssim(image, image), 1)
        distorted = (image.astype(float) * 0.7).astype(np.uint8)
        self.assertLess(ssim(image, distorted), 0.99)
        self.assertIsNone(psnr(image, image))
        self.assertGreater(psnr(image, distorted), 0)

    def test_metrics_deterministic(self):
        image = self.profile.texture
        a = ssim(image, np.flip(image, axis=1))
        b = ssim(image, np.flip(image, axis=1))
        self.assertEqual(a, b)

    def test_unavailable_channels_excluded(self):
        rows = [{'frame': i, 'timestamp_us': i * 33333, 'paired_detection': True, 'source_jawOpen': i / 10, 'candidate_jawOpen': i / 10 + 0.01} for i in range(4)]
        summary = summarize_face_rows(rows, ['jawOpen', 'eyeBlinkLeft'])
        self.assertNotIn('eyeBlinkLeft', summary['trajectories'])
        self.assertAlmostEqual(summary['mouth_semantic_mae'], 0.01)

    def test_pareto_frontier(self):
        from facerelay_cpu.evaluation.plots import pareto_indices
        self.assertEqual(pareto_indices([[1, 1], [2, 2], [0.5, 3], [1, 1]]), [0, 2, 3])

    def test_aligned_pixel_identity(self):
        from facerelay_cpu.evaluation.metrics import aligned_pixel_metrics
        transform = similarity(self.points[:, :2], self.points[:, :2])
        result = aligned_pixel_metrics(self.profile.texture, self.profile.texture, self.points, transform)
        self.assertAlmostEqual(result['face_aligned_ssim'], 1)
        self.assertTrue(result['face_pixel_identical'])

class V22PipelineTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.config = PortraitConfig(width=128, height=128, backend='numpy')
        cls.profile = fixture_profile(cls.config)

    def test_same_scl_state_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / 'motion.scl'
            synthetic_scl(path, 20, 30, 42)
            report = compare_renderers(path, self.profile, self.config, directory / 'result', write_video=False)
            self.assertEqual(len(set(report['decoded_state_sha256'].values())), 1)
            self.assertEqual(report['results'][0]['semantic_kbps'], report['results'][1]['semantic_kbps'])

    def test_scl_prefix_preserves_motion_packets(self):
        from facerelay_cpu.evaluation.comparison import prefix_scl
        from facerelay_cpu.coding.bitstream import SCLReader
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'motion.scl'
            synthetic_scl(source, 20, 30, 42)
            output = prefix_scl(source, directory / 'prefix.scl', 8)
            with SCLReader(source) as reader:
                original = list(reader)
            with SCLReader(output) as reader:
                sliced = list(reader)
            self.assertEqual(len(sliced), 9)
            self.assertEqual([p.to_bytes() for p in original[:8]], [p.to_bytes() for p in sliced[:8]])

    def test_rate_from_actual_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'motion.scl'
            synthetic_scl(path, 12, 30, 42)
            rate = rate_report(path, 10000)
            self.assertEqual(rate['file_bytes'], rate['packet_bytes'] + rate['end_packet_bytes'] + rate['container_header_bytes'])
            self.assertAlmostEqual(rate['semantic_kbps'], rate['semantic_payload_bytes'] * 8 / (12 / 30) / 1000, places=6)
            self.assertAlmostEqual(rate['reference_amortized_kbps']['10'], 8)

    def test_no_stock_fallback_invalid_reference(self):
        with patch('facerelay_cpu.renderer.portrait.commands.fixture_profile', side_effect=AssertionError('A user operation used a fixture')):
            self.assertEqual(main(['portrait', 'prepare', 'missing_sender_photo.jpg']), 2)

    def test_missing_portrait_reference_errors(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(['portrait', 'render', 'motion.scl', 'output.mp4'])

    def test_comparison_protects_source_in_output_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'motion.scl'
            synthetic_scl(source, 8, 30, 42)
            original = source.read_bytes()
            self.assertEqual(main(['portrait', 'compare', str(source), '--fixture', '0', '--output', directory]), 2)
            self.assertEqual(source.read_bytes(), original)

    def test_live_fixture_rejected(self):
        with patch('facerelay_cpu.renderer.portrait.commands.VideoSource', side_effect=AssertionError('Camera should not open')):
            self.assertEqual(main(['portrait', 'live', '--fixture', '0']), 2)

    def test_original_scl_fixture_readable(self):
        from facerelay_cpu.coding.bitstream import SCLReader
        path = Path(__file__).parent / 'fixtures/v1_motion.scl'
        with SCLReader(path) as reader:
            packets = list(reader)
        self.assertGreater(len(packets), 1)

    def test_new_cli_help(self):
        for arguments in (('compare-video',), ('portrait', 'compare'), ('portrait', 'evaluate'), ('video-baselines',), ('blind-study',)):
            result = subprocess.run([sys.executable, '-m', 'facerelay_cpu', *arguments, '--help'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_packet_loss_shared_state_and_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / 'motion.scl'
            synthetic_scl(path, 95, 30, 42, intra_interval=10)
            report = compare_renderers(path, self.profile, self.config, directory / 'result', NetworkConfig(packet_loss=0.05, jitter_ms=20, seed=42), write_video=False)
            self.assertEqual(len(set(report['decoded_state_sha256'].values())), 1)
            self.assertGreater(report['results'][0]['concealed_frames'], 0)
            self.assertGreater(report['results'][0]['recovered_frames'], 0)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is optional')
    def test_face_evaluator_with_controlled_observations(self):
        from unittest.mock import MagicMock
        from facerelay_cpu.evaluation.observations import FaceObservation
        from facerelay_cpu.perception.channels import select_channels
        from facerelay_cpu.renderer.portrait.topology import SELECTED_IDS
        points = np.tile(self.profile.vertices[:len(SELECTED_IDS)].mean(0), (478, 1))
        points[list(SELECTED_IDS)] = self.profile.vertices[:len(SELECTED_IDS)]
        observers = []
        for shift in (0, 2):
            observer = MagicMock()
            observer.__enter__.return_value = observer
            observer.channels = select_channels('FULL')
            changed = points.copy()
            from facerelay_cpu.renderer.portrait.topology import REGIONS
            changed[list(REGIONS['mouth_lower']), 1] += shift
            observer.observe.side_effect = [FaceObservation(round(i * 1000000.0 / 30), True, changed, {'jawOpen': 0.1 * i + shift * 0.01, 'yaw': float(i)}, 0.5) for i in range(3)]
            observers.append(observer)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'source.mp4'
            with TimestampVideoWriter(source, 30, self.profile.size) as writer:
                for i in range(3):
                    writer.submit(self.profile.texture, i * 33333)
            with patch('facerelay_cpu.evaluation.runner.FaceObserver', side_effect=observers):
                result = evaluate_video(source, source, 'controlled-observation-unit-test', directory / 'result', 30, self.profile.size)
            self.assertEqual(result['paired_face_frames'], 3)
            self.assertGreater(result['mouth_nme'], 0)
            self.assertAlmostEqual(result['trajectories']['jawOpen']['mae'], 0.02)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is optional')
    def test_source_video_unavailable_scl_render(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'source.mp4'
            with TimestampVideoWriter(source, 30, self.profile.size) as writer:
                for i in range(3):
                    writer.submit(self.profile.texture, i * 33333)
            path = directory / 'motion.scl'
            synthetic_scl(path, 6, 30, 42)
            source.unlink()
            report = compare_renderers(path, self.profile, self.config, directory / 'rendered', write_video=True)
            self.assertFalse(source.exists())
            self.assertGreater(probe_video(directory / 'rendered/videos/V2.2.mp4').bytes, 100)
            self.assertFalse(report['original_source_pixels_required'])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is optional')
    def test_video_pixel_evaluator_identity_control(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'source.mp4'
            with TimestampVideoWriter(source, 30, self.profile.size) as writer:
                for i in range(3):
                    writer.submit(self.profile.texture, i * 33333)
            result = evaluate_video(source, source, 'identity-control', directory / 'result', 30, self.profile.size, pixel_only=True)
            self.assertEqual(result['frames'], 3)
            self.assertAlmostEqual(result['full_frame_ssim'], 1)
            self.assertEqual(result['face_metric_status'], 'not_requested')

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is optional')
    def test_blind_study_no_fabricated_responses(self):
        from facerelay_cpu.evaluation.baselines import blind_pairs
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'source.mp4'
            with TimestampVideoWriter(source, 30, self.profile.size) as writer:
                writer.submit(self.profile.texture, 0)
            report = blind_pairs(source, source, directory / 'study', 42, 2)
            self.assertEqual(report['responses_collected'], 0)
            self.assertTrue((directory / 'study/ratings_empty.csv').is_file())
