import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.experiments.session import run_session
from facerelay_cpu.experiments.sources import synthetic_samples
from facerelay_cpu.metrics.bitrate import byte_rates
from facerelay_cpu.metrics.latency import LatencyAccumulator
from facerelay_cpu.metrics.reconstruction import ReconstructionMetrics
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.semantic_state import SemanticState
from facerelay_cpu.renderer.avatar2d import Avatar2DRenderer
from facerelay_cpu.renderer.base import BaseRenderer
from facerelay_cpu.streaming.channel import Delivery, NetworkSimulator
from facerelay_cpu.streaming.concealment import Concealer
from facerelay_cpu.streaming.jitter_buffer import JitterBuffer
from facerelay_cpu.streaming.packet import NO_BASE, Packet, PacketType


class StreamingTests(unittest.TestCase):
    def test_network_reproducibility(self):
        config = NetworkConfig(packet_loss=0.1, jitter_ms=30, reorder_probability=0.5, burst_loss=3, corruption=0.05)
        first, second = NetworkSimulator(config), NetworkSimulator(config)
        deliveries = [[], []]
        for sequence in range(200):
            data = Packet(PacketType.INTRA, sequence, NO_BASE, sequence * 33333, b"test").to_bytes()
            self.assertEqual(first.send(data, sequence * 33333), second.send(data, sequence * 33333))
            for index, network in enumerate((first, second)):
                deliveries[index].extend(network.poll(sequence * 33333))
        for index, network in enumerate((first, second)):
            deliveries[index].extend(network.poll(100000000))
        self.assertEqual(deliveries[0], deliveries[1])
        self.assertGreater(first.lost, 0)
        self.assertGreater(first.corrupted, 0)

    def test_all_loss(self):
        network = NetworkSimulator(NetworkConfig(packet_loss=1))
        for sequence in range(20):
            self.assertFalse(network.send(b"bytes", sequence))
        self.assertEqual(network.poll(100), [])
        self.assertEqual(network.lost, 20)

    def test_zero_loss_and_delay(self):
        network = NetworkSimulator(NetworkConfig())
        self.assertTrue(network.send(b"real bytes", 123))
        self.assertEqual(network.poll(122), [])
        self.assertEqual(network.poll(123)[0].data, b"real bytes")

    def test_queue_is_bounded(self):
        network = NetworkSimulator(NetworkConfig(delay_ms=1000, capacity=4))
        for index in range(50):
            network.send(b"x", index)
        self.assertEqual(len(network.queue), 4)
        self.assertEqual(network.overflow, 46)

    def test_jitter_reordering(self):
        jitter = JitterBuffer()
        for sequence in (2, 0, 1):
            packet = Packet(PacketType.INTRA, sequence, NO_BASE, sequence * 33333)
            jitter.push(Delivery(100000, sequence * 33333, packet.to_bytes()))
        self.assertEqual([jitter.pop(i).packet.sequence for i in range(3)], [0, 1, 2])
        self.assertEqual(jitter.reordered, 2)

    def test_jitter_missing_late_duplicate(self):
        jitter = JitterBuffer()
        self.assertIsNone(jitter.pop(0))
        old = Packet(PacketType.INTRA, 0, NO_BASE, 0).to_bytes()
        self.assertFalse(jitter.push(Delivery(100, 0, old)))
        current = Packet(PacketType.INTRA, 1, NO_BASE, 100).to_bytes()
        self.assertTrue(jitter.push(Delivery(100, 100, current)))
        self.assertFalse(jitter.push(Delivery(100, 100, current)))
        self.assertEqual(jitter.late, 1)
        self.assertEqual(jitter.duplicate, 1)

    def test_jitter_corruption(self):
        jitter = JitterBuffer()
        self.assertFalse(jitter.push(Delivery(0, 0, b"damaged")))
        self.assertEqual(jitter.corrupt, 1)

    def test_concealment_modes(self):
        channels = select_channels("CUSTOM", custom=("jawOpen", "yaw"))
        for mode in ("hold", "decay", "velocity"):
            concealer = Concealer(channels, mode)
            np.testing.assert_array_equal(concealer.estimate(0), [0, 0])
            concealer.accept(np.array([0.4, 10]), 0)
            concealer.accept(np.array([0.5, 20]), 100000)
            near = concealer.estimate(200000)
            far = concealer.estimate(10000000)
            self.assertTrue(0 <= near[0] <= 1 and -90 <= near[1] <= 90)
            if mode == "hold":
                np.testing.assert_array_equal(far, [0.5, 20])
            else:
                self.assertLess(np.linalg.norm(far), 0.01)

    def test_bitrate_from_bytes(self):
        rates = byte_rates(len(b"abc" * 10), 10, 2)
        self.assertEqual(rates["bytes"], 30)
        self.assertEqual(rates["bits_per_frame"], 24)
        self.assertEqual(rates["kbps"], 0.12)

    def test_latency_measurement_summary(self):
        latency = LatencyAccumulator()
        for value in range(1, 101):
            latency.add(float(value))
        self.assertEqual(latency.summary()["mean_ms"], 50.5)
        self.assertEqual(latency.summary()["p50_ms"], 50.5)
        self.assertEqual(latency.summary()["quantiles"], "exact")

    def test_metrics_known_error(self):
        channels = select_channels("CUSTOM", custom=("jawOpen", "yaw"))
        metrics = ReconstructionMetrics(channels)
        state = SemanticState(np.array([0.2, 10]), 0)
        decoded = SemanticState(np.array([0.3, 12]), 0)
        metrics.update(state, state, decoded)
        result = metrics.summary()
        self.assertAlmostEqual(result["jaw_mae"], 0.1)
        self.assertAlmostEqual(result["pose_mae_deg"], 2)
        self.assertIsNone(result["blink_mae"])
        self.assertIsNone(result["changed_channels_correct_percent"])

    def test_renderers_change_with_semantics(self):
        channels = select_channels()
        neutral = SemanticState(np.zeros(len(channels)), 0)
        values = np.zeros(len(channels))
        values[[i for i, c in enumerate(channels) if c.name in ("jawOpen", "eyeBlinkLeft")]] = 1
        moved = SemanticState(values, 1000)
        for renderer in (BaseRenderer(channels), Avatar2DRenderer(channels)):
            first, second = renderer.render(neutral), renderer.render(moved)
            self.assertEqual(first.shape, (480, 640, 3))
            self.assertEqual(first.dtype, np.uint8)
            self.assertGreater(np.count_nonzero(first != second), 100)

    def test_session_file_and_csv_accounting(self):
        channels = select_channels()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = run_session(synthetic_samples(channels, 40, 30, 42), channels, CodecConfig(),
                                  NetworkConfig(), output, output / "stream.scl", render=False)
            self.assertEqual(summary["rates"]["container"]["bytes"], (output / "stream.scl").stat().st_size)
            with (output / "frames.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(int(r["packet_bytes"]) for r in rows), summary["rates"]["packet"]["bytes"])
            self.assertEqual(sum(int(r["payload_bytes"]) for r in rows), summary["rates"]["payload"]["bytes"])
            self.assertEqual(len(rows), 40)
            self.assertEqual(summary["network"]["concealed_frames"], 0)
            json.loads((output / "benchmark.json").read_text())

    def test_session_reordering_with_budget(self):
        channels = select_channels()
        summary = run_session(synthetic_samples(channels, 90, 30, 42), channels, CodecConfig(smoothing="none"),
                              NetworkConfig(reorder_probability=0.7, jitter_ms=10, playout_ms=150), None, render=False)
        self.assertGreater(summary["network"]["reordered_arrivals"], 0)
        self.assertEqual(summary["network"]["concealed_frames"], 0)

    def test_session_loss_recovery(self):
        channels = select_channels()
        summary = run_session(synthetic_samples(channels, 150, 30, 42), channels,
                              CodecConfig(intra_interval=10, smoothing="none"), NetworkConfig(packet_loss=0.05), None, render=False)
        self.assertGreater(summary["network"]["dropped_packets"], 0)
        self.assertGreater(summary["network"]["recovered_frames"], 0)
        self.assertGreater(summary["network"]["concealed_frames"], 0)

    def test_late_packets_are_losses(self):
        channels = select_channels()
        summary = run_session(synthetic_samples(channels, 30, 30, 42), channels, CodecConfig(),
                              NetworkConfig(delay_ms=100, playout_ms=10), None, render=False)
        self.assertEqual(summary["network"]["concealed_frames"], 30)
        self.assertEqual(summary["network"]["late_packets"], 30)
        self.assertTrue(summary["network"]["unrecovered_at_end"])
