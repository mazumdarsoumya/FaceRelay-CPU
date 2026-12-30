import io
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from facerelay_cpu.coding.bits import pack_bits, unpack_bits
from facerelay_cpu.coding.bitstream import SCLReader, SCLWriter, StreamHeader
from facerelay_cpu.coding.delta import decode_delta, encode_delta
from facerelay_cpu.coding.entropy import CODEBOOK, compress, decompress, huffman_decode, huffman_encode
from facerelay_cpu.coding.temporal import TemporalDecoder, TemporalEncoder
from facerelay_cpu.coding.varint import decode_signed, decode_uvarint, encode_signed, encode_uvarint
from facerelay_cpu.config import CodecConfig, NetworkConfig
from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import BLENDSHAPES, Channel, ChannelKind, select_channels, validate_output_names, validate_schema
from facerelay_cpu.perception.pose import matrix_to_pose, pose_to_matrix
from facerelay_cpu.perception.semantic_state import SemanticState, from_mapping, normalize
from facerelay_cpu.perception.synthetic import synthetic_sequence
from facerelay_cpu.quantization.pose import PoseQuantizer
from facerelay_cpu.quantization.scalar import ScalarQuantizer, SemanticQuantizer
from facerelay_cpu.streaming.packet import NO_BASE, Packet, PacketType
from facerelay_cpu.streaming.sender import Sender
from facerelay_cpu.utils.smoothing import CausalSmoother


class StateTests(unittest.TestCase):
    def test_finite_validation(self):
        for invalid in ([np.nan], [np.inf], [-np.inf], [], [[1, 2]], [0] * 129):
            with self.subTest(invalid=str(invalid)), self.assertRaises(CodecError):
                SemanticState(np.array(invalid), 0)

    def test_immutable_state(self):
        values = np.array([0.4])
        state = SemanticState(values, 4)
        values[0] = 0
        self.assertEqual(state.values[0], 0.4)
        with self.assertRaises(ValueError):
            state.values[0] = 1

    def test_timestamp_validation(self):
        for timestamp in (-1, 2**64, 0.5):
            with self.assertRaises(CodecError):
                SemanticState(np.zeros(1), timestamp)

    def test_normalization(self):
        channels = select_channels("CUSTOM", custom=("jawOpen", "yaw", "pitch"))
        np.testing.assert_array_equal(normalize(np.array([2, -120, np.nan]), channels), [1, -90, 0])
        np.testing.assert_array_equal(normalize(np.array([-2, np.inf, -np.inf]), channels), [0, 0, 0])

    def test_mapping_and_missing(self):
        channels = select_channels("CUSTOM", custom=("jawOpen",))
        self.assertEqual(from_mapping({"jawOpen": 0.5}, channels, 0).as_dict(channels), {"jawOpen": 0.5})
        with self.assertRaises(CodecError):
            from_mapping({}, channels, 0)

    def test_channel_sets(self):
        self.assertEqual(len(BLENDSHAPES), 52)
        self.assertEqual(len(select_channels("FULL")), 55)
        self.assertEqual(len(select_channels()), 34)
        self.assertTrue(all(c.name.startswith(("jaw", "mouth")) for c in select_channels("MOUTH_ONLY")))
        self.assertTrue(all(c.kind == ChannelKind.EXPRESSION for c in select_channels("EXPRESSION")))

    def test_output_name_validation(self):
        channels = select_channels()
        validate_output_names(list(reversed(BLENDSHAPES)), channels)
        with self.assertRaises(CodecError):
            validate_output_names(["jawOpen"], channels)
        with self.assertRaises(CodecError):
            validate_output_names(list(BLENDSHAPES) + ["jawOpen"], channels)

    def test_invalid_schema(self):
        for name in ("bad", ""):
            with self.assertRaises(CodecError):
                select_channels(name)
        with self.assertRaises(CodecError):
            select_channels("CUSTOM", custom=("notAChannel",))
        with self.assertRaises(CodecError):
            validate_schema((Channel("jawOpen"), Channel("jawOpen")))
        with self.assertRaises(CodecError):
            Channel("yaw", ChannelKind.POSE, 6, 0, 90)

    def test_config_errors(self):
        for kwargs in ({"quant_bits": 3}, {"pose_bits": 9}, {"change_threshold": -1},
                       {"intra_interval": -2}, {"smoothing": "future"}, {"fps": float("nan")},
                       {"ema_alpha": 0}, {"coding": "learned"}, {"entropy": "none-other"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(CodecError):
                CodecConfig(**kwargs)

    def test_network_config_errors(self):
        for kwargs in ({"packet_loss": -0.1}, {"packet_loss": 1.01}, {"jitter_ms": -1},
                       {"reorder_probability": float("nan")}, {"burst_loss": 0}, {"capacity": 1}):
            with self.assertRaises(CodecError):
                NetworkConfig(**kwargs)

    def test_pose_matrix_round_trip(self):
        for angles in ((0, 0, 0), (25, -15, 12), (-50, 30, -45), (90, 10, 0)):
            matrix = np.eye(4)
            matrix[:3, :3] = pose_to_matrix(*angles) * 2.3
            recovered = matrix_to_pose(matrix)
            np.testing.assert_allclose(pose_to_matrix(*recovered.values()), matrix[:3, :3] / 2.3, atol=1e-7)

    def test_pose_rejects_invalid(self):
        for matrix in (np.zeros((4, 4)), np.ones((3, 3)), np.full((4, 4), np.nan)):
            with self.assertRaises(CodecError):
                matrix_to_pose(matrix)

    def test_synthetic_determinism_motion(self):
        channels = select_channels()
        a = list(synthetic_sequence(channels, 180, seed=42))
        b = list(synthetic_sequence(channels, 180, seed=42))
        np.testing.assert_array_equal(np.stack([s.values for s in a]), np.stack([s.values for s in b]))
        values = np.stack([s.values for s in a])
        for name in ("jawOpen", "mouthPucker", "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp", "yaw", "pitch", "roll"):
            self.assertGreater(np.ptp(values[:, [c.name for c in channels].index(name)]), 0.2)
        np.testing.assert_array_equal(a[0].values, np.zeros(len(channels)))

    def test_ema_is_causal(self):
        smoother = CausalSmoother("ema", alpha=0.5)
        self.assertEqual(smoother.update(np.array([0.0]), 0)[0], 0)
        self.assertEqual(smoother.update(np.array([1.0]), 1000)[0], 0.5)
        self.assertEqual(smoother.update(np.array([0.0]), 2000)[0], 0.25)
        with self.assertRaises(CodecError):
            smoother.update(np.array([0.0]), 2000)

    def test_one_euro_bounded(self):
        smoother = CausalSmoother("one-euro")
        for i in range(100):
            output = smoother.update(np.array([float(i % 2)]), i * 33333)
            self.assertTrue(0 <= output[0] <= 1)
        self.assertEqual(smoother.update(np.array([0.3]), 4000000, reset=True)[0], 0.3)


class QuantizationTests(unittest.TestCase):
    def test_all_expression_levels(self):
        for bits in range(4, 9):
            q = ScalarQuantizer(bits)
            for token in range(2**bits):
                self.assertEqual(q.encode(q.decode(token)), token)

    def test_expression_boundaries(self):
        for bits in range(4, 9):
            q = ScalarQuantizer(bits)
            self.assertEqual(q.encode(-1), 0)
            self.assertEqual(q.encode(2), 2**bits - 1)
            self.assertEqual(q.decode(0), 0)
            self.assertEqual(q.decode(2**bits - 1), 1)
            self.assertEqual(q.encode(0.5), 2**(bits - 1))

    def test_expression_error_bound(self):
        rng = np.random.default_rng(22)
        for bits in range(4, 9):
            q = ScalarQuantizer(bits)
            for value in rng.random(1000):
                self.assertLessEqual(abs(q.decode(q.encode(float(value))) - value), 0.5 / (2**bits - 1) + 1e-12)

    def test_signed_pose_all_levels(self):
        for bits in range(4, 9):
            q = PoseQuantizer(bits, 90)
            maximum = 2**(bits - 1) - 1
            for token in range(-maximum, maximum + 1):
                self.assertEqual(q.encode(q.decode(token)), token)
            self.assertEqual(q.encode(0), 0)
            self.assertEqual(q.encode(-200), -maximum)
            self.assertEqual(q.encode(200), maximum)

    def test_invalid_quantizer_input(self):
        for q in (ScalarQuantizer(), PoseQuantizer()):
            for value in (np.nan, np.inf, -np.inf):
                with self.assertRaises(CodecError):
                    q.encode(value)
            with self.assertRaises(CodecError):
                q.decode(10000)

    def test_semantic_randomized(self):
        rng = np.random.default_rng(10)
        for bits in range(4, 9):
            channels = select_channels("FULL", bits, bits)
            q = SemanticQuantizer(channels)
            for _ in range(100):
                tokens = np.array([rng.integers(low, high + 1) for low, high in zip(q.minimum, q.maximum)])
                np.testing.assert_array_equal(q.encode(q.decode(tokens)), tokens)

    def test_bitpacking(self):
        rng = random.Random(1)
        for _ in range(1000):
            widths = [rng.randint(1, 16) for _ in range(rng.randint(1, 55))]
            values = [rng.randrange(2**w) for w in widths]
            self.assertEqual(unpack_bits(pack_bits(values, widths), widths), values)

    def test_bitpacking_padding(self):
        with self.assertRaises(CodecError):
            unpack_bits(b"\x0f", [4])
        with self.assertRaises(CodecError):
            unpack_bits(b"", [4])
        with self.assertRaises(CodecError):
            pack_bits([16], [4])


class BinaryTests(unittest.TestCase):
    def test_unsigned_varints(self):
        rng = random.Random(2)
        for value in [0, 1, 127, 128, 16383, 16384, 2**32 - 1] + [rng.randrange(2**32) for _ in range(1000)]:
            encoded = encode_uvarint(value)
            self.assertEqual(decode_uvarint(encoded), (value, len(encoded)))

    def test_signed_varints(self):
        for value in (-2**31, -32768, -128, -1, 0, 1, 128, 32768, 2**31 - 1):
            encoded = encode_signed(value)
            self.assertEqual(decode_signed(encoded), (value, len(encoded)))

    def test_varint_rejection(self):
        for encoded in (b"", b"\x80", b"\x80\x00", b"\xff" * 6, b"\xff\xff\xff\xff\x10"):
            with self.assertRaises(CodecError):
                decode_uvarint(encoded)

    def test_channel_masks_deltas(self):
        previous = np.zeros(17, dtype=np.int32)
        current = previous.copy()
        current[[0, 7, 8, 16]] = [1, 2, -3, 4]
        payload, reconstructed, count = encode_delta(previous, current, np.ones(17))
        self.assertEqual(payload[:3], bytes([129, 1, 1]))
        self.assertEqual(count, 4)
        np.testing.assert_array_equal(reconstructed, current)
        np.testing.assert_array_equal(decode_delta(previous, payload), current)

    def test_deadband_accumulation(self):
        channels = select_channels("CUSTOM", custom=("jawOpen",))
        encoder = TemporalEncoder(channels, CodecConfig(smoothing="none", change_threshold=3, intra_interval=0))
        encoder.encode(np.array([0.0]), 0)
        self.assertEqual(encoder.encode(np.array([1 / 63]), 1)[0], PacketType.NO_CHANGE)
        self.assertEqual(encoder.encode(np.array([2 / 63]), 2)[0], PacketType.NO_CHANGE)
        kind, payload, changed, tokens = encoder.encode(np.array([3 / 63]), 3)
        self.assertEqual(kind, PacketType.DELTA)
        self.assertEqual(changed, 1)
        self.assertGreater(len(payload), 0)
        self.assertEqual(tokens[0], 3)

    def test_invalid_delta_mask_and_trailing(self):
        previous = np.zeros(3, dtype=np.int32)
        for payload in (b"", b"\x80", b"\x01", b"\x00\x00", b"\x01\x00"):
            with self.assertRaises(CodecError):
                decode_delta(previous, payload)

    def test_delta_randomized(self):
        rng = np.random.default_rng(6)
        for _ in range(400):
            previous = rng.integers(-127, 128, size=55)
            current = rng.integers(-127, 128, size=55)
            payload, state, changed = encode_delta(previous, current, np.ones(55))
            np.testing.assert_array_equal(decode_delta(previous, payload), current)
            np.testing.assert_array_equal(state, current)
            self.assertEqual(changed, int(np.count_nonzero(previous != current)))

    def test_packet_serialization(self):
        packet = Packet(PacketType.INTRA, 7, NO_BASE, 123456, b"\x01\x02", True, False)
        self.assertEqual(Packet.from_bytes(packet.to_bytes()), packet)
        self.assertEqual(len(packet.to_bytes()), 30)

    def test_packet_every_byte_corruption(self):
        original = Packet(PacketType.INTRA, 0, NO_BASE, 0, bytes(range(90))).to_bytes()
        for index in range(len(original)):
            corrupted = bytearray(original)
            corrupted[index] ^= 1
            with self.subTest(index=index), self.assertRaises(CodecError):
                Packet.from_bytes(bytes(corrupted))

    def test_packet_truncation(self):
        original = Packet(PacketType.INTRA, 0, NO_BASE, 0, b"hello").to_bytes()
        for length in range(len(original)):
            with self.assertRaises(CodecError):
                Packet.from_bytes(original[:length])

    def test_entropy_all_bytes_and_empty(self):
        for payload in (b"", bytes(range(256)), b"\x00" * 4096, b"\x03" * 100):
            self.assertEqual(huffman_decode(huffman_encode(payload)), payload)

    def test_entropy_randomized(self):
        rng = random.Random(7)
        for _ in range(500):
            payload = bytes(rng.randrange(256) for _ in range(rng.randrange(600)))
            self.assertEqual(huffman_decode(huffman_encode(payload)), payload)
            encoded, used = compress(payload, "huffman")
            self.assertLessEqual(len(encoded), len(payload))
            self.assertEqual(decompress(encoded, used), payload)

    def test_entropy_really_compresses(self):
        data = b"\x00" * 300
        compressed, used = compress(data, "huffman")
        self.assertTrue(used)
        self.assertLess(len(compressed), len(data) / 2)
        self.assertEqual(compress(bytes(range(256)), "none"), (bytes(range(256)), False))

    def test_entropy_codebook_prefix(self):
        codes = [format(code, f"0{length}b") for code, length in CODEBOOK.values()]
        self.assertEqual(len(set(codes)), 256)
        for a in codes:
            self.assertFalse(any(b.startswith(a) for b in codes if a != b))

    def test_entropy_invalid_blocks(self):
        for payload in (b"", b"\x00", b"\xff\xff", b"\x00\x00\x00", huffman_encode(b"hello")[:-1]):
            with self.assertRaises(CodecError):
                huffman_decode(payload)

    def test_header_round_trip(self):
        header = StreamHeader(select_channels("FULL"), 29.97, {"codec_version": "0.1.0", "test": "binary metadata"})
        self.assertEqual(StreamHeader.read(io.BytesIO(header.to_bytes())), header)

    def test_header_corruption_and_version(self):
        original = StreamHeader(select_channels()).to_bytes()
        for index in (0, 4, 5, 6, 20, len(original) - 1):
            data = bytearray(original)
            data[index] ^= 1
            with self.assertRaises(CodecError):
                StreamHeader.read(io.BytesIO(data))

    def test_header_truncation(self):
        original = StreamHeader(select_channels()).to_bytes()
        for length in (0, 4, 20, 32, len(original) - 1):
            with self.assertRaises(CodecError):
                StreamHeader.read(io.BytesIO(original[:length]))


class EndToEndTests(unittest.TestCase):
    def test_intra_delta_round_trips_all_bits(self):
        for bits in range(4, 9):
            config = CodecConfig(quant_bits=bits, pose_bits=bits, smoothing="none", intra_interval=10)
            channels = select_channels("FULL", bits, bits)
            sender = Sender(channels, config)
            receiver = DirectMotionDecoder(channels, config)
            kinds = set()
            for index, state in enumerate(synthetic_sequence(channels, 90)):
                encoded = sender.encode(state)
                packet = Packet.from_bytes(encoded.data)
                decoded = receiver.step(index, state.timestamp_us, packet)
                np.testing.assert_array_equal(decoded.tokens, encoded.tokens)
                self.assertFalse(decoded.concealed)
                kinds.add(packet.kind)
            self.assertIn(PacketType.INTRA, kinds)
            self.assertIn(PacketType.DELTA, kinds)
            self.assertIn(PacketType.NO_CHANGE, kinds)

    def test_raw_float_baseline(self):
        config = CodecConfig(coding="raw", smoothing="none")
        channels = select_channels()
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        for index, state in enumerate(synthetic_sequence(channels, 50)):
            encoded = sender.encode(state)
            decoded = receiver.step(index, state.timestamp_us, encoded.packet)
            np.testing.assert_array_equal(decoded.state.values, state.values.astype(np.float32).astype(float))

    def test_random_sequences_round_trip(self):
        rng = np.random.default_rng(42)
        channels = select_channels("FULL")
        config = CodecConfig(smoothing="none", change_threshold=3)
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        for index in range(250):
            values = np.array([rng.uniform(c.minimum, c.maximum) for c in channels])
            state = SemanticState(values, index * 33333)
            encoded = sender.encode(state)
            decoded = receiver.step(index, state.timestamp_us, Packet.from_bytes(encoded.data))
            np.testing.assert_array_equal(decoded.tokens, encoded.tokens)

    def test_next_intra_recovers_lost_delta(self):
        config = CodecConfig(smoothing="none", intra_interval=10)
        channels = select_channels()
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        for index, state in enumerate(synthetic_sequence(channels, 50)):
            encoded = sender.encode(state)
            decoded = receiver.step(index, state.timestamp_us, None if index == 12 else encoded.packet)
            self.assertEqual(decoded.concealed, 12 <= index < 20)
            if index == 20:
                self.assertTrue(decoded.recovered)
                self.assertAlmostEqual(decoded.recovery_ms, 266.667, places=3)
                np.testing.assert_array_equal(decoded.tokens, encoded.tokens)

    def test_lost_intra_requires_later_intra(self):
        config = CodecConfig(smoothing="none", intra_interval=10)
        channels = select_channels()
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        for index, state in enumerate(synthetic_sequence(channels, 30)):
            encoded = sender.encode(state)
            decoded = receiver.step(index, state.timestamp_us, None if index in (8, 10) else encoded.packet)
            self.assertEqual(decoded.concealed, 8 <= index < 20)

    def test_no_refresh_ablation_exposes_desync(self):
        config = CodecConfig(smoothing="none", intra_interval=0)
        channels = select_channels()
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        for index, state in enumerate(synthetic_sequence(channels, 50)):
            encoded = sender.encode(state)
            decoded = receiver.step(index, state.timestamp_us, None if index == 3 else encoded.packet)
        self.assertFalse(decoded.synchronized)

    def test_bad_delta_does_not_mutate_reference(self):
        channels = select_channels("CUSTOM", custom=("jawOpen",))
        config = CodecConfig(smoothing="none")
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        encoded = sender.encode(SemanticState(np.array([0.5]), 0))
        receiver.step(0, 0, encoded.packet)
        previous = receiver.temporal.tokens.copy()
        packet = Packet(PacketType.DELTA, 1, 0, 33333, b"\x01" + encode_signed(10000))
        self.assertTrue(receiver.step(1, 33333, packet).concealed)
        np.testing.assert_array_equal(receiver.temporal.tokens, previous)

    def test_reject_unused_pose_code(self):
        channels = select_channels("CUSTOM", pose_bits=4, custom=("yaw",))
        decoder = TemporalDecoder(channels)
        with self.assertRaises(CodecError):
            decoder.decode(PacketType.INTRA, b"\xf0")

    def test_file_round_trip_and_actual_size(self):
        channels, config = select_channels(), CodecConfig()
        sender, receiver = Sender(channels, config), DirectMotionDecoder(channels, config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.scl"
            header = StreamHeader(channels, config.fps)
            expected = []
            with SCLWriter(path, header) as writer:
                for state in synthetic_sequence(channels, 80):
                    encoded = sender.encode(state)
                    writer.write(encoded.packet)
                    expected.append(encoded.tokens)
                writer.write(sender.end_packet())
                reported_size = writer.total_bytes
            self.assertEqual(reported_size, path.stat().st_size)
            with SCLReader(path) as reader:
                for packet in reader:
                    if packet.kind == PacketType.END:
                        break
                    decoded = receiver.step(packet.sequence, packet.timestamp_us, packet)
                    np.testing.assert_array_equal(decoded.tokens, expected[packet.sequence])

    def test_file_missing_end_and_trailing_data(self):
        channels = select_channels()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.scl"
            header = StreamHeader(channels)
            path.write_bytes(header.to_bytes())
            with SCLReader(path) as reader, self.assertRaises(CodecError):
                list(reader)
            path.write_bytes(header.to_bytes() + Packet(PacketType.END, 0, NO_BASE, 1).to_bytes() + b"x")
            with SCLReader(path) as reader, self.assertRaises(CodecError):
                list(reader)

    def test_file_corrupt_packet(self):
        channels = select_channels()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.scl"
            data = bytearray(Packet(PacketType.END, 0, NO_BASE, 1).to_bytes())
            data[-1] ^= 1
            path.write_bytes(StreamHeader(channels).to_bytes() + data)
            with SCLReader(path) as reader, self.assertRaises(CodecError):
                list(reader)

    def test_unknown_per_channel_threshold(self):
        with self.assertRaises(CodecError):
            Sender(select_channels(), CodecConfig(channel_thresholds={"absent": 3}))
