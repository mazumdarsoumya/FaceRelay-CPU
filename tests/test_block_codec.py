import random
import tempfile
import unittest
from pathlib import Path
import numpy as np

from facerelay_cpu.block import BlockDecoder, BlockEncoder, BlockReceiver, Datagram, SessionHeader, STEPS
from facerelay_cpu.block.container import read_scl2, write_scl2
from facerelay_cpu.block.model import GROUPS, default_model, laplacian_tables
from facerelay_cpu.block.rangecoder import Decoder, Encoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.synthetic import synthetic_sequence

CHANNELS = select_channels("EXPRESSION_POSE")


def motion(frames=60):
    return np.array([s.values for s in synthetic_sequence(CHANNELS, frames, 25)])


class RangeCoderTests(unittest.TestCase):
    def test_random_round_trips_including_escapes(self):
        tables = [list(map(int, r)) for r in laplacian_tables()]
        rng = random.Random(4)
        for _ in range(400):
            n = rng.randrange(0, 90)
            contexts = [rng.choice(tables) for _ in range(n)]
            symbols = [rng.choice([0, 0, 0, 1, -1, 14, -14, 15, -15, 400, -9001]) for _ in range(n)]
            encoder = Encoder()
            for s, c in zip(symbols, contexts):
                encoder.symbol(s, c)
            decoder = Decoder(encoder.finish())
            self.assertEqual([decoder.symbol(c) for c in contexts], symbols)

    def test_tables_are_valid(self):
        tables = laplacian_tables()
        self.assertTrue((np.diff(tables, axis=1) > 0).all())
        self.assertTrue((tables[:, -1] == 1 << 15).all())
        np.testing.assert_array_equal(tables, default_model().tables)


class BlockCodecTests(unittest.TestCase):
    def test_error_shrinks_with_step_and_all_groups_decode(self):
        x = motion()
        for group in GROUPS:
            errors = []
            for step in (0, 3, 6):
                encoder = BlockEncoder(CHANNELS, group, step, x[0])
                decoder = BlockDecoder(CHANNELS, group, x[0])
                y = np.concatenate([decoder.decode(encoder.encode(x[i:i + group]), i // group)[1] for i in range(0, 60, group)])
                errors.append(np.abs(y - x).mean())
            self.assertLess(errors[0], errors[1])
            self.assertLess(errors[1], errors[2])

    def test_any_block_decodes_alone(self):
        x = motion()
        encoder = BlockEncoder(CHANNELS, 3, 1, x[0])
        packets = [encoder.encode(x[i:i + 3]) for i in range(0, 60, 3)]
        lone = BlockDecoder(CHANNELS, 3, x[0]).decode(packets[11], 11)[1]
        full = BlockDecoder(CHANNELS, 3, x[0])
        np.testing.assert_array_equal(lone, [full.decode(p, i)[1] for i, p in enumerate(packets)][11])

    def test_loss_affects_only_its_block_and_redundancy_repairs(self):
        x = motion()
        for redundancy, expected in ((0, "concealed"), (3, "repaired")):
            encoder = BlockEncoder(CHANNELS, 3, 1, x[0], redundancy)
            receiver = BlockReceiver(BlockDecoder(CHANNELS, 3, x[0], redundancy))
            for i in range(20):
                data = encoder.encode(x[3 * i:3 * i + 3])
                if i != 7:
                    receiver.push(data)
            status = [receiver.play()[1] for _ in range(20)]
            self.assertEqual(status[7], expected)
            self.assertEqual(set(status[:7] + status[8:]), {"ok"})

    def test_every_single_bit_flip_is_rejected(self):
        x = motion()
        data = BlockEncoder(CHANNELS, 3, 1, x[0]).encode(x[30:33])
        for bit in range(len(data) * 8):
            damaged = bytearray(data)
            damaged[bit // 8] ^= 1 << bit % 8
            with self.assertRaises(CodecError):
                Datagram.from_bytes(bytes(damaged), 3)

    def test_block_index_unwraps(self):
        data = Datagram(70000, 1, False, 7, b"").to_bytes(3)
        self.assertEqual(Datagram.from_bytes(data, 3, 69990).block, 70000)
        self.assertEqual(Datagram.from_bytes(data, 3, 70010).block, 70000)

    def test_session_header_and_detection_mask(self):
        encoder = BlockEncoder(CHANNELS, 5, 2, motion(1)[0])
        raw = encoder.session_header(29.97).to_bytes(CHANNELS)
        parsed = SessionHeader.from_bytes(raw, CHANNELS)
        np.testing.assert_array_equal(parsed.reference, encoder.reference)
        self.assertAlmostEqual(parsed.fps, 29.97)
        packet = Datagram.from_bytes(encoder.encode(motion(5), [1, 1, 0, 1, 1]), 5)
        self.assertEqual(packet.detected, 0b11011)

    def test_file_round_trip_and_truncation(self):
        x = motion(61)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.scl2"
            for redundancy in (0, 3):
                report = write_scl2(path, x, 25, x[0], step=1, redundancy=redundancy)
                self.assertEqual(report["file_bytes"], path.stat().st_size)
                header, y = read_scl2(path)
                self.assertEqual((header.group, len(y)), (3, 61))
                self.assertLess(np.abs(y - x)[:, :31].mean(), 0.02)
            path.write_bytes(path.read_bytes()[:-9])
            with self.assertRaises(CodecError):
                read_scl2(path)

    def test_invalid_settings(self):
        for arguments in ({"group": 4}, {"step": len(STEPS)}, {"dead_zone": 0}, {"redundancy": 9}):
            with self.assertRaises(CodecError):
                BlockEncoder(CHANNELS, **arguments)


if __name__ == "__main__":
    unittest.main()
