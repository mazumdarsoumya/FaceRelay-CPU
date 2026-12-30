import io
import numpy as np

from facerelay_cpu.coding.bitstream import StreamHeader
from facerelay_cpu.coding.entropy import huffman_decode, huffman_encode
from facerelay_cpu.config import CodecConfig
from facerelay_cpu.decoder.direct import DirectMotionDecoder
from facerelay_cpu.errors import CodecError
from facerelay_cpu.perception.channels import select_channels
from facerelay_cpu.perception.synthetic import synthetic_sequence
from facerelay_cpu.streaming.packet import Packet
from facerelay_cpu.streaming.sender import Sender


def run_self_test() -> dict:
    payload = bytes(range(256)) + b"\x00" * 2048
    if huffman_decode(huffman_encode(payload)) != payload:
        raise CodecError("Entropy self-test failed.")
    channels = select_channels()
    config = CodecConfig(smoothing="none", intra_interval=10)
    sender = Sender(channels, config)
    decoder = DirectMotionDecoder(channels, config)
    lossy = DirectMotionDecoder(channels, config)
    header = StreamHeader(channels)
    if StreamHeader.read(io.BytesIO(header.to_bytes())) != header:
        raise CodecError("Header self-test failed.")
    for sequence, state in enumerate(synthetic_sequence(channels, 40)):
        encoded = sender.encode(state)
        packet = Packet.from_bytes(encoded.data)
        recovered = decoder.step(sequence, state.timestamp_us, packet)
        if not np.array_equal(recovered.tokens, encoded.tokens):
            raise CodecError("Codec round-trip self-test failed.")
        impaired = lossy.step(sequence, state.timestamp_us, None if sequence == 12 else packet)
        if 12 <= sequence < 20 and not impaired.concealed:
            raise CodecError("Dependency rejection self-test failed.")
        if sequence == 20 and (not impaired.recovered or not np.array_equal(impaired.tokens, encoded.tokens)):
            raise CodecError("Intra recovery self-test failed.")
    return {"codec_round_trip": "PASS", "entropy_round_trip": "PASS", "packet_crc": "PASS",
            "lost_delta_recovery": "PASS", "frames": 40}
