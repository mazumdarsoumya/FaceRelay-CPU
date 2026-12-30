"""SCL2 in memory: encode synthetic motion, drop one datagram, decode the rest. No video, model or network needed."""
import numpy as np

from facerelay_cpu.block.codec import BlockDecoder, BlockEncoder, BlockReceiver, SessionHeader
from facerelay_cpu.block.container import schema

GROUP, STEP, FPS, LOST = 3, 2, 30.0, 4
channels, model = schema(37)
names = [c.name for c in channels]

t = np.arange(60) / FPS
motion = np.zeros((60, 37))
motion[:, names.index("jawOpen")] = 0.25 * (1 + np.sin(2 * np.pi * 2 * t)) / 2
motion[:, names.index("yaw")] = 8 * np.sin(2 * np.pi * 0.5 * t)
reference = motion[0]

encoder = BlockEncoder(channels, GROUP, STEP, reference, model=model)
session = encoder.session_header(FPS).to_bytes(channels)
datagrams = [encoder.encode(motion[i:i + GROUP]) for i in range(0, len(motion), GROUP)]

header = SessionHeader.from_bytes(session, channels)
assert header.model == model.identifier
receiver = BlockReceiver(BlockDecoder(channels, header.group, header.reference, model=model))
decoded, status = [], []
for index, data in enumerate(datagrams):
    if index != LOST:
        receiver.push(data)
    values, state = receiver.play()
    decoded.append(values)
    status.append(state)
decoded = np.concatenate(decoded)

assert [i for i, s in enumerate(status) if s != "ok"] == [LOST]
received = np.repeat([s == "ok" for s in status], GROUP)
error = np.abs(decoded - motion)[received]
size = sum(map(len, datagrams))
seconds = len(motion) / FPS
print(f"session header {len(session)} bytes, {len(datagrams)} datagrams, {size} bytes")
print(f"datagrams {8 * size / seconds / 1000:.2f} kbps, with IPv4 and UDP headers {8 * (size + 28 * len(datagrams)) / seconds / 1000:.2f} kbps")
print(f"mean error in received frames: expression {error[:, :31].mean():.5f}, angles {error[:, 31:34].mean():.4f} degrees")
print(f"datagram {LOST} lost: {GROUP} frames held, all later datagrams decoded")
