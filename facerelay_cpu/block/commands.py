"""facerelay scl2 encode|inspect|render"""
import argparse
from pathlib import Path
import numpy as np

from facerelay_cpu.block.container import read_scl2, write_scl2
from facerelay_cpu.errors import CodecError, MediaError


def add_scl2_parser(sub) -> None:
    item = sub.add_parser("scl2", help="Self-contained block coding of facial motion (SCL2).")
    action = item.add_subparsers(dest="scl2_command", required=True)
    encode = action.add_parser("encode", help="Video to .scl2. The reference state is taken from --reference-frame.")
    encode.add_argument("input", type=Path)
    encode.add_argument("output", type=Path)
    encode.add_argument("--reference-frame", type=int, default=0)
    encode.add_argument("--group", type=int, default=3, choices=(1, 2, 3, 5))
    encode.add_argument("--step", type=int, default=2, choices=range(8))
    encode.add_argument("--redundancy", type=int, default=0, choices=range(8))
    encode.add_argument("--max-frames", type=int)
    encode.add_argument("--model", type=Path)
    inspect = action.add_parser("inspect")
    inspect.add_argument("input", type=Path)
    render = action.add_parser("render", help="Animate an authorized portrait from a .scl2 file.")
    render.add_argument("input", type=Path)
    render.add_argument("output", type=Path)
    render.add_argument("--reference", type=Path, required=True)
    render.add_argument("--size", type=int, default=256)
    render.add_argument("--model", type=Path)


def execute_scl2(args: argparse.Namespace) -> dict:
    from facerelay_cpu.perception.channels import select_channels
    channels = select_channels("EXPRESSION_POSE")
    if args.scl2_command == "inspect":
        header, values = read_scl2(args.input)
        return {"frames": len(values), "fps": header.fps, "group": header.group, "model": header.model.hex(), "bytes": args.input.stat().st_size}
    if args.scl2_command == "encode":
        from facerelay_cpu.media.video import VideoSource
        from facerelay_cpu.perception.face_landmarker import FaceSemanticExtractor
        from facerelay_cpu.perception.rigid import rigid_motion
        values, detected, landmarks = [], [], []
        with VideoSource(str(args.input)) as video, FaceSemanticExtractor(channels, args.model) as extractor:
            for index, rgb in enumerate(video):
                if args.max_frames is not None and index >= args.max_frames:
                    break
                state = extractor.extract(rgb, round(index * 1e6 / video.fps))
                values.append(state.values)
                detected.append(state.detected)
                found = extractor.last_landmarks
                landmarks.append(np.array([[p.x * rgb.shape[1], p.y * rgb.shape[0]] for p in found]) if found else None)
            fps = video.fps
        if not 0 <= args.reference_frame < len(values) or landmarks[args.reference_frame] is None:
            raise CodecError("The reference frame is outside the video or has no detected face.")
        reference, last, rigid = landmarks[args.reference_frame], np.zeros(3), []
        for found in landmarks:
            last = last if found is None else rigid_motion(found, reference)
            rigid.append(last)
        states = np.c_[np.array(values), np.array(rigid)]
        return write_scl2(args.output, states, fps, states[args.reference_frame], detected, args.group, args.step, args.redundancy)
    from facerelay_cpu.renderer.portrait.config import PortraitConfig
    from facerelay_cpu.renderer.portrait.learned import LearnedRenderer
    from facerelay_cpu.renderer.portrait.prepare import prepare_reference
    from facerelay_cpu.renderer.portrait.video import TimestampVideoWriter
    header, values = read_scl2(args.input)
    if values.shape[1] != 37:
        raise CodecError("This renderer needs a 37-control stream. Encode the video again with release 0.4.")
    if args.output.resolve() in (args.reference.resolve(), args.input.resolve()):
        raise MediaError("Output must differ from the inputs.")
    profile = prepare_reference(args.reference, PortraitConfig(width=args.size, height=args.size), args.model, use_cache=False).profile
    renderer = LearnedRenderer(profile, header.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TimestampVideoWriter(args.output, header.fps, profile.size) as writer:
        for index, state in enumerate(values):
            writer.submit(renderer.render(state), round(index * 1e6 / header.fps))
    return {"frames": len(values), "output": args.output.name}
