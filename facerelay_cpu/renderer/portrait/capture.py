import hashlib
import io
import logging
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from facerelay_cpu.errors import CodecError, MediaError
from facerelay_cpu.renderer.base import font
from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.prepare import PreparedReference, prepare_image
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile


def prepare_snapshot(rgb: np.ndarray, config: PortraitConfig, model: Path | None = None,
                     save: Path | None = None) -> PreparedReference:
    start = perf_counter()
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 128:
        raise MediaError("Webcam reference needs a readable RGB frame at least 128 pixels per side.")
    if save and save.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise MediaError("--save-reference must end in .png, .jpg, or .jpeg.")
    image = Image.fromarray(rgb.copy())
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG" if save and save.suffix.lower() in (".jpg", ".jpeg") else "PNG")
    data = encoded.getvalue()
    with Image.open(io.BytesIO(data)) as supplied:
        profile = prepare_image(supplied.convert("RGB"), config, model, hashlib.sha256(data).hexdigest())
    profile = ReferenceProfile(profile.texture, profile.vertices, profile.triangles, profile.groups,
                               profile.face_mask, {**profile.metadata, "appearance_source": "webcam_snapshot",
                                                   "initialization_bytes": len(data)})
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_bytes(data)
        profile.save(save.with_suffix(".npz"))
    return PreparedReference(profile, False, save.with_suffix(".npz") if save else None,
                             (perf_counter()-start)*1000)


def capture_reference(source, config: PortraitConfig, model: Path | None = None,
                      save: Path | None = None) -> PreparedReference:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise MediaError("Reference capture needs a local display. Run on your Mac, or supply a prepared --reference-profile for headless use.")
    cv2 = source.cv2
    title = "FaceRelay-CPU / capture YOUR reference"
    message = "Look straight at the camera, eyes open, lips relaxed. SPACE: capture. Q / Esc: cancel."
    logging.info("Capture your own reference: face the camera and press Space. No training; no image saved unless --save-reference is supplied.")
    opened = False
    try:
        for rgb in source:
            preview = Image.new("RGB", (960, 660), "#0b1523")
            panel = ImageOps.contain(Image.fromarray(rgb), (940, 510))
            preview.paste(panel, ((960-panel.width)//2, 55+(510-panel.height)//2))
            draw = ImageDraw.Draw(preview)
            draw.text((18, 15), "YOUR CAMERA PORTRAIT / ONE-TIME RECEIVER APPEARANCE", font=font(22), fill="white")
            for i in range(0, len(message), 95):
                draw.text((18, 585+(i//95)*22), message[i:i+95], font=font(16), fill="#70deca")
            cv2.imshow(title, cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR))
            opened = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if key == 32:
                try:
                    prepared = prepare_snapshot(rgb, config, model, save)
                except (CodecError, MediaError) as exc:
                    message = str(exc)+" Adjust your position, then press SPACE again."
                    logging.warning("%s", message)
                    continue
                logging.info("Your reference is ready (%.1f ms). Starting semantic-driven receiver animation.", prepared.preparation_ms)
                return prepared
        raise MediaError("Camera stopped before reference capture. Check camera permission and retry.")
    finally:
        if opened:
            cv2.destroyWindow(title)
