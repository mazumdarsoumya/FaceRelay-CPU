from pathlib import Path
import numpy as np
from PIL import Image

from facerelay_cpu.renderer.portrait.config import PortraitConfig
from facerelay_cpu.renderer.portrait.prepare import fit_texture, profile_from_landmarks
from facerelay_cpu.renderer.portrait.profile import ReferenceProfile
from facerelay_cpu.renderer.portrait.topology import REGIONS, SELECTED_IDS
from facerelay_cpu.utils.assets import sha256_file


def fixture_landmarks(width: int, height: int, variant: int = 0) -> np.ndarray:
    landmarks = np.zeros((478, 3), dtype=np.float64)
    theta = np.linspace(0, 2*np.pi, len(REGIONS["outline"]), endpoint=False)
    landmarks[list(REGIONS["outline"]), :2] = np.column_stack((.498+.208*np.sin(theta)*(.94+.06*np.cos(theta)), .503-.276*np.cos(theta)))
    for name in ("lip_upper", "lip_lower", "mouth_upper", "mouth_lower"):
        ids = REGIONS[name]
        u = np.linspace(-1, 1, len(ids))
        shape = np.maximum(1-u*u, 0)
        half = .077 if name.startswith("lip_") else .073
        y = .627 + ((.025 if name.endswith("lower") else -.017)*shape if name.startswith("lip_") else (.0011 if name.endswith("lower") else -.0011)*shape)
        if name == "lip_upper":
            y += .005*np.cos(3*np.pi*u)*shape
        landmarks[list(ids), :2] = np.column_stack((.497+half*u, y))
    for side in ("left", "right"):
        a, b = (.636, .547) if side == "left" else (.359, .447)
        for half in ("upper", "lower"):
            ids = REGIONS[f"eye_{side}_{half}"]
            t = np.linspace(0, 1, len(ids))
            y = .431+.002*t + (-.021 if half == "upper" else .012)*np.sin(np.pi*t)
            landmarks[list(ids), :2] = np.column_stack((a+(b-a)*t, y))
        a, b = (.663, .533) if side == "left" else (.328, .460)
        for name in (f"brow_{side}", f"brow_{side}_top"):
            t = np.linspace(0, 1, 5)
            y = .396-.019*np.sin(np.pi*t)-.002*t
            if name.endswith("top"):
                y -= .012+.004*np.sin(np.pi*t)
            landmarks[list(REGIONS[name]), :2] = np.column_stack((a+(b-a)*t, y))
    positions = [(.497,.536),(.497,.560),(.497,.524),(.497,.478),(.497,.447),(.497,.419),(.497,.491),(.497,.508),(.497,.550),(.497,.544),(.468,.548),(.526,.548),(.542,.550),(.452,.550),
                 (.395,.535),(.420,.574),(.387,.605),(.367,.637),(.414,.666),(.435,.654),(.450,.592),(.446,.511),
                 (.600,.535),(.574,.574),(.607,.605),(.627,.637),(.580,.666),(.559,.654),(.544,.592),(.548,.511),
                 (.498,.308),(.498,.378),(.498,.402),(.498,.714),(.498,.693),(.498,.670),(.414,.708),(.582,.708),(.454,.683),(.540,.683)]
    landmarks[list(REGIONS["anchors"]), :2] = positions
    if variant:
        outline = list(REGIONS["outline"])
        landmarks[outline, 0] = .498+(landmarks[outline, 0]-.498)*1.04
        landmarks[outline, 1] = .491+(landmarks[outline, 1]-.503)*.955
        for prefixes, shift in ((("eye_",), .016), (("brow_",), .018), (("lip_", "mouth_"), .008)):
            ids = sorted({index for name, indices in REGIONS.items() if name.startswith(prefixes) for index in indices})
            landmarks[ids, 1] -= shift
        anchors = list(REGIONS["anchors"])
        landmarks[anchors, 1] -= .006+np.maximum(landmarks[anchors, 1]-.6, 0)*.08
    selected = list(SELECTED_IDS)
    x, y = landmarks[selected, 0], landmarks[selected, 1]
    depth = -.055*np.maximum(0, 1-((x-.498)/.21)**2-((y-.505)/.28)**2)
    depth -= .05*np.exp(-((x-.498)/.053)**2-((y-.532)/.09)**2)
    landmarks[selected, 2] = depth
    side = min(width, height)
    return landmarks*side + np.array([(width-side)/2, (height-side)/2, 0])


def fixture_profile(config: PortraitConfig | None = None, variant: int = 0) -> ReferenceProfile:
    config = config or PortraitConfig()
    path = Path(__file__).parent / "data" / ("fictional_reference_b.jpg" if variant else "fictional_reference.jpg")
    with Image.open(path) as image:
        texture = fit_texture(image, (config.width, config.height))
    return profile_from_landmarks(texture, fixture_landmarks(config.width, config.height, variant),
                                  {"reference_sha256": sha256_file(path), "input_resolution": [512, 512],
                                   "reference_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                                   "geometry_source": "manual-fictional-fixture", "fixture_variant": variant,
                                   "initialization_bytes": path.stat().st_size,
                                   "fixture_note": "Fictional reference with manually specified test geometry; not a face-perception integration result."})
