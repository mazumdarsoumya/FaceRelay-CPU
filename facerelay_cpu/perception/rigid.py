"""Head shift and scale from the seven stable landmarks, relative to the portrait frame."""
import numpy as np

STABLE_IDS = np.array([33, 133, 362, 263, 168, 6, 197])


def rigid_motion(landmarks: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """landmarks, reference: (478, 2) in the same pixel units. Returns shift x, shift y (eye distances) and log scale."""
    landmarks, reference = np.asarray(landmarks, float)[:, :2], np.asarray(reference, float)[:, :2]
    base = reference[STABLE_IDS] - reference[STABLE_IDS].mean(0)
    now = landmarks[STABLE_IDS] - landmarks[STABLE_IDS].mean(0)
    eye = np.linalg.norm(reference[33] - reference[263])
    norm = (base ** 2).sum()
    real = (now * base).sum() / norm
    imaginary = (now[:, 1] * base[:, 0] - now[:, 0] * base[:, 1]).sum() / norm
    shift = (landmarks[STABLE_IDS].mean(0) - reference[STABLE_IDS].mean(0)) / eye
    return np.r_[shift, np.log(np.hypot(real, imaginary))]
